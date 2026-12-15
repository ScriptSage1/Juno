//! How queries and passages are read: the FTS tokenizer's words, query tokens, word variants, identifiers and
//! dates, the query profile, the confidence rule and snippets. A line-for-line port of the "tokens" and
//! "relevance floor" parts of juno/index.py; the parity script (rust/parity) holds the two to the same results.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::UnicodeNormalization;

pub const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "how", "i", "in", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "that", "the", "their", "them", "this", "to", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
];

/// A keyword-only match must contain this share of the query's meaningful words (all of 1-2).
pub const CONFIDENT_SHARE: f64 = 0.6;

pub const MONTHS: [&str; 12] = [
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
];

/// Documents number things in more than one way: "second semester", "Semester II", "II Sem", "2nd year".
/// 'i', 'v' and 'x' alone are too common to search for (or to expand).
const ORDINALS: [[&str; 3]; 10] = [
    ["first", "i", "1st"], ["second", "ii", "2nd"], ["third", "iii", "3rd"], ["fourth", "iv", "4th"], ["fifth", "v", "5th"],
    ["sixth", "vi", "6th"], ["seventh", "vii", "7th"], ["eighth", "viii", "8th"], ["ninth", "ix", "9th"], ["tenth", "x", "10th"],
];

static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\w+").unwrap());
static FTS_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\W_]+").unwrap());
static ORDINAL_NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d+(st|nd|rd|th)$").unwrap());
static YMD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$").unwrap());
static DMY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$").unwrap());
static THOUSANDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d{1,3}(,\d{3})+$").unwrap());
static PIECES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d+|[^\W\d_]+").unwrap());
static LONG_NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d{3,}$").unwrap());

fn is_stopword(word: &str) -> bool {
    STOPWORDS.contains(&word)
}

/// Python's str.casefold().
pub fn casefold(text: &str) -> String {
    caseless::default_case_fold_str(text)
}

/// Lower-case without accents, the way the FTS tokenizer (unicode61, remove_diacritics 2) sees text.
pub fn fold(text: &str) -> String {
    let folded = casefold(text);
    if folded.is_ascii() {
        return folded;
    }
    folded.nfkd().filter(|c| canonical_combining_class(*c) == 0).collect()
}

/// The words the FTS tokenizer makes of ``text``: 'INV-2024-0042' → ['inv', '2024', '0042'].
pub fn words(text: &str) -> Vec<String> {
    FTS_WORD.find_iter(&fold(text)).map(|m| m.as_str().to_string()).collect()
}

/// Query words for keyword search; common words are dropped unless the query is only common words.
pub fn tokens(query: &str) -> Vec<String> {
    let all: Vec<String> = WORD.find_iter(&casefold(query)).map(|m| m.as_str().to_string()).collect();
    let meaningful: Vec<String> = all.iter().filter(|t| !is_stopword(t)).cloned().collect();
    let mut chosen = if meaningful.is_empty() { all } else { meaningful };
    chosen.truncate(16);
    chosen
}

fn equivalent(token: &str) -> Option<Vec<&'static str>> {
    match token {
        "sem" => return Some(vec!["sem", "semester"]),
        "semester" => return Some(vec!["semester", "sem"]),
        "yr" => return Some(vec!["yr", "year"]),
        _ => {}
    }
    for group in ORDINALS.iter() {
        if group.iter().any(|form| form.chars().count() > 1 && *form == token) {
            return Some(group.iter().copied().filter(|f| f.chars().count() > 1).collect());
        }
    }
    None
}

/// The forms a word is searched in: itself, simple singulars, and its equivalents ('second' ↔ 'ii' ↔ '2nd').
pub fn variants(token: &str) -> Vec<String> {
    if let Some(group) = equivalent(token) {
        let mut forms = vec![token.to_string()];
        forms.extend(group.into_iter().filter(|f| *f != token).map(str::to_string));
        return forms;
    }
    let mut forms = vec![token.to_string()];
    let chars: Vec<char> = token.chars().collect();
    let n = chars.len();
    if n > 4 && token.ends_with("ies") {
        forms.push(format!("{}y", chars[..n - 3].iter().collect::<String>()));
    } else if n > 3 && token.ends_with("es") && matches!(chars[n - 3], 's' | 'x' | 'z') {
        forms.push(chars[..n - 2].iter().collect());
    } else if n > 3 && token.ends_with('s') && !token.ends_with("ss") {
        forms.push(chars[..n - 1].iter().collect());
    }
    forms
}

fn dedupe<T: PartialEq + Clone>(items: Vec<T>) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(items.len());
    for item in items {
        if !out.contains(&item) {
            out.push(item);
        }
    }
    out
}

fn is_alpha(s: &str) -> bool {
    !s.is_empty() && s.chars().all(char::is_alphabetic)
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_numeric())
}

fn is_upper(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_lowercase() {
            return false;
        }
        if c.is_uppercase() {
            cased = true;
        }
    }
    cased
}

type Form = Vec<String>;

fn form(parts: &[&str]) -> Form {
    parts.iter().map(|p| p.to_string()).collect()
}

/// Written forms of a date typed as 2024-03-15, 15/03/2024 or 03.15.2024, as word sequences: the same date in a
/// document may read '2024-03-15', '15/3/2024', '15 March 2024' or 'Mar 15, 2024'.
fn date_forms(chunk: &str) -> Vec<Form> {
    let dates: Vec<(i64, i64, i64)> = if let Some(m) = YMD.captures(chunk) {
        vec![(m[1].parse().unwrap(), m[2].parse().unwrap(), m[3].parse().unwrap())]
    } else if let Some(m) = DMY.captures(chunk) {
        let (a, b, year): (i64, i64, i64) = (m[1].parse().unwrap(), m[2].parse().unwrap(), m[3].parse().unwrap());
        vec![(year, b, a), (year, a, b)] // day first or month first: both are written
    } else {
        return vec![];
    };
    let mut forms = vec![];
    for (year, month, day) in dates {
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            continue;
        }
        let y = year.to_string();
        let name = MONTHS[(month - 1) as usize];
        let names = [name.to_string(), name.chars().take(3).collect::<String>()];
        for m in dedupe(vec![format!("{month:02}"), month.to_string()]) {
            for d in dedupe(vec![format!("{day:02}"), day.to_string()]) {
                forms.push(form(&[&y, &m, &d]));
                forms.push(form(&[&d, &m, &y]));
                forms.push(form(&[&m, &d, &y]));
            }
        }
        for n in &names {
            for d in dedupe(vec![day.to_string(), format!("{day:02}")]) {
                forms.push(form(&[&d, n, &y]));
                forms.push(form(&[n, &d, &y]));
            }
        }
    }
    dedupe(forms)
}

/// Word sequences an identifier, number or date typed as one chunk may appear as in a document, or None when the
/// chunk is an ordinary word. 'INV-2024-0042' → [('inv', '2024', '0042'), ('inv20240042',)].
pub fn identifier_forms(chunk: &str) -> Option<Vec<Form>> {
    let ws = words(chunk);
    if ws.is_empty() || ws.iter().all(|w| is_alpha(w) || ORDINAL_NUMBER.is_match(w)) {
        return None; // no number in it ('2nd-year' is words, and has equivalents)
    }
    if ws.len() >= 2 {
        // pieces joined by - _ / . : , #
        let mut forms = vec![ws.clone()];
        forms.extend(date_forms(chunk));
        if chunk.chars().any(char::is_alphabetic) || THOUSANDS.is_match(chunk) {
            forms.push(vec![ws.concat()]); // KX-7731 written KX7731; 1,250,000 written 1250000
        }
        return Some(dedupe(forms));
    }
    let word = &ws[0];
    if is_digits(word) {
        // long digit runs: order, account and phone numbers
        return if word.chars().count() >= 5 { Some(vec![vec![word.clone()]]) } else { None };
    }
    if word.chars().count() < 4 || word.chars().filter(|c| c.is_numeric()).count() < 2 {
        return None; // 'Q3', 'mp4': too common to demand exactly
    }
    let pieces: Form = PIECES.find_iter(word).map(|m| m.as_str().to_string()).collect(); // KX7731 written KX-7731
    let mut forms = vec![vec![word.clone()]];
    if pieces.len() > 1 {
        forms.push(pieces);
    }
    Some(forms)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Term {
    /// An identifier (its index in ``identifiers``), found as a whole in any of its forms.
    Identifier(usize),
    Word(String),
}

/// How a query is matched: its identifiers (each a list of word sequences that count as an exact match), its
/// meaningful words, and how much meaning search should count.
#[derive(Debug, Clone)]
pub struct QueryProfile {
    pub query: String,
    /// Every word, in order (for "contains the whole query").
    pub words: Vec<String>,
    pub identifiers: Vec<Vec<Form>>,
    pub terms: Vec<Term>,
    pub identifier_only: bool,
    pub semantic_weight: f64,
    /// The last word, when it may still be being typed: it also counts when a word in the passage starts with it.
    pub partial: Option<String>,
    /// The identifier that is the query's last chunk (it may be half typed).
    pub typing: Option<usize>,
}

/// Meaning search knows little about codes and numbers: it votes less for them.
pub const IDENTIFIER_SEMANTIC_WEIGHT: f64 = 0.25;

const STRIP: &[char] = &['.', ',', ';', ':', '!', '?', '(', ')', '[', ']', '{', '}', '"', '\'', '“', '”', '‘', '’'];

impl QueryProfile {
    pub fn new(query: &str) -> Self {
        let query = query.trim().to_string();
        let all_words = words(&query);
        let chunks: Vec<String> =
            query.split_whitespace().map(|c| c.trim_matches(STRIP).to_string()).filter(|c| !c.is_empty()).collect();
        let mut identifiers: Vec<Vec<Form>> = vec![];
        let mut plain: Vec<String> = vec![];
        let mut typing = None;
        let mut skip = false;
        for (number, chunk) in chunks.iter().enumerate() {
            if skip {
                skip = false;
                continue;
            }
            let following = chunks.get(number + 1).map(String::as_str).unwrap_or("");
            let length = chunk.chars().count();
            if is_alpha(chunk) && is_upper(chunk) && (2..=4).contains(&length) && LONG_NUMBER.is_match(following) {
                // 'PO 88213': a short capitalised prefix and its number, written 'PO 88213', 'PO-88213' or 'PO88213'
                let prefix = fold(chunk);
                let mut forms = vec![form(&[&prefix, following]), vec![format!("{prefix}{following}")]];
                if following.chars().count() >= 5 {
                    forms.push(vec![following.to_string()]);
                }
                identifiers.push(forms);
                if number + 2 == chunks.len() {
                    typing = Some(identifiers.len() - 1);
                }
                skip = true;
                continue;
            }
            match identifier_forms(chunk) {
                Some(forms) => {
                    identifiers.push(forms);
                    if number + 1 == chunks.len() {
                        typing = Some(identifiers.len() - 1);
                    }
                }
                None => plain.extend(words(chunk)),
            }
        }
        let mut meaningful: Vec<String> = plain
            .iter()
            .filter(|w| !is_stopword(w) && (w.chars().count() > 1 || is_digits(w)))
            .cloned()
            .collect();
        if identifiers.is_empty() && meaningful.is_empty() {
            // a query of only common words
            let rest: Vec<String> = plain.iter().filter(|w| !is_stopword(w)).cloned().collect();
            meaningful = if rest.is_empty() { plain.clone() } else { rest };
        }
        // What has to be found for a keyword match to count: each identifier as a whole, and each meaningful word.
        let mut terms: Vec<Term> = (0..identifiers.len()).map(Term::Identifier).collect();
        for word in dedupe(meaningful.clone()) {
            terms.push(Term::Word(word));
        }
        let identifier_only = !identifiers.is_empty() && meaningful.is_empty();
        let last = match chunks.last() {
            Some(chunk) if identifier_forms(chunk).is_none() => words(chunk),
            _ => vec![],
        };
        let partial = last.last().filter(|w| w.chars().count() >= 3 && meaningful.contains(w)).cloned();
        QueryProfile {
            query,
            words: all_words,
            identifiers,
            terms,
            identifier_only,
            semantic_weight: if identifier_only { IDENTIFIER_SEMANTIC_WEIGHT } else { 1.0 },
            partial,
            typing,
        }
    }
}

/// True when ``sequence`` occurs in ``words`` as adjacent words, in order.
pub fn contains(words: &[String], sequence: &[String]) -> bool {
    let size = sequence.len();
    size > 0 && words.len() >= size && words.windows(size).any(|window| window == sequence)
}

/// Like contains, but the last word of ``sequence`` may be only the start of a word (a half-typed identifier).
fn starts(words: &[String], sequence: &[String]) -> bool {
    let size = sequence.len();
    if size == 0 || words.len() < size {
        return false;
    }
    let (head, last) = (&sequence[..size - 1], &sequence[size - 1]);
    (0..=words.len() - size).any(|i| &words[i..i + size - 1] == head && words[i + size - 1].starts_with(last.as_str()))
}

fn has_identifier(words: &[String], forms: &[Form], typing: bool) -> bool {
    forms.iter().any(|f| if typing { starts(words, f) } else { contains(words, f) })
}

/// Whether a passage is a strong enough match for the query to show (or to answer from).
/// ``text`` is what keyword search saw for the passage (its search text and file name); ``similarity`` its cosine
/// similarity to the query, when meaning search scored it.
/// * A picture vector: its similarity must reach the model's picture floor.
/// * A query that is only identifiers, codes or dates: the passage must contain one of them exactly.
/// * The passage contains the whole query as a phrase: confident.
/// * Meaning: similarity at or above the model's calibrated floor.
/// * Keywords: the passage must contain most of the query's meaningful words (all of them for one or two words; an
///   identifier counts as one word). The last word may be a prefix, so results appear while a word is typed.
pub fn is_confident(profile: &QueryProfile, text: &str, kind: &str, similarity: Option<f64>) -> bool {
    if kind == "picture" {
        return similarity.is_some_and(|s| s >= crate::embed::CONFIDENT_PICTURE_SIMILARITY);
    }
    let ws = words(text);
    if profile.identifier_only {
        return profile
            .identifiers
            .iter()
            .enumerate()
            .any(|(number, forms)| has_identifier(&ws, forms, profile.typing == Some(number)));
    }
    if profile.words.len() >= 2 && contains(&ws, &profile.words) {
        return true;
    }
    if similarity.is_some_and(|s| s >= crate::embed::CONFIDENT_SIMILARITY) {
        return true;
    }
    if profile.terms.is_empty() {
        return false;
    }
    let vocabulary: HashSet<&str> = ws.iter().map(String::as_str).collect();
    let mut found = 0usize;
    for term in &profile.terms {
        let hit = match term {
            Term::Identifier(number) => has_identifier(&ws, &profile.identifiers[*number], profile.typing == Some(*number)),
            Term::Word(value) => {
                variants(value).iter().any(|f| vocabulary.contains(f.as_str()))
                    || vocabulary.contains(format!("{value}s").as_str())
                    || vocabulary.contains(format!("{value}es").as_str())
                    || (profile.partial.as_deref() == Some(value.as_str())
                        && vocabulary.iter().any(|w| w.starts_with(value.as_str())))
            }
        };
        found += hit as usize;
    }
    let count = profile.terms.len();
    let needed = if count <= 2 { count } else { (CONFIDENT_SHARE * count as f64).ceil() as usize };
    found >= needed
}

/// A passage's text around the first query word in it, ``width`` characters long.
pub fn snippet(text: &str, tokens: &[String], width: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = flat.chars().collect();
    let lowered: Vec<char> = casefold(&flat).chars().collect();
    let hits: Vec<usize> = tokens.iter().filter_map(|t| find_chars(&lowered, t)).collect();
    let Some(first) = hits.into_iter().min() else {
        let head: String = chars.iter().take(width).collect();
        return head + if chars.len() > width { "…" } else { "" };
    };
    let start = first.saturating_sub(width / 3);
    let piece: String = chars.iter().skip(start).take(width).collect();
    format!("{}{}{}", if start > 0 { "…" } else { "" }, piece, if start + width < chars.len() { "…" } else { "" })
}

fn find_chars(haystack: &[char], needle: &str) -> Option<usize> {
    let needle: Vec<char> = needle.chars().collect();
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle.as_slice())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|i| i.to_string()).collect()
    }

    #[test]
    fn words_follow_the_fts_tokenizer() {
        assert_eq!(words("INV-2024-0042"), s(&["inv", "2024", "0042"]));
        assert_eq!(words("Café Crème"), s(&["cafe", "creme"]));
        assert_eq!(words("snake_case"), s(&["snake", "case"]));
    }

    #[test]
    fn tokens_drop_common_words_unless_only_common() {
        assert_eq!(tokens("the invoice for April"), s(&["invoice", "april"]));
        assert_eq!(tokens("what is it"), s(&["what", "is", "it"]));
    }

    #[test]
    fn variants_make_simple_singulars_and_equivalents() {
        assert_eq!(variants("batteries"), s(&["batteries", "battery"]));
        assert_eq!(variants("boxes"), s(&["boxes", "box"]));
        assert_eq!(variants("invoices"), s(&["invoices", "invoice"]));
        assert_eq!(variants("glass"), s(&["glass"]));
        assert_eq!(variants("second"), s(&["second", "ii", "2nd"]));
        assert_eq!(variants("sem"), s(&["sem", "semester"]));
    }

    #[test]
    fn identifiers_and_dates() {
        assert_eq!(identifier_forms("INV-2024-0042").unwrap(), vec![s(&["inv", "2024", "0042"]), s(&["inv20240042"])]);
        assert!(identifier_forms("invoice").is_none());
        assert!(identifier_forms("Q3").is_none());
        assert!(identifier_forms("2nd-year").is_none());
        assert_eq!(identifier_forms("88213").unwrap(), vec![s(&["88213"])]);
        assert_eq!(identifier_forms("KX7731").unwrap(), vec![s(&["kx7731"]), s(&["kx", "7731"])]);
        let date = identifier_forms("2024-03-15").unwrap();
        assert!(date.contains(&s(&["15", "march", "2024"])));
        assert!(date.contains(&s(&["mar", "15", "2024"])));
    }

    #[test]
    fn profile_of_a_po_number() {
        let p = QueryProfile::new("PO 88213");
        assert!(p.identifier_only);
        assert_eq!(p.identifiers[0], vec![s(&["po", "88213"]), s(&["po88213"]), s(&["88213"])]);
        assert_eq!(p.typing, Some(0));
    }

    #[test]
    fn confidence() {
        let p = QueryProfile::new("pilot schedule");
        assert!(is_confident(&p, "harbour pilot schedule for the quay", "text", None));
        assert!(!is_confident(&p, "the pilot arrived late", "text", None));
        let typing = QueryProfile::new("harbour sched");
        assert!(is_confident(&typing, "harbour pilot schedule", "text", None));
        let id = QueryProfile::new("INV-2026-04");
        assert!(is_confident(&id, "Invoice number: INV-2026-04471", "text", None));
    }

    #[test]
    fn snippets_start_near_the_first_hit() {
        let text = format!("{} needle and the rest", "word ".repeat(100));
        let piece = snippet(&text, &s(&["needle"]), 60);
        assert!(piece.starts_with('…') && piece.contains("needle"));
        assert_eq!(snippet("short text", &s(&["absent"]), 240), "short text");
    }
}
