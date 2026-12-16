//! Proof-first answers: checks a generated answer against the sources the model was given. A port of juno/proof.py
//! (its docstring explains the method: units, values, lookup, support, citations, verdict). Support is measured by
//! words only (the Python app's optional reranker is not part of the Rust app), so ``method`` is always 'words'.
//!
//! Offsets are bytes inside this module; the spans it returns are characters, as Python gives them.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use std::time::Instant;

use fancy_regex::Regex as Fancy;
use regex::Regex;
use serde::Serialize;

use crate::ask::Source;
use crate::text::{casefold, contains, variants, words, QueryProfile, MONTHS, STOPWORDS};

pub const BEYOND: &str = "Beyond your files";
pub const NOT_FOUND: &str = "I couldn’t find anything about this in your files.";
const WORD_SHARE: f64 = 0.5;
const WORD_MIN: usize = 2;
const WINDOW_CHARS: usize = 700;

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap()
}

fn fancy(pattern: &str) -> Fancy {
    Fancy::new(pattern).unwrap()
}

/// Python's re.sub for a pattern with lookarounds (or back-references), ``$1``-style replacements.
pub(crate) fn fancy_sub(pattern: &Fancy, text: &str, replacement: &str) -> String {
    pattern.replace_all(text, replacement).into_owned()
}

/// Python's round(x, n): the shortest decimal, rounded half to even on the exact value.
pub(crate) fn pyround(x: f64, digits: usize) -> f64 {
    format!("{x:.digits$}").parse().unwrap_or(x)
}

pub(crate) static BEYOND_LINE: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"(?im)^[#>*_\s]*{BEYOND}\b")));
static MARKER: LazyLock<Regex> = LazyLock::new(|| re(r"\[(\d{1,3})\]"));
static HEADING: LazyLock<Regex> = LazyLock::new(|| re(r"^\s*(?:#{1,6}\s|(?:\*\*|__)[^*_\n]+(?:\*\*|__):?\s*$)"));
static BULLET: LazyLock<Regex> = LazyLock::new(|| re(r"^[ \t]*(?:[-*•–+]|\d{1,2}[.)])[ \t]+"));
static SEARCH_LEAK: LazyLock<Fancy> = LazyLock::new(|| fancy(r"(?:(?<=[.!?])|^|(?<=\n))[ \t]*[*_`#>]*SEARCH\s*:[^\n]*"));
static NO_INFO: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"(?i)\b(?:i|we)\s+(?:couldn['’]t|could\s+not|can['’]t|cannot|did\s+not|didn['’]t|was\s+unable\s+to|am\s+unable\s+to)\s+",
        r"(?:\w+\s+){0,2}?(?:find|locate|see)\b",
        r"|\b(?:files?|documents?|sources?|passages?|records?|notes?|text|excerpts?|information|data|materials?|context)\s+",
        r"(?:\w+\s+){0,3}?(?:don['’]t|do\s+not|doesn['’]t|does\s+not|didn['’]t|did\s+not)\s+(?:\w+\s+){0,2}?",
        r"(?:mention|say|state|contain|include|cover|provide|specify|have)",
        r"|\b(?:doesn['’]t|does\s+not|don['’]t|do\s+not|didn['’]t|did\s+not)\s+(?:\w+\s+)?(?:mention|specify|state|say)",
        r"|\bno\s+(?:information|mention|record|details?)\b",
        r"|\bnot\s+(?:mentioned|stated|specified|found)\b"
    ))
});
const ABBREV_ALWAYS: &[&str] = &[
    "dr", "mr", "mrs", "ms", "prof", "st", "vs", "no", "nos", "fig", "figs", "approx", "est", "e.g", "i.e", "cf", "ca", "ref", "vol", "p",
    "pp", "para", "sec", "ch", "art", "nr", "tel", "ext", "dept", "sr", "jr", "gen", "col", "lt", "mt",
];
const ABBREV_MAYBE: &[&str] = &[
    "inc", "ltd", "co", "corp", "llc", "plc", "etc", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec", "a.m", "p.m", "min", "max", "avg", "hrs", "mins", "yrs", "al",
];
const COMMON_WORDS: &str = "the and for that this with are was were your you files file from have has had not but what which will would \
    should can could its also there their they them than then into about been being does did more most some such only very here \
    following below above these those each other any all per via both either one";
static COMMON: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| COMMON_WORDS.split_whitespace().chain(STOPWORDS.iter().copied()).collect());
const NUMBER_WORD_LIST: [(&str, &str); 26] = [
    ("two", "2"), ("three", "3"), ("four", "4"), ("five", "5"), ("six", "6"), ("seven", "7"), ("eight", "8"), ("nine", "9"),
    ("ten", "10"), ("eleven", "11"), ("twelve", "12"), ("thirteen", "13"), ("fourteen", "14"), ("fifteen", "15"), ("sixteen", "16"),
    ("seventeen", "17"), ("eighteen", "18"), ("nineteen", "19"), ("twenty", "20"), ("thirty", "30"), ("forty", "40"), ("fifty", "50"),
    ("sixty", "60"), ("seventy", "70"), ("eighty", "80"), ("ninety", "90"),
];

fn number_word(word: &str) -> Option<&'static str> {
    NUMBER_WORD_LIST.iter().find(|(w, _)| *w == word).map(|(_, d)| *d)
}

fn month_short(word: &str) -> Option<String> {
    MONTHS.contains(&word).then(|| word.chars().take(3).collect())
}

/// MONTH_NUMBER in Python: full names, their first three letters, and 'sept'.
fn month_number(word: &str) -> Option<i64> {
    if word == "sept" {
        return Some(9);
    }
    MONTHS.iter().position(|m| *m == word || m.chars().take(3).collect::<String>() == word).map(|i| i as i64 + 1)
}

fn isspace(c: char) -> bool {
    c.is_whitespace()
}

fn is_digit_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_numeric())
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn first_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn last_chars(s: &str, n: usize) -> String {
    let count = char_len(s);
    s.chars().skip(count.saturating_sub(n)).collect()
}

/// The character offset of byte offset ``at``.
fn chars_to(text: &str, at: usize) -> usize {
    text[..at.min(text.len())].chars().count()
}

// ------------------------------------------------------------------ units

/// The answer without a leaked 'SEARCH: …' line (one that is not the whole reply).
pub fn strip_search(answer: &str) -> String {
    let cleaned = fancy_sub(&SEARCH_LEAK, answer, "");
    if cleaned.trim().is_empty() { answer.to_string() } else { cleaned.trim().to_string() }
}

/// Citation markers in ``text`` as (start, end, number); a bracket glued to a word (array[0]) is not one.
pub fn markers(text: &str) -> Vec<(usize, usize, usize)> {
    MARKER
        .captures_iter(text)
        .filter_map(|m| {
            let whole = m.get(0).unwrap();
            let glued = text[..whole.start()].chars().next_back().is_some_and(char::is_alphanumeric);
            (!glued).then(|| (whole.start(), whole.end(), m[1].parse().unwrap_or(0)))
        })
        .collect()
}

/// ``text`` without citation markers (and the spaces they leave).
pub fn plain(text: &str) -> String {
    static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"[ \t]{2,}"));
    static BEFORE_STOP: LazyLock<Regex> = LazyLock::new(|| re(r"\s+([.,;:!?])"));
    let mut out = String::new();
    let mut pos = 0;
    for (start, end, _) in markers(text) {
        out.push_str(&text[pos..start]);
        pos = end;
    }
    out.push_str(&text[pos..]);
    let out = SPACES.replace_all(&out, " ");
    BEFORE_STOP.replace_all(&out, "$1").trim().to_string()
}

/// ``text`` with markers replaced by spaces (offsets kept).
fn masked(text: &str) -> String {
    let mut out = text.to_string();
    for (start, end, _) in markers(text) {
        out.replace_range(start..end, &" ".repeat(end - start));
    }
    out
}

fn ends_sentence(before: &str, after: &str) -> bool {
    static LAST_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"([A-Za-z][A-Za-z.]*)$"));
    static INITIAL: LazyLock<Regex> = LazyLock::new(|| re(r"(?:^|[\s(])[A-Z]$"));
    let token = LAST_WORD.captures(before).map(|m| m[1].to_lowercase().trim_end_matches('.').to_string()).unwrap_or_default();
    if INITIAL.is_match(before) {
        return false; // an initial: R. Patel
    }
    if ABBREV_ALWAYS.contains(&token.as_str()) {
        return false;
    }
    if ABBREV_MAYBE.contains(&token.as_str()) {
        return after.trim_start().chars().next().is_some_and(char::is_uppercase);
    }
    true
}

/// (start, end) bytes of each sentence in one line of an answer.
fn sentence_spans(line: &str) -> Vec<(usize, usize)> {
    let chars: Vec<char> = line.chars().collect();
    let mut at: Vec<usize> = line.char_indices().map(|(b, _)| b).collect();
    at.push(line.len());
    let n = chars.len();
    // a [12] marker at char i: its end
    let marker_at = |i: usize| -> Option<usize> {
        if chars.get(i) != Some(&'[') {
            return None;
        }
        let mut j = i + 1;
        while j < n && j - i - 1 < 3 && chars[j].is_ascii_digit() {
            j += 1;
        }
        (j > i + 1 && chars.get(j) == Some(&']')).then_some(j + 1)
    };
    let (mut spans, mut start, mut i, mut depth) = (vec![], 0usize, 0usize, 0usize);
    while i < n {
        let c = chars[i];
        if c == '[' {
            if let Some(end) = marker_at(i) {
                i = end;
                continue;
            }
            depth += 1;
        } else if c == '(' {
            depth += 1;
        } else if c == ')' || c == ']' {
            depth = depth.saturating_sub(1);
        } else if ".!?…".contains(c) && depth == 0 {
            let mut j = i;
            while j + 1 < n && ".!?…".contains(chars[j + 1]) {
                j += 1;
            }
            let mut k = j + 1;
            while k < n && "\"”’')*_".contains(chars[k]) {
                k += 1;
            }
            // trailing markers: (\s*[n])+
            let mut end = k;
            loop {
                let mut p = end;
                while p < n && isspace(chars[p]) {
                    p += 1;
                }
                match marker_at(p) {
                    Some(after) => end = after,
                    None => break,
                }
            }
            if end >= n || isspace(chars[end]) {
                let before: String = chars[start..i].iter().collect();
                let after: String = chars[end..].iter().collect();
                if c == '.' && j == i && !ends_sentence(&before, &after) {
                    i = end;
                    continue;
                }
                spans.push((at[start], at[end]));
                start = end;
                while start < n && isspace(chars[start]) {
                    start += 1;
                }
                i = start;
                continue;
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    if !line[at[start]..].trim().is_empty() {
        spans.push((at[start], line.trim_end().len()));
    }
    spans
}

/// The words of ``text`` that carry meaning (for support by words).
pub fn content_words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for w in words(&plain(text)) {
        let w = month_short(&w).or_else(|| number_word(&w).map(String::from)).unwrap_or(w);
        if !out.contains(&w) {
            out.push(w);
        }
    }
    let digits: HashSet<&str> = NUMBER_WORD_LIST.iter().map(|(_, d)| *d).collect();
    out.into_iter()
        .filter(|w| (char_len(w) >= 3 && !is_digit_str(w) && !COMMON.contains(w.as_str())) || digits.contains(w.as_str()))
        .collect()
}

#[derive(Debug, Clone)]
struct Unit {
    start: usize,
    end: usize,
    text: String,
    kind: &'static str,
    cites: Vec<usize>,
    status: &'static str,
    reasons: Vec<&'static str>,
    values: Vec<ProofValue>,
    support: Option<f64>,
    fin: Vec<usize>,
    moves: HashMap<usize, Option<usize>>,
    new_start: usize,
    new_end: usize,
    new_text: String,
}

fn split_units(answer: &str) -> (Vec<Unit>, usize) {
    static LINE: LazyLock<Regex> = LazyLock::new(|| re(r"[^\n]+"));
    let body_end = BEYOND_LINE.find(answer).map(|m| m.start()).unwrap_or(answer.len());
    let mut units = vec![];
    for line in LINE.find_iter(&answer[..body_end]) {
        let (base, raw) = (line.start(), line.as_str());
        if raw.trim().is_empty() {
            continue;
        }
        if HEADING.is_match(raw) {
            let lead = raw.len() - raw.trim_start().len();
            units.push(unit(answer, base + lead, base + raw.trim_end().len(), Some("connective")));
            continue;
        }
        let offset = BULLET.find(raw).map(|m| m.end()).unwrap_or(raw.len() - raw.trim_start().len());
        for (start, end) in sentence_spans(&raw[offset..]) {
            units.push(unit(answer, base + offset + start, base + offset + end, None));
        }
    }
    (units, body_end)
}

fn unit(answer: &str, start: usize, end: usize, kind: Option<&'static str>) -> Unit {
    static WORDLIKE: LazyLock<Regex> = LazyLock::new(|| re(r"[^\W_]"));
    let text = &answer[start..end];
    let bare = plain(text);
    let kind = kind.unwrap_or_else(|| {
        if !WORDLIKE.is_match(&bare) {
            "connective"
        } else if NO_INFO.is_match(&bare) {
            "no_info"
        } else if bare.ends_with(':') && extract_values(&bare).is_empty() && content_words(&bare).len() < 4 {
            "connective"
        } else {
            "claim"
        }
    });
    let mut cites: Vec<usize> = vec![];
    for (_, _, n) in markers(text) {
        if !cites.contains(&n) {
            cites.push(n);
        }
    }
    Unit {
        start,
        end,
        text: text.to_string(),
        kind,
        cites,
        status: "ok",
        reasons: vec![],
        values: vec![],
        support: None,
        fin: vec![],
        moves: HashMap::new(),
        new_start: 0,
        new_end: 0,
        new_text: String::new(),
    }
}

// ------------------------------------------------------------------ values

/// A decimal number as Python's Decimal(...).normalize() prints it in 'f' format: '1000', '12.5', '0.05'.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Dec(String);

impl Dec {
    fn parse(digits: &str) -> Option<Dec> {
        let digits = digits.replace(',', "");
        let (int, frac) = digits.split_once('.').unwrap_or((&digits, ""));
        if int.is_empty() || !int.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        Some(Dec::canonical(int, frac))
    }

    fn canonical(int: &str, frac: &str) -> Dec {
        let int = int.trim_start_matches('0');
        let frac = frac.trim_end_matches('0');
        let int = if int.is_empty() { "0" } else { int };
        Dec(if frac.is_empty() { int.to_string() } else { format!("{int}.{frac}") })
    }

    fn times_ten_to(&self, power: usize) -> Dec {
        let (int, frac) = self.0.split_once('.').unwrap_or((&self.0, ""));
        let mut frac = frac.to_string();
        while frac.len() < power {
            frac.push('0');
        }
        Dec::canonical(&format!("{int}{}", &frac[..power]), &frac[power..])
    }

    fn integral(&self) -> bool {
        !self.0.contains('.')
    }

    fn as_f64(&self) -> f64 {
        self.0.parse().unwrap_or(0.0)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum DatePart {
    Quarter(i64, i64),
    Day(Option<i64>, Option<i64>, Option<i64>),
}

#[derive(Debug, Clone)]
struct Val {
    text: String,
    kind: &'static str,
    form: Option<&'static str>,
    start: usize,
    parts: Vec<DatePart>,
    key: Option<(i64, i64)>,
    alts: Vec<Dec>,
    suffix: Option<String>,
    scaled: Option<Dec>,
}

impl Val {
    fn new(text: &str, kind: &'static str, start: usize) -> Val {
        Val { text: text.to_string(), kind, form: None, start, parts: vec![], key: None, alts: vec![], suffix: None, scaled: None }
    }
}

const EXTENSIONS: &str =
    "pdf|docx?|xlsx?|xlsm|csv|tsv|pptx?|txt|md|markdown|rtf|odt|ods|odp|png|jpe?g|gif|bmp|tiff?|webp|heic|mp4|mov|mkv|avi|webm|mp3|wav|html?|json|xml|eml|msg|zip";
const MONTHS_RE: &str =
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept(?:ember)?|Sep|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)";
static MONTH_RE: LazyLock<String> = LazyLock::new(|| format!("(?:{MONTHS_RE}|{})", MONTHS_RE.to_uppercase()));
static EMAIL: LazyLock<Regex> = LazyLock::new(|| re(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"));
static FILENAME: LazyLock<Fancy> = LazyLock::new(|| fancy(&format!(r"(?i)(?<![\w.-])[\w][\w.-]*\.(?:{EXTENSIONS})\b")));
static QUARTER: LazyLock<Regex> = LazyLock::new(|| re(r"\b(Q[1-4])\s*(?:of\s+|[-/]\s*)?(\d{4})\b|\b(\d{4})\s*[-/]?\s*(Q[1-4])\b"));
static ID_JOINED: LazyLock<Fancy> = LazyLock::new(|| fancy(r"(?<![\w-])[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+(?![\w-])"));
static ID_SHORT: LazyLock<Fancy> = LazyLock::new(|| fancy(r"(?<![\w-])[A-Za-z]{1,5}\d+[A-Za-z\d]*(?![\w-])"));
static DATES: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    let m = MONTH_RE.as_str();
    vec![
        ("iso", re(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")),
        ("dmy", re(&format!(r"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({m})\b\.?,?\s+(\d{{4}})\b"))),
        ("mdy", re(&format!(r"\b({m})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b"))),
        ("my", re(&format!(r"\b({m})\b\.?,?\s+(\d{{4}})\b"))),
        ("md", re(&format!(r"\b({m})\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b"))),
        ("dm", re(&format!(r"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({m})\b"))),
        ("slash", re(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")),
        ("dotted", re(r"\b(\d{1,2})[.-](\d{1,2})[.-](\d{4})\b")),
    ]
});
static PHONE: LazyLock<Fancy> =
    LazyLock::new(|| fancy(r"(?<![\w-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[.-]\d{3,4}(?:[.-]\d{3,4})?(?![\w-])"));
static TIME: LazyLock<Fancy> = LazyLock::new(|| fancy(r"(?<![\d:])(\d{1,2}):([0-5]\d)(?::[0-5]\d)?(?![\d:])(?:\s?([AaPp])\.?[Mm]\b\.?)?"));
static NUMBER: LazyLock<Fancy> = LazyLock::new(|| {
    fancy(concat!(
        r"(?<![\w.])(?<!\d,)([$€£¥₹]\s?)?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)(?!,\d{3})(?:st|nd|rd|th)?",
        r"(?:(\s?%|\s?per\s?cent\b)|([kKmMbB](?:n|illion)?\b|\s(?:thousand|million|billion|bn|mn)\b))?"
    ))
});

fn is_code(fragment: &str) -> bool {
    let has_letter = |s: &str| s.chars().any(|c| c.is_ascii_alphabetic());
    let has_digit = |s: &str| s.chars().any(|c| c.is_numeric());
    if !(has_letter(fragment) && has_digit(fragment)) {
        return false;
    }
    let pieces: Vec<&str> = fragment.split(['-', '_']).collect();
    pieces.iter().any(|p| !p.is_empty() && p.chars().all(char::is_alphabetic) && is_upper(p))
        || pieces.iter().any(|p| has_letter(p) && has_digit(p))
}

fn is_upper(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        if c.is_lowercase() {
            return false;
        }
        cased |= c.is_uppercase();
    }
    cased
}

fn date_parts(name: &str, g: &[String]) -> Vec<DatePart> {
    let month = |word: &str| month_number(word.to_lowercase().trim_end_matches('.')).or_else(|| month_number(&first_chars(&word.to_lowercase(), 3)));
    let int = |s: &str| s.parse::<i64>().ok();
    match name {
        "iso" => vec![DatePart::Day(int(&g[0]), int(&g[1]), int(&g[2]))],
        "dmy" => vec![DatePart::Day(int(&g[2]), month(&g[1]), int(&g[0]))],
        "mdy" => vec![DatePart::Day(int(&g[2]), month(&g[0]), int(&g[1]))],
        "my" => vec![DatePart::Day(int(&g[1]), month(&g[0]), None)],
        "md" => vec![DatePart::Day(None, month(&g[0]), int(&g[1]))],
        "dm" => vec![DatePart::Day(None, month(&g[1]), int(&g[0]))],
        _ => {
            let (a, b, mut year) = (int(&g[0]), int(&g[1]), int(&g[2]).unwrap_or(0));
            year += if year < 100 { 2000 } else { 0 };
            vec![DatePart::Day(Some(year), b, a), DatePart::Day(Some(year), a, b)] // day first or month first
        }
    }
}

/// The checkable values of ``text`` in order (see proof.py's docstring).
fn extract_values(text: &str) -> Vec<Val> {
    let mut text = masked(text);
    let mut found: Vec<Val> = vec![];
    // take: record the match and blank it out so later patterns don't find it again
    fn take(text: &mut String, found: &mut Vec<Val>, start: usize, end: usize, kind: &'static str) -> usize {
        let raw = &text[start..end];
        let s = start + raw.len() - raw.trim_start().len();
        found.push(Val::new(raw.trim(), kind, s));
        text.replace_range(start..end, &" ".repeat(end - start));
        found.len() - 1
    }
    let spans = |pattern: &Regex, text: &str| -> Vec<(usize, usize, Vec<String>)> {
        pattern
            .captures_iter(text)
            .map(|c| {
                let m = c.get(0).unwrap();
                (m.start(), m.end(), (1..c.len()).map(|i| c.get(i).map(|g| g.as_str().to_string()).unwrap_or_default()).collect())
            })
            .collect()
    };
    let fancy_spans = |pattern: &Fancy, text: &str| -> Vec<(usize, usize, Vec<String>)> {
        pattern
            .captures_iter(text)
            .filter_map(Result::ok)
            .map(|c| {
                let m = c.get(0).unwrap();
                (m.start(), m.end(), (1..c.len()).map(|i| c.get(i).map(|g| g.as_str().to_string()).unwrap_or_default()).collect())
            })
            .collect()
    };
    for (s, e, _) in spans(&EMAIL, &text) {
        let i = take(&mut text, &mut found, s, e, "identifier");
        found[i].form = Some("email");
    }
    for (s, e, _) in fancy_spans(&FILENAME, &text) {
        let i = take(&mut text, &mut found, s, e, "identifier");
        found[i].form = Some("file");
    }
    for (s, e, g) in spans(&QUARTER, &text) {
        let (quarter, year) = if !g[0].is_empty() { (g[0].clone(), g[1].clone()) } else { (g[3].clone(), g[2].clone()) };
        let i = take(&mut text, &mut found, s, e, "date");
        found[i].parts = vec![DatePart::Quarter(year.parse().unwrap_or(0), quarter[1..].parse().unwrap_or(0))];
    }
    static ORDINAL: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^\d+(?:st|nd|rd|th)$"));
    for (pattern, joined) in [(&*ID_JOINED, true), (&*ID_SHORT, false)] {
        for (s, e, _) in fancy_spans(pattern, &text) {
            let fragment = text[s..e].to_string();
            if joined && !is_code(&fragment) {
                continue;
            }
            if ORDINAL.is_match(&fragment) || ["mp3", "mp4", "h264"].contains(&fragment.to_lowercase().as_str()) {
                continue;
            }
            let i = take(&mut text, &mut found, s, e, "identifier");
            found[i].form = Some("code");
        }
    }
    static CAPITAL_START: LazyLock<Regex> = LazyLock::new(|| re(r"^[A-Z0-9]"));
    for (name, pattern) in DATES.iter() {
        for (s, e, g) in spans(pattern, &text) {
            if ["md", "dm", "my"].contains(name) && !CAPITAL_START.is_match(&text[s..e]) {
                continue; // 'may 2025' is rarely a date
            }
            let parts: Vec<DatePart> = date_parts(name, &g)
                .into_iter()
                .filter(|p| match p {
                    DatePart::Day(_, Some(month), day) => (1..=12).contains(month) && day.is_none_or(|d| (1..=31).contains(&d)),
                    _ => false,
                })
                .collect();
            if !parts.is_empty() {
                let i = take(&mut text, &mut found, s, e, "date");
                found[i].parts = parts;
            }
        }
    }
    static DIGITS: LazyLock<Regex> = LazyLock::new(|| re(r"\d+"));
    static YEAR: LazyLock<Regex> = LazyLock::new(|| re(r"^(19|20)\d\d$"));
    for (s, e, _) in fancy_spans(&PHONE, &text) {
        let digits: Vec<&str> = DIGITS.find_iter(&text[s..e]).map(|m| m.as_str()).collect();
        let joined: String = digits.concat();
        if char_len(&joined) < 7 || (digits.len() == 2 && digits.iter().all(|d| YEAR.is_match(d))) {
            continue; // a range of years, 2024-2025
        }
        let i = take(&mut text, &mut found, s, e, "identifier");
        found[i].form = Some("phone");
    }
    for (s, e, g) in fancy_spans(&TIME, &text) {
        let (hour, minute): (i64, i64) = (g[0].parse().unwrap_or(0), g[1].parse().unwrap_or(0));
        let hour = if g[2].is_empty() { hour } else { hour % 12 + if g[2].eq_ignore_ascii_case("p") { 12 } else { 0 } };
        let i = take(&mut text, &mut found, s, e, "number");
        found[i].form = Some("time");
        found[i].key = Some((hour, minute));
    }
    static THOUSANDS_DOT: LazyLock<Regex> = LazyLock::new(|| re(r"^\d{1,3}\.\d{3}$"));
    for (s, e, g) in fancy_spans(&NUMBER, &text) {
        let (digits, pct, scale) = (&g[1], &g[2], &g[3]);
        let Some(value) = Dec::parse(digits) else { continue };
        let suffix: Option<String> = if !pct.is_empty() {
            Some("%".into())
        } else if !scale.is_empty() {
            let s = scale.trim().to_lowercase().trim_end_matches('.').to_string();
            Some(match s.as_str() {
                "million" | "mn" | "millions" => "m".into(),
                "billion" | "bn" => "b".into(),
                "thousand" => "k".into(),
                _ => s,
            })
        } else {
            None
        };
        let mut alts = vec![value.clone()];
        if THOUSANDS_DOT.is_match(digits) {
            if let Some(more) = Dec::parse(&digits.replace('.', "")) {
                if !alts.contains(&more) {
                    alts.push(more); // 940.000 may be a thousands separator
                }
            }
        }
        let power = match suffix.as_deref() {
            Some("k") => Some(3),
            Some("m") => Some(6),
            Some("b") => Some(9),
            _ => None,
        };
        let i = take(&mut text, &mut found, s, e, "number");
        found[i].form = Some("number");
        found[i].scaled = power.map(|p| value.times_ten_to(p));
        found[i].suffix = suffix.filter(|x| ["%", "k", "m", "b"].contains(&x.as_str()));
        found[i].alts = alts;
    }
    found.sort_by_key(|v| v.start);
    found
}

// ------------------------------------------------------------------ lookup

#[derive(Debug, Clone)]
struct Num {
    text: String,
    alts: Vec<Dec>,
    suffix: Option<String>,
    scaled: Option<Dec>,
}

#[derive(Debug, Clone)]
struct Sentence {
    text: String,
    flat: String,
    words: HashSet<String>,
}

/// What one source offers the check: its text, file name and location label, indexed for lookup and windows.
struct Evidence {
    flat: String,
    words: Vec<String>,
    numbers: Vec<Num>,
    dates: Vec<(String, Vec<DatePart>)>,
    times: HashSet<(i64, i64)>,
    name_words: HashSet<String>,
    sentences: Vec<Vec<Sentence>>,
}

static THOUSANDS_COMMA: LazyLock<Fancy> = LazyLock::new(|| fancy(r"(?<=\d),(?=\d{3})"));
static SENTENCE_BREAK: LazyLock<Fancy> = LazyLock::new(|| fancy(r#"(?<=[.!?])\s+(?=[A-Z0-9"“(\[])"#));

fn flat(text: &str) -> String {
    casefold(text).split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Evidence {
    fn new(text: &str, name: &str, label: &str, parts: Option<&[(String, crate::extract::Loc)]>) -> Evidence {
        let full = [text, name, label].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join("\n");
        let mut ev = Evidence {
            flat: flat(&full),
            words: words(&full),
            numbers: vec![],
            dates: vec![],
            times: HashSet::new(),
            name_words: words(&format!("{name} {label}")).into_iter().collect(),
            sentences: vec![],
        };
        for value in extract_values(&full) {
            if value.kind == "date" {
                for part in &value.parts {
                    if let DatePart::Day(Some(year), _, _) = part {
                        if *year != 0 {
                            let d = Dec(year.to_string());
                            ev.numbers.push(Num { text: year.to_string(), alts: vec![d], suffix: None, scaled: None });
                        }
                    }
                }
                ev.dates.push((literal(&value.text), value.parts));
            } else if value.form == Some("time") {
                ev.times.insert(value.key.unwrap());
            } else if value.kind == "number" {
                ev.numbers.push(Num { text: value.text, alts: value.alts, suffix: value.suffix, scaled: value.scaled });
            }
        }
        let distinct: HashSet<&String> = ev.words.iter().collect();
        for (word, digits) in NUMBER_WORD_LIST {
            if distinct.contains(&word.to_string()) {
                // a source that says 'three rooms' holds the number 3
                ev.numbers.push(Num { text: word.into(), alts: vec![Dec(digits.into())], suffix: None, scaled: None });
            }
        }
        let whole = [(text.to_string(), crate::extract::Loc::new())];
        let parts = parts.filter(|p| !p.is_empty()).unwrap_or(&whole[..]);
        for (part_text, _) in parts {
            let mut pieces: Vec<(String, bool)> = vec![];
            for line in part_text.split('\n') {
                let mut last = 0;
                let mut split: Vec<&str> = vec![];
                for m in SENTENCE_BREAK.find_iter(line).filter_map(Result::ok) {
                    split.push(&line[last..m.start()]);
                    last = m.end();
                }
                split.push(&line[last..]);
                for piece in split {
                    let merge = pieces.last().is_some_and(|(previous, open)| {
                        let mut cut = previous.clone();
                        cut.pop();
                        *open && !ends_sentence(&cut, piece)
                    });
                    if merge {
                        let last = pieces.last_mut().unwrap();
                        last.0.push(' ');
                        last.0.push_str(piece); // 'No. DN-30981' is one sentence
                    } else {
                        pieces.push((piece.to_string(), true));
                    }
                }
                if let Some(last) = pieces.last_mut() {
                    last.1 = false; // a line break always ends a sentence
                }
            }
            let mut sentences = vec![];
            for (piece, _) in pieces {
                let piece = piece.trim();
                if !piece.is_empty() {
                    sentences.push(Sentence {
                        text: piece.to_string(),
                        flat: fancy_sub(&THOUSANDS_COMMA, &flat(piece), ""),
                        words: words(piece).into_iter().map(|w| month_short(&w).unwrap_or(w)).collect(),
                    });
                }
            }
            ev.sentences.push(sentences);
        }
        ev
    }
}

fn evidence(source: &Source) -> Evidence {
    let label = [source.label.as_str(), source.location.as_str()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join(" ");
    Evidence::new(&source.text, &source.filename, &label, Some(&source.parts))
}

fn literal(text: &str) -> String {
    static ORDINAL: LazyLock<Regex> = LazyLock::new(|| re(r"(\d)(?:st|nd|rd|th)\b"));
    static OF: LazyLock<Regex> = LazyLock::new(|| re(r"\bof\b|[,.]"));
    static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));
    let text = ORDINAL.replace_all(&casefold(text), "$1").into_owned();
    let text = OF.replace_all(&text, " ").into_owned();
    SPACES.replace_all(&text, " ").trim().to_string()
}

/// An identifier, e-mail or file name written the same way (ignoring case and spacing), as a whole token.
fn exact(raw: &str, flat_text: &str) -> bool {
    let needle = flat(raw);
    !needle.is_empty()
        && Fancy::new(&format!(r"(?<![\w.-]){}(?![\w-])(?!\.\w)", regex::escape(&needle)))
            .ok()
            .and_then(|p| p.is_match(flat_text).ok())
            .unwrap_or(false)
}

fn parts_match(a: &DatePart, b: &DatePart) -> bool {
    match (a, b) {
        (DatePart::Day(ay, am, ad), DatePart::Day(by, bm, bd)) => {
            if am.is_none() || am != bm {
                return false;
            }
            for (x, y) in [(ay, by), (ad, bd)] {
                if x.is_some() && y.is_some() && x != y {
                    return false;
                }
            }
            [(ay, by), (am, bm), (ad, bd)].iter().filter(|(x, y)| x.is_some() && y.is_some()).count() >= 2
        }
        _ => a == b,
    }
}

fn number_match(a: &Val, b: &Num) -> bool {
    let same = if a.suffix.is_some() && b.suffix.is_some() && a.suffix != b.suffix {
        false
    } else {
        a.alts.iter().any(|x| b.alts.contains(x))
    };
    same || a.scaled.as_ref().is_some_and(|s| b.alts.contains(s) || b.scaled.as_ref() == Some(s))
}

/// The word sequences search accepts for an identifier (QueryProfile), so search and check agree.
fn identifier_forms(raw: &str) -> Vec<Vec<String>> {
    static PHONE_LIKE: LazyLock<Regex> = LazyLock::new(|| re(r"^[\d\s().+-]+$"));
    static DIGITS: LazyLock<Regex> = LazyLock::new(|| re(r"\d+"));
    let mut forms: Vec<Vec<String>> = vec![];
    for chunk in QueryProfile::new(raw).identifiers {
        forms.extend(chunk);
    }
    let digits: Vec<String> = DIGITS.find_iter(raw).map(|m| m.as_str().to_string()).collect();
    if PHONE_LIKE.is_match(raw) && digits.len() > 1 {
        forms.push(digits.clone()); // a phone number written with other separators
        forms.push(vec![digits.concat()]);
    }
    let mut unique = vec![];
    for f in forms {
        if !unique.contains(&f) {
            unique.push(f);
        }
    }
    unique
}

/// 'exact', 'equivalent' or None: is ``value`` present in the evidence of one source?
fn lookup(value: &Val, ev: &Evidence) -> Option<&'static str> {
    if value.kind == "number" && value.form == Some("time") {
        return value.key.filter(|k| ev.times.contains(k)).map(|_| "exact");
    }
    if value.kind == "number" {
        let raw = flat(&value.text);
        let matches: Vec<&Num> = ev.numbers.iter().filter(|n| number_match(value, n)).collect();
        if matches.is_empty() {
            return None;
        }
        return Some(if matches.iter().any(|n| flat(&n.text) == raw) { "exact" } else { "equivalent" });
    }
    if exact(&value.text, &ev.flat) {
        return Some("exact");
    }
    if value.kind == "date" {
        let lit = literal(&value.text);
        if ev.dates.iter().any(|(l, _)| *l == lit) {
            return Some("exact");
        }
        if value.parts.iter().any(|a| ev.dates.iter().any(|(_, parts)| parts.iter().any(|b| parts_match(a, b)))) {
            return Some("equivalent");
        }
        match value.parts[0] {
            DatePart::Quarter(year, quarter) => {
                // Q3 2024 written as 'Q3 … 2024'
                let found = contains(&ev.words, &[format!("q{quarter}")]) && ev.words.contains(&year.to_string());
                return found.then_some("equivalent");
            }
            DatePart::Day(Some(year), Some(month), None) => {
                // January 2027 written as 'the 2027 renewal in January'
                let short: String = MONTHS[(month - 1) as usize].chars().take(3).collect();
                let wanted = [short, year.to_string()];
                if ev.sentences.iter().flatten().any(|s| wanted.iter().all(|w| s.words.contains(w))) {
                    return Some("equivalent");
                }
                return None;
            }
            _ => return None,
        }
    }
    if matches!(value.form, Some("email") | Some("file")) {
        return None;
    }
    identifier_forms(&value.text).iter().any(|f| contains(&ev.words, f)).then_some("equivalent")
}

/// Short strings that show a value is in a sentence (to pick the window; the verdict uses lookup).
fn needles(value: &Val) -> HashSet<String> {
    let raw = flat(&value.text);
    let mut out: HashSet<String> = HashSet::new();
    out.insert(raw.clone());
    out.insert(fancy_sub(&THOUSANDS_COMMA, &raw, "").trim_start_matches(['$', '€', '£', '¥', '₹', ' ']).to_string());
    if value.kind == "number" && value.form == Some("number") {
        out.extend(value.alts.iter().map(|a| a.0.clone()));
    }
    out.retain(|n| !n.is_empty());
    out
}

// ------------------------------------------------------------------ support

fn found_words(claim_words: &[String], words: &HashSet<String>) -> usize {
    claim_words
        .iter()
        .filter(|w| {
            let mut forms = variants(w);
            forms.push(format!("{w}s"));
            forms.push(format!("{w}es"));
            forms.iter().any(|f| words.contains(f))
        })
        .count()
}

#[derive(Debug, Clone)]
struct Window {
    part: Option<usize>,
    sentence: String,
    /// the text around the sentence (Python's reranker reads it; kept so windows match Python's)
    #[allow(dead_code)]
    text: String,
    found: usize,
}

struct Claim {
    unit: usize,
    values: Vec<Val>,
    words: Vec<String>,
    found: Vec<(usize, Vec<Option<&'static str>>)>,
    windows: HashMap<usize, Window>,
    scores: HashMap<usize, (f64, bool)>,
}

impl Claim {
    fn found(&self, n: usize) -> &[Option<&'static str>] {
        &self.found.iter().find(|(m, _)| *m == n).unwrap().1
    }
}

/// The best window of a source for a claim.
fn window(claim_words: &[String], claim_needles: &[HashSet<String>], ev: &Evidence) -> Window {
    let mut best: Option<(usize, usize)> = None;
    let mut best_key: Option<(usize, usize, i64)> = None;
    for (p, sentences) in ev.sentences.iter().enumerate() {
        for (i, sentence) in sentences.iter().enumerate() {
            let hits = claim_needles.iter().filter(|needles| needles.iter().any(|n| sentence.flat.contains(n.as_str()))).count();
            let key = (hits, found_words(claim_words, &sentence.words), -(char_len(&sentence.text) as i64));
            if best_key.is_none_or(|b| key > b) {
                best = Some((p, i));
                best_key = Some(key);
            }
        }
    }
    let Some((p, i)) = best else {
        return Window { part: None, sentence: String::new(), text: String::new(), found: found_words(claim_words, &ev.name_words) };
    };
    let sentences = &ev.sentences[p];
    // One sentence either side; short lines (forms, table rows, slides) read on while the window stays short.
    let (mut low, mut high) = (i.saturating_sub(1), (i + 2).min(sentences.len()));
    let mut size: usize = sentences[low..high].iter().map(|s| char_len(&s.text) + 1).sum();
    while size < WINDOW_CHARS / 2 && (low > 0 || high < sentences.len()) {
        if low > 0 {
            low -= 1;
            size += char_len(&sentences[low].text) + 1;
        }
        if high < sentences.len() && size < WINDOW_CHARS / 2 {
            high += 1;
            size += char_len(&sentences[high - 1].text) + 1;
        }
    }
    let around = &sentences[low..high];
    let mut all = ev.name_words.clone();
    for s in around {
        all.extend(s.words.iter().cloned());
    }
    let join = |items: &[Sentence]| items.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
    let mut text = join(around);
    if char_len(&text) > WINDOW_CHARS {
        // keep the best sentence whole and trim its neighbours
        let core = first_chars(&sentences[i].text, WINDOW_CHARS);
        let room = WINDOW_CHARS.saturating_sub(char_len(&core)) / 2;
        let before = if room > 0 { last_chars(&join(&sentences[low..i]), room) } else { String::new() };
        let after = if room > 0 { first_chars(&join(&sentences[i + 1..high]), room) } else { String::new() };
        text = [before, core, after].into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>().join(" ");
    }
    Window { part: Some(p), sentence: sentences[i].text.clone(), text, found: found_words(claim_words, &all) }
}

fn word_support(claim_words: &[String], window: &Window) -> (f64, bool) {
    let total = claim_words.len();
    let share = if total > 0 { window.found as f64 / total as f64 } else { 0.0 };
    (pyround(share, 3), window.found >= WORD_MIN && share >= WORD_SHARE)
}

// ------------------------------------------------------------------ the check

#[derive(Debug, Clone, Serialize)]
pub struct ProofValue {
    pub text: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub status: String,
    pub source: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProofUnit {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub kind: String,
    pub cites: Vec<usize>,
    pub status: String,
    pub reasons: Vec<String>,
    pub values: Vec<ProofValue>,
    pub support: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Proof {
    pub units: Vec<ProofUnit>,
    pub claims: usize,
    pub verified: usize,
    pub method: String,
    pub ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Cited {
    pub number: usize,
    pub part: Option<usize>,
    pub highlight: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Flag {
    pub start: usize,
    pub end: usize,
    pub sentence: String,
    pub reasons: Vec<String>,
    pub values: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Checked {
    pub answer: String,
    pub proof: Proof,
    pub cited: Vec<Cited>,
    pub refused: Option<String>,
    pub unverified_text: Option<String>,
    pub flags: Vec<Flag>,
}

/// Checks ``answer`` (markers = source numbers) against ``sources``; see proof.check in Python.
pub fn check(answer: &str, sources: &[Source], question: &str, not_found: &str) -> Checked {
    let started = Instant::now();
    let answer = strip_search(answer.trim());
    let (mut units, body_end) = split_units(&answer);
    let rest = answer[body_end..].to_string();
    let numbers: Vec<usize> = sources.iter().map(|s| s.n).collect();
    let evidences: HashMap<usize, Evidence> = sources.iter().map(|s| (s.n, evidence(s))).collect();
    let asked = Evidence::new(question, "", "", None);

    let mut claims: Vec<Claim> = vec![];
    for (u, unit) in units.iter_mut().enumerate() {
        // Only claims keep citations: a no_info sentence or a heading never carries one.
        if unit.kind != "claim" {
            continue;
        }
        unit.fin = unit.cites.iter().copied().filter(|n| numbers.contains(n)).collect();
        let values: Vec<Val> = extract_values(&unit.text).into_iter().filter(|v| lookup(v, &asked).is_none()).collect();
        let bare = plain(&unit.text);
        let words = content_words(&bare);
        let needles: Vec<HashSet<String>> = values.iter().map(needles).collect();
        let found = numbers.iter().map(|n| (*n, values.iter().map(|v| lookup(v, &evidences[n])).collect())).collect();
        let windows: HashMap<usize, Window> = numbers.iter().map(|n| (*n, window(&words, &needles, &evidences[n]))).collect();
        let scores = numbers.iter().map(|n| (*n, word_support(&words, &windows[n]))).collect();
        claims.push(Claim { unit: u, values, words, found, windows, scores });
    }
    for claim in &claims {
        decide(claim, &mut units[claim.unit], &numbers);
    }

    let claim_units: Vec<&Unit> = units.iter().filter(|u| u.kind == "claim").collect();
    let verified = claim_units.iter().filter(|u| u.status == "ok").count();
    let surviving: usize = units.iter().map(|u| u.fin.len()).sum();
    let mut refused = None;
    if claim_units.is_empty() && units.iter().any(|u| u.kind == "no_info") {
        refused = Some("unverified".to_string()); // only says the files don't cover it
    } else if !claim_units.is_empty() && verified == 0 && surviving == 0 {
        refused = Some("unverified".to_string());
    }
    let claim_count = claim_units.len();

    let (text, order) = rebuild(&answer, &mut units, &rest, refused.is_none());
    let mut cited = vec![];
    for number in &order {
        let mut best: Option<(f64, &Window)> = None;
        for claim in &claims {
            if units[claim.unit].fin.contains(number) {
                let score = claim.scores[number].0;
                if best.is_none_or(|(b, _)| score > b) {
                    best = Some((score, &claim.windows[number]));
                }
            }
        }
        cited.push(Cited {
            number: *number,
            part: best.and_then(|(_, w)| w.part),
            highlight: best.map(|(_, w)| w.sentence.clone()).unwrap_or_default(),
        });
    }
    let display: HashMap<usize, usize> = order.iter().enumerate().map(|(d, n)| (*n, d + 1)).collect();
    let proof_units: Vec<ProofUnit> = units
        .iter()
        .map(|u| ProofUnit {
            start: chars_to(&text, u.new_start),
            end: chars_to(&text, u.new_end),
            text: u.new_text.clone(),
            kind: u.kind.into(),
            cites: u.fin.iter().filter_map(|n| display.get(n).copied()).collect(),
            status: u.status.into(),
            reasons: u.reasons.iter().map(|r| r.to_string()).collect(),
            values: u.values.iter().map(|v| ProofValue { source: v.source.and_then(|s| display.get(&s).copied()), ..v.clone() }).collect(),
            support: u.support,
        })
        .collect();
    let proof = Proof {
        units: proof_units,
        claims: claim_count,
        verified,
        method: "words".into(),
        ms: pyround(started.elapsed().as_secs_f64() * 1000.0, 1),
    };
    if refused.is_some() {
        return Checked { answer: not_found.into(), proof, cited: vec![], refused, unverified_text: Some(text), flags: vec![] };
    }
    let flags = proof
        .units
        .iter()
        .filter(|u| u.status == "flagged")
        .map(|u| Flag {
            start: u.start,
            end: u.end,
            sentence: u.text.clone(),
            reasons: u.reasons.clone(),
            values: u.values.iter().filter(|v| v.status == "missing").map(|v| v.text.clone()).collect(),
        })
        .collect();
    Checked { answer: text, proof, cited, refused: None, unverified_text: None, flags }
}

/// For a claim with values found somewhere: the sources to cite (cited ones holding a value first, then the fewest
/// others that hold the rest). None when the claim has no value found in any source.
fn value_cover(claim: &Claim, unit: &Unit) -> Option<Vec<usize>> {
    let values = &claim.values;
    if values.is_empty() || !claim.found.iter().any(|(_, f)| f.iter().any(Option::is_some)) {
        return None;
    }
    let cited: Vec<usize> = unit.fin.iter().copied().filter(|n| claim.found.iter().any(|(m, _)| m == n)).collect();
    let mut keep: Vec<usize> = cited.iter().copied().filter(|n| claim.found(*n).iter().any(Option::is_some)).collect();
    let mut covered: HashSet<usize> =
        keep.iter().flat_map(|n| claim.found(*n).iter().enumerate().filter(|(_, s)| s.is_some()).map(|(i, _)| i)).collect();
    let mut others: Vec<usize> = claim.found.iter().map(|(n, _)| *n).filter(|n| !keep.contains(n)).collect();
    // a source the claim does not cite is added for a weak value only if its words also support the claim
    let holds = |n: usize, i: usize| claim.found(n)[i].is_some() && (!weak(&values[i]) || claim.scores[&n].1);
    loop {
        let missing: Vec<usize> = (0..values.len()).filter(|i| !covered.contains(i) && others.iter().any(|n| holds(*n, *i))).collect();
        if missing.is_empty() {
            break;
        }
        // the source holding most of the missing values; the first of equals
        let count = |n: usize| missing.iter().filter(|i| holds(n, **i)).count();
        let mut best = others[0];
        for n in &others[1..] {
            if count(*n) > count(best) {
                best = *n;
            }
        }
        keep.push(best);
        others.retain(|n| *n != best);
        covered.extend(claim.found(best).iter().enumerate().filter(|(_, s)| s.is_some()).map(|(i, _)| i));
    }
    (!keep.is_empty()).then_some(keep)
}

/// A small whole number, a bare year or a date without its day or year: in too many passages to place a citation on
/// its own.
fn weak(value: &Val) -> bool {
    if value.kind == "date" {
        return value.parts.iter().any(|p| matches!(p, DatePart::Day(None, _, _) | DatePart::Day(_, _, None)));
    }
    if value.kind != "number" || value.form != Some("number") || value.suffix.is_some() || !value.text.chars().next().is_some_and(|c| c.is_numeric()) {
        return false;
    }
    let number = &value.alts[0];
    let n = number.as_f64();
    number.integral() && (n < 100.0 || (1900.0..=2100.0).contains(&n))
}

fn decide(claim: &Claim, unit: &mut Unit, numbers: &[usize]) {
    let cited = unit.fin.clone();
    let fin: Vec<usize> = if let Some(cover) = value_cover(claim, unit) {
        cover // values decide: kept, added, and cited sources without any value dropped
    } else if claim.words.len() < WORD_MIN && claim.values.is_empty() {
        cited.clone() // too short to judge ("Friday [1].")
    } else {
        let mut fin = vec![];
        let mut spare: Vec<usize> = numbers.iter().copied().filter(|n| !cited.contains(n) && claim.scores[n].1).collect();
        spare.sort_by(|a, b| claim.scores[b].0.partial_cmp(&claim.scores[a].0).unwrap_or(std::cmp::Ordering::Equal));
        for n in &cited {
            if claim.scores[n].1 {
                fin.push(*n);
            } else if !spare.is_empty() {
                fin.push(spare.remove(0)); // moved to the best supporting source
            }
        }
        if cited.is_empty() && !spare.is_empty() {
            fin.push(spare[0]);
        }
        let mut unique = vec![];
        for n in fin {
            if !unique.contains(&n) {
                unique.push(n);
            }
        }
        unique
    };
    unit.moves = moves(&cited, &fin);
    for (i, value) in claim.values.iter().enumerate() {
        // a value only in a source the claim does not cite is missing
        let holders: Vec<usize> = fin.iter().copied().filter(|n| claim.found(*n)[i].is_some()).collect();
        let status = holders.first().map(|h| claim.found(*h)[i].unwrap()).unwrap_or("missing");
        unit.values.push(ProofValue { text: value.text.clone(), kind: value.kind.into(), status: status.into(), source: holders.first().copied() });
    }
    if unit.values.iter().any(|v| v.status == "missing") {
        unit.reasons.push("value_not_in_sources");
    }
    if fin.is_empty() {
        unit.reasons.push("no_source");
    }
    unit.status = if unit.reasons.is_empty() { "ok" } else { "flagged" };
    unit.support = fin.iter().map(|n| claim.scores[n].0).fold(None, |best: Option<f64>, s| Some(best.map_or(s, |b| b.max(s))));
    unit.fin = fin;
}

/// {old: new or None}: how the unit's markers change.
fn moves(cited: &[usize], fin: &[usize]) -> HashMap<usize, Option<usize>> {
    let mut added: Vec<usize> = fin.iter().copied().filter(|n| !cited.contains(n)).collect();
    let mut out = HashMap::new();
    for n in cited {
        if fin.contains(n) {
            continue;
        }
        out.insert(*n, if added.is_empty() { None } else { Some(added.remove(0)) });
    }
    out
}

/// The unit's text with its markers changed (moved, dropped, added) and, with ``display``, renumbered.
fn rewrite(text: &str, unit: &Unit, display: Option<&HashMap<usize, usize>>, keep: bool) -> String {
    static TRAILING: LazyLock<Regex> = LazyLock::new(|| re(r"(?:\s*\[\d{1,3}\])+\s*$"));
    static STOP: LazyLock<Regex> = LazyLock::new(|| re(r#"\s*[.!?…]+["”’)*_]*\s*$"#));
    static REPEATED: LazyLock<Fancy> = LazyLock::new(|| fancy(r"(\[\d+\])(\s*\1)+"));
    static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"[ \t]{2,}"));
    static BEFORE_STOP: LazyLock<Fancy> = LazyLock::new(|| fancy(r"[ \t]+(?=[.!?,;:])"));
    let display = display.filter(|d| !d.is_empty());
    let shown = |n: usize| display.map(|d| d[&n]).unwrap_or(n);
    let (mut out, mut pos, mut carried) = (String::new(), 0, HashSet::new());
    for (start, end, n) in markers(text) {
        out.push_str(&text[pos..start]);
        pos = end;
        let new = if unit.fin.contains(&n) { Some(n) } else { unit.moves.get(&n).copied().flatten() };
        if let (Some(new), true) = (new, keep) {
            carried.insert(new);
            out.push_str(&format!("[{}]", shown(new)));
        }
    }
    out.push_str(&text[pos..]);
    let mut new_text = out;
    let extra: Vec<usize> = if keep { unit.fin.iter().copied().filter(|n| !carried.contains(n)).collect() } else { vec![] };
    if !extra.is_empty() {
        let tags: String = extra.iter().map(|n| format!("[{}]", shown(*n))).collect();
        if TRAILING.is_match(&new_text) {
            new_text = format!("{}{tags}", new_text.trim_end());
        } else if let Some(stop) = STOP.find(&new_text) {
            new_text = format!("{} {tags}{}", &new_text[..stop.start()], new_text[stop.start()..].trim_start());
        } else {
            new_text = format!("{} {tags}", new_text.trim_end());
        }
    }
    if new_text != text {
        new_text = fancy_sub(&REPEATED, &new_text, "$1");
        let spaced = SPACES.replace_all(&new_text, " ").into_owned();
        new_text = fancy_sub(&BEFORE_STOP, &spaced, "").trim().to_string();
    }
    new_text
}

/// (text, order): the answer with every unit rewritten and citations numbered by first appearance.
fn rebuild(answer: &str, units: &mut [Unit], rest: &str, keep: bool) -> (String, Vec<usize>) {
    let mut order = vec![];
    if keep {
        for unit in units.iter() {
            let probe = rewrite(&unit.text, unit, None, true);
            for (_, _, n) in markers(&probe) {
                if !order.contains(&n) {
                    order.push(n);
                }
            }
        }
    }
    let display: HashMap<usize, usize> = order.iter().enumerate().map(|(d, n)| (*n, d + 1)).collect();
    let (mut out, mut pos) = (String::new(), 0);
    for unit in units.iter_mut() {
        out.push_str(&answer[pos..unit.start]);
        let new = rewrite(&unit.text, unit, Some(&display), keep);
        unit.new_start = out.len();
        unit.new_end = out.len() + new.len();
        out.push_str(&new);
        unit.new_text = new;
        pos = unit.end;
    }
    out.push_str(&answer[pos..answer.len() - rest.len()]);
    let body = out.trim_end();
    let mut rest = rest.to_string();
    if !rest.is_empty() && BEYOND_LINE.replace_all(&rest, "").trim_matches([' ', '*', '_', ':', '\n']).is_empty() {
        rest = String::new(); // an empty "Beyond your files" heading
    }
    let text = if rest.is_empty() { body.to_string() } else { format!("{body}\n\n{}", rest.trim_start()) };
    let text = text.trim().to_string();
    let lead = out.len() - out.trim_start().len();
    if lead > 0 {
        for unit in units.iter_mut() {
            unit.new_start -= lead;
            unit.new_end -= lead;
        }
    }
    (text, order)
}
