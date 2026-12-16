//! Files into searchable passages with real locations: a port of juno/extract.py (text files, DOCX, PPTX, XLSX,
//! and PDF page text; PDF tables, OCR and video frames stay with the Python app until their milestones).
//!
//! Each passage is (kind, text, location), the location an ordered JSON object as Python builds it:
//! text files {line, end_line}, DOCX {paragraph, end_paragraph}, PPTX {slide, title}, XLSX {sheet, columns, row,
//! end_row}, PDF {page}; passages under a heading also carry {section}.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Map, Value};

pub const TEXT_SUFFIXES: &[&str] =
    &[".txt", ".md", ".markdown", ".csv", ".tsv", ".log", ".rst", ".json", ".yaml", ".yml", ".html", ".htm", ".xml", ".ini", ".cfg", ".toml"];
pub const OFFICE_SUFFIXES: &[&str] = &[".docx", ".pptx", ".xlsx"];
pub const IMAGE_SUFFIXES: &[&str] = &[".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"];
pub const VIDEO_SUFFIXES: &[&str] = &[".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".mpeg", ".mpg"];

pub const CHUNK_CHARS: usize = 1400;
const MAX_TEXT_BYTES: u64 = 8 * 1024 * 1024;
const MAX_DOCUMENT_BYTES: u64 = 100 * 1024 * 1024;
const MAX_ZIP_PART: u64 = 64 * 1024 * 1024; // guards against zip bombs posing as Office files

pub type Loc = Map<String, Value>;

#[derive(Debug, Clone, PartialEq)]
pub struct Passage {
    pub kind: String,
    pub text: String,
    pub loc: Loc,
}

impl Passage {
    fn new(kind: &str, text: String, loc: Loc) -> Self {
        Passage { kind: kind.to_string(), text, loc }
    }
}

#[derive(Debug)]
pub enum ExtractError {
    /// The file type can't be searched (the message says why): status 'unsupported'.
    Unsupported(String),
    /// The file could not be read: status 'error'.
    Failed(String),
}

impl std::fmt::Display for ExtractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExtractError::Unsupported(m) | ExtractError::Failed(m) => f.write_str(m),
        }
    }
}

fn failed(message: impl std::fmt::Display) -> ExtractError {
    ExtractError::Failed(message.to_string())
}

/// Python's Path(path).suffix, lower-cased: '.pdf'; '' for '.env' or 'README'; '.' for 'name.'.
pub fn suffix(path: &str) -> String {
    let name = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    match name.rfind('.') {
        Some(at) if at > 0 => name[at..].to_lowercase(),
        _ => String::new(),
    }
}

pub fn is_media(suffix: &str) -> bool {
    IMAGE_SUFFIXES.contains(&suffix) || VIDEO_SUFFIXES.contains(&suffix)
}

/// Why a file of this type can't be searched, or None when its type is supported.
pub fn unsupported_reason(path: &str) -> Option<String> {
    let suffix = suffix(path);
    let legacy = match suffix.as_str() {
        ".doc" => Some("DOCX"),
        ".ppt" => Some("PPTX"),
        ".xls" => Some("XLSX"),
        _ => None,
    };
    if let Some(modern) = legacy {
        return Some(format!("Old {suffix} format — save it as {modern} to make it searchable"));
    }
    let supported = TEXT_SUFFIXES.contains(&suffix.as_str())
        || OFFICE_SUFFIXES.contains(&suffix.as_str())
        || suffix == ".pdf"
        || is_media(&suffix);
    if !supported {
        let what = if suffix.is_empty() { "Files without an extension".to_string() } else { suffix };
        return Some(format!("{what} can’t be searched"));
    }
    None
}

/// Passages of one document (not a picture or video: those are indexed by name until OCR reads them). PDF pages
/// with too little text are not read: their numbers go to ``deferred`` for OCR later.
pub fn extract(path: &str, deferred: &mut Vec<i64>) -> Result<Vec<Passage>, ExtractError> {
    let suffix = suffix(path);
    if let Some(reason) = unsupported_reason(path) {
        return Err(ExtractError::Unsupported(reason));
    }
    let size = std::fs::metadata(path).map_err(failed)?.len();
    let text_like = TEXT_SUFFIXES.contains(&suffix.as_str());
    if size > if text_like { MAX_TEXT_BYTES } else { MAX_DOCUMENT_BYTES } {
        return Err(ExtractError::Unsupported("File too large to index".into()));
    }
    match suffix.as_str() {
        _ if text_like => text_file(path, &suffix),
        ".pdf" => crate::pdf::pages(path, deferred),
        ".docx" => docx(path),
        ".pptx" => pptx(path),
        ".xlsx" => xlsx(path),
        _ => Err(ExtractError::Unsupported("Read by the Python app for now".into())),
    }
}

// ------------------------------------------------------------------ helpers

static SPACES: LazyLock<Regex> = LazyLock::new(|| Regex::new("[ \t\u{a0}]+").unwrap());
static BLANKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());

/// Python's str.strip(): Unicode whitespace both ends.
pub fn strip(text: &str) -> &str {
    text.trim_matches(char::is_whitespace)
}

pub fn clean(text: &str) -> String {
    let text = text.replace('\0', "").replace("\r\n", "\n").replace('\r', "\n");
    let text = SPACES.replace_all(&text, " ");
    let text = BLANKS.replace_all(&text, "\n\n");
    strip(&text).to_string()
}

fn chars(text: &str) -> usize {
    text.chars().count()
}

fn take(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

fn collapse(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Group numbered units (lines, paragraphs, rows) into ~CHUNK_CHARS passages. ``headings`` maps the numbers of units
/// that are headings to (text, level 1 or 2): a heading starts a new passage (unless the current one is still
/// short), and each passage records the heading it sits under ('Week 9 › Aim' for a sub-heading).
pub fn chunk_units(
    units: &[(i64, String)],
    kind: &str,
    start_key: &str,
    end_key: &str,
    extra: &Loc,
    headings: &HashMap<i64, (String, u8)>,
) -> Vec<Passage> {
    let mut passages = vec![];
    let mut buffer: Vec<String> = vec![];
    let (mut first, mut last): (Option<i64>, i64) = (None, 0);
    let (mut section, mut opened, mut top): (Option<String>, Option<String>, Option<String>) = (None, None, None);
    let flush = |passages: &mut Vec<Passage>, text: String, start: i64, end: i64, opened: &Option<String>| {
        let mut loc = extra.clone();
        loc.insert(start_key.into(), json!(start));
        loc.insert(end_key.into(), json!(end));
        if let Some(section) = opened {
            loc.insert("section".into(), json!(section));
        }
        passages.push(Passage::new(kind, text, loc));
    };
    let size = |buffer: &[String]| buffer.iter().map(|t| chars(t) + 1).sum::<usize>();
    for (number, text) in units {
        if strip(text).is_empty() {
            continue;
        }
        let mut text = text.clone();
        if let Some((heading, level)) = headings.get(number) {
            if !buffer.is_empty() && size(&buffer) as f64 > CHUNK_CHARS as f64 * 0.35 {
                flush(&mut passages, buffer.join("\n"), first.unwrap(), last, &opened);
                buffer.clear();
                first = None;
            }
            let heading = collapse(heading);
            if *level <= 1 {
                top = Some(take(&heading, 120));
                section = top.clone();
            } else {
                let parent = match &top {
                    Some(t) if !t.is_empty() && chars(t) > 60 => {
                        let cut = take(t, 60);
                        Some(format!("{}…", cut.rsplit_once(' ').map(|(a, _)| a.to_string()).unwrap_or(cut)))
                    }
                    other => other.clone(),
                };
                section = Some(take(
                    &match parent.filter(|p| !p.is_empty()) {
                        Some(p) => format!("{p} › {heading}"),
                        None => heading,
                    },
                    120,
                ));
            }
        }
        if !buffer.is_empty() && size(&buffer) + chars(&text) > CHUNK_CHARS {
            flush(&mut passages, buffer.join("\n"), first.unwrap(), last, &opened);
            buffer.clear();
            first = None;
        }
        if buffer.is_empty() {
            opened = section.clone();
        }
        while chars(&text) > CHUNK_CHARS * 2 {
            // one huge line: split it on its own
            flush(&mut passages, take(&text, CHUNK_CHARS), *number, *number, &opened);
            text = text.chars().skip(CHUNK_CHARS).collect();
        }
        buffer.push(text);
        first.get_or_insert(*number);
        last = *number;
    }
    if !buffer.is_empty() {
        flush(&mut passages, buffer.join("\n"), first.unwrap(), last, &opened);
    }
    passages
}

/// Bytes to text as Python's decode() does: a UTF-16 BOM, else UTF-8 (BOM dropped), else Windows-1252, else UTF-8
/// with replacement characters.
pub fn decode(data: &[u8]) -> String {
    if data.starts_with(&[0xff, 0xfe]) {
        return encoding_rs::UTF_16LE.decode_without_bom_handling(&data[2..]).0.into_owned();
    }
    if data.starts_with(&[0xfe, 0xff]) {
        return encoding_rs::UTF_16BE.decode_without_bom_handling(&data[2..]).0.into_owned();
    }
    let body = data.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(data);
    if let Ok(text) = std::str::from_utf8(body) {
        return text.to_string();
    }
    // Python's cp1252 has no character for these five bytes (the WHATWG table used by encoding_rs does)
    if !data.iter().any(|b| matches!(b, 0x81 | 0x8d | 0x8f | 0x90 | 0x9d)) {
        return encoding_rs::WINDOWS_1252.decode_without_bom_handling(data).0.into_owned();
    }
    String::from_utf8_lossy(data).into_owned()
}

static SCRIPT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?is)<script\b.*?</script>").unwrap());
static STYLE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?is)<style\b.*?</style>").unwrap());
static BREAKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)<br\s*/?>|</(p|div|li|h\d|tr)>").unwrap());
static TAGS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]+>").unwrap());

pub fn strip_markup(text: &str) -> String {
    let text = SCRIPT.replace_all(text, " ");
    let text = STYLE.replace_all(&text, " ");
    let text = BREAKS.replace_all(&text, "\n");
    let text = TAGS.replace_all(&text, " ");
    html_escape::decode_html_entities(&text).into_owned()
}

// ---------------------------------------------------------------- documents

static MD_HEADING: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(#{1,6})\s+(.+?)\s*#*$").unwrap());

fn text_file(path: &str, suffix: &str) -> Result<Vec<Passage>, ExtractError> {
    let mut text = decode(&std::fs::read(path).map_err(failed)?);
    if matches!(suffix, ".html" | ".htm" | ".xml") {
        text = strip_markup(&text);
    }
    let lines: Vec<(i64, String)> = text
        .replace("\r\n", "\n")
        .split('\n')
        .enumerate()
        .map(|(n, line)| (n as i64 + 1, line.trim_end_matches(char::is_whitespace).to_string()))
        .collect();
    let mut headings = HashMap::new();
    if matches!(suffix, ".md" | ".markdown" | ".txt") {
        for (number, line) in &lines {
            if let Some(m) = MD_HEADING.captures(line) {
                headings.insert(*number, (m[2].to_string(), m[1].len() as u8));
            }
        }
    }
    Ok(chunk_units(&lines, "text", "line", "end_line", &Loc::new(), &headings))
}

// Office files are zip archives of XML parts.

struct Office {
    archive: zip::ZipArchive<std::fs::File>,
    names: HashSet<String>,
}

impl Office {
    fn open(path: &str) -> Result<Office, ExtractError> {
        let file = std::fs::File::open(path).map_err(failed)?;
        let archive =
            zip::ZipArchive::new(file).map_err(|_| failed("Not a valid Office file (it may be password-protected)"))?;
        let names = archive.file_names().filter_map(Result::ok).map(|n| n.into_owned()).collect();
        Ok(Office { archive, names })
    }

    fn has(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    /// A part's XML text (parsed by the caller: roxmltree borrows it).
    fn part(&mut self, name: &str) -> Result<String, ExtractError> {
        let mut entry = self.archive.by_name(name).map_err(|_| failed(format!("There is no item named '{name}' in the archive")))?;
        if entry.size() > MAX_ZIP_PART {
            return Err(failed(format!("{name} is unreasonably large")));
        }
        let mut bytes = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut bytes).map_err(failed)?;
        let text = String::from_utf8(bytes).map_err(|_| failed(format!("{name}: not UTF-8 XML")))?;
        Ok(text)
    }

    /// The relationships of ``part``: id → (type, target part).
    fn rels(&mut self, part: &str) -> Result<Vec<(String, String, String)>, ExtractError> {
        let (folder, file) = part.rsplit_once('/').unwrap_or(("", part));
        let rels = format!("{folder}/_rels/{file}.rels");
        if !self.has(&rels) {
            return Ok(vec![]);
        }
        let xml = self.part(&rels)?;
        let doc = parse(&xml)?;
        Ok(doc
            .descendants()
            .filter(|n| n.tag_name().name() == "Relationship")
            .map(|rel| {
                let target = rel.attribute("Target").unwrap_or("");
                let resolved =
                    if target.starts_with('/') { target.trim_start_matches('/').to_string() } else { normpath(&format!("{folder}/{target}")) };
                (rel.attribute("Id").unwrap_or("").to_string(), rel.attribute("Type").unwrap_or("").to_string(), resolved)
            })
            .collect())
    }
}

/// os.path.normpath for a part name: '.' and '..' resolved, '/' separators.
fn normpath(path: &str) -> String {
    let mut parts: Vec<&str> = vec![];
    for piece in path.split(['/', '\\']) {
        match piece {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else {
                    parts.push("..");
                }
            }
            _ => parts.push(piece),
        }
    }
    parts.join("/")
}

fn parse(xml: &str) -> Result<roxmltree::Document<'_>, ExtractError> {
    roxmltree::Document::parse_with_options(xml, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() }).map_err(failed)
}

const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const P: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";

type Node<'a, 'i> = roxmltree::Node<'a, 'i>;

fn is(node: &Node, ns: &str, name: &str) -> bool {
    node.is_element() && node.tag_name().name() == name && node.tag_name().namespace() == Some(ns)
}

/// ElementTree's node.find('a/b/c'): the first element down that path of direct children.
fn find<'a, 'i>(node: Node<'a, 'i>, ns: &str, path: &[&str]) -> Option<Node<'a, 'i>> {
    let mut at = node;
    for name in path {
        at = at.children().find(|c| is(c, ns, name))?;
    }
    Some(at)
}

/// ElementTree's node.iter(tag): the node itself and every descendant with that tag, in document order.
fn iter<'a, 'i>(node: Node<'a, 'i>, ns: &'a str, name: &'a str) -> impl Iterator<Item = Node<'a, 'i>> + 'a {
    node.descendants().filter(move |n| is(n, ns, name))
}

fn text_of<'a>(node: &Node<'a, '_>) -> &'a str {
    node.text().unwrap_or("")
}

fn docx(path: &str) -> Result<Vec<Passage>, ExtractError> {
    let mut office = Office::open(path)?;
    let xml = office.part("word/document.xml")?;
    let doc = parse(&xml)?;
    let mut paragraphs = vec![];
    let mut headings = HashMap::new();
    let mut number = 0i64;
    if let Some(body) = find(doc.root_element(), W, &["body"]) {
        for node in body.children().filter(|n| n.is_element()) {
            match node.tag_name().name() {
                "p" => {
                    number += 1;
                    let text = docx_text(&node);
                    let level = docx_heading(&node, &text);
                    if level > 0 {
                        headings.insert(number, (text.clone(), level));
                    }
                    paragraphs.push((number, text));
                }
                "tbl" => {
                    for row in iter(node, W, "tr") {
                        number += 1;
                        let cells: Vec<String> = iter(row, W, "tc").map(|c| docx_text(&c)).filter(|c| !c.is_empty()).collect();
                        paragraphs.push((number, cells.join(" | ")));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(chunk_units(&paragraphs, "text", "paragraph", "end_paragraph", &Loc::new(), &headings))
}

static STYLED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^(heading\s*(\d)|title|subtitle)").unwrap());
static NUMBERED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\d+|[IVX]+)\.\s+\S").unwrap());
static CHAPTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^(week|chapter|part|unit|module)\s+\d").unwrap());

/// Heading level (1 = top, 2 = below it) of a heading paragraph, else 0: a heading style (Heading 1–9, Title), or a
/// short one-line paragraph that is bold throughout.
fn docx_heading(node: &Node, text: &str) -> u8 {
    if text.is_empty() || chars(text) > 90 || text.contains('\n') {
        return 0;
    }
    let style = find(*node, W, &["pPr", "pStyle"]).and_then(|s| s.attribute((W, "val"))).unwrap_or("");
    if let Some(m) = STYLED.captures(style) {
        return if style.to_lowercase().starts_with("title") || m.get(2).map(|d| d.as_str()) == Some("1") { 1 } else { 2 };
    }
    if find(*node, W, &["pPr", "outlineLvl"]).is_some() {
        return 2;
    }
    if text.trim_end_matches(char::is_whitespace).ends_with(['.', ',', ';', ':', '!', '?']) {
        return 0;
    }
    let runs: Vec<Node> = iter(*node, W, "r")
        .filter(|run| !strip(&iter(*run, W, "t").map(|t| text_of(&t)).collect::<String>()).is_empty())
        .collect();
    let bold = |run: &Node| {
        find(*run, W, &["rPr", "b"]).is_some_and(|b| !matches!(b.attribute((W, "val")).unwrap_or("true"), "0" | "false"))
    };
    if runs.is_empty() || !runs.iter().all(bold) {
        return 0;
    }
    if NUMBERED.is_match(text) || CHAPTER.is_match(text) { 1 } else { 2 }
}

fn docx_text(node: &Node) -> String {
    let mut parts = String::new();
    for item in node.descendants().filter(|n| n.is_element()) {
        match item.tag_name().name() {
            "t" => parts.push_str(text_of(&item)),
            "tab" => parts.push('\t'),
            "br" | "cr" => parts.push('\n'),
            _ => {}
        }
    }
    clean(&parts)
}

static SLIDE_PART: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^ppt/slides/slide\d+\.xml$").unwrap());
static PAGE_NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^\d+$").unwrap());

/// Sort key that orders 'slide2' before 'slide10'.
fn natural(name: &str) -> Vec<(u8, u128, String)> {
    let mut key = vec![];
    let mut digits = String::new();
    let mut other = String::new();
    for c in name.chars().chain(std::iter::once('\u{0}')) {
        if c.is_ascii_digit() {
            if !other.is_empty() {
                key.push((1, 0, std::mem::take(&mut other)));
            }
            digits.push(c);
        } else {
            if !digits.is_empty() {
                key.push((0, digits.parse().unwrap_or(0), String::new()));
                digits.clear();
            }
            if c != '\u{0}' {
                other.push(c);
            }
        }
    }
    if !other.is_empty() {
        key.push((1, 0, other));
    }
    key
}

/// The text lines of every a:p under ``node``.
fn paragraphs(node: Node) -> String {
    iter(node, A, "p")
        .filter_map(|p| {
            let line: String = iter(p, A, "t").map(|t| text_of(&t)).collect();
            let line = strip(&line);
            (!line.is_empty()).then(|| line.to_string())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn pptx(path: &str) -> Result<Vec<Passage>, ExtractError> {
    let mut office = Office::open(path)?;
    let mut slides: Vec<String> = office.names.iter().filter(|n| SLIDE_PART.is_match(n)).cloned().collect();
    slides.sort_by_key(|n| natural(n));
    let mut order = vec![];
    if office.has("ppt/presentation.xml") {
        let rels: HashMap<String, String> = office.rels("ppt/presentation.xml")?.into_iter().map(|(id, _, t)| (id, t)).collect();
        let xml = office.part("ppt/presentation.xml")?;
        let doc = parse(&xml)?;
        for slide in iter(doc.root(), P, "sldId") {
            if let Some(target) = slide.attribute((R, "id")).and_then(|id| rels.get(id)) {
                order.push(target.clone());
            }
        }
    }
    if order.is_empty() {
        order = slides;
    }
    let mut passages = vec![];
    for (number, name) in order.iter().enumerate() {
        if !office.has(name) {
            continue;
        }
        let xml = office.part(name)?;
        let doc = parse(&xml)?;
        let body = paragraphs(doc.root());
        let mut texts = vec![body.clone()];
        let notes = slide_notes(&mut office, name)?;
        if !notes.is_empty() {
            texts.push(format!("Speaker notes: {notes}"));
        }
        let text = clean(&texts.iter().filter(|t| !t.is_empty()).cloned().collect::<Vec<_>>().join("\n"));
        if text.is_empty() {
            continue;
        }
        let mut loc = Loc::new();
        loc.insert("slide".into(), json!(number + 1));
        let first_line = body.split('\n').next().unwrap_or("");
        let title = slide_title(doc.root()).filter(|t| !t.is_empty()).unwrap_or_else(|| if chars(first_line) <= 80 { first_line.to_string() } else { String::new() });
        if !strip(&title).is_empty() {
            loc.insert("title".into(), json!(take(&collapse(&title), 120)));
        }
        passages.push(Passage::new("slide", text, loc));
    }
    Ok(passages)
}

/// Text of the slide's title placeholder, if it has one ('' when the placeholder is empty).
fn slide_title(root: Node) -> Option<String> {
    for shape in iter(root, P, "sp") {
        let kind = find(shape, P, &["nvSpPr", "nvPr", "ph"]).and_then(|ph| ph.attribute("type"));
        if matches!(kind, Some("title" | "ctrTitle")) {
            return Some(find(shape, P, &["txBody"]).map(|body| paragraphs(body).replace('\n', " ")).unwrap_or_default());
        }
    }
    None
}

fn slide_notes(office: &mut Office, slide: &str) -> Result<String, ExtractError> {
    for (_, kind, target) in office.rels(slide)? {
        if kind.ends_with("/notesSlide") && office.has(&target) {
            let xml = office.part(&target)?;
            let doc = parse(&xml)?;
            let text = paragraphs(doc.root());
            return Ok(strip(&PAGE_NUMBER.replace_all(&text, "")).to_string()); // drop the slide-number placeholder
        }
    }
    Ok(String::new())
}

fn xlsx(path: &str) -> Result<Vec<Passage>, ExtractError> {
    let mut office = Office::open(path)?;
    let mut shared: Vec<String> = vec![];
    if office.has("xl/sharedStrings.xml") {
        let xml = office.part("xl/sharedStrings.xml")?;
        let doc = parse(&xml)?;
        shared = iter(doc.root(), S, "si").map(|si| iter(si, S, "t").map(|t| text_of(&t)).collect()).collect();
    }
    let rels: HashMap<String, String> = office.rels("xl/workbook.xml")?.into_iter().map(|(id, _, t)| (id, t)).collect();
    let xml = office.part("xl/workbook.xml")?;
    let workbook = parse(&xml)?;
    let mut passages = vec![];
    for sheet in iter(workbook.root(), S, "sheet") {
        let title = sheet.attribute("name").unwrap_or("Sheet");
        let target = sheet.attribute((R, "id")).and_then(|id| rels.get(id)).cloned().unwrap_or_default();
        if !office.has(&target) {
            continue;
        }
        let xml = office.part(&target)?;
        let doc = parse(&xml)?;
        let mut rows: Vec<(i64, String)> = vec![];
        for row in iter(doc.root(), S, "row") {
            let values: Vec<String> = iter(row, S, "c").map(|c| cell(&c, &shared)).filter(|v| !v.is_empty()).collect();
            if !values.is_empty() {
                let number = row.attribute("r").and_then(|r| r.trim().parse().ok()).unwrap_or(rows.len() as i64 + 1);
                rows.push((number, values.join(" | ")));
            }
        }
        let mut extra = Loc::new();
        extra.insert("sheet".into(), json!(title));
        if rows.len() > 1 {
            extra.insert("columns".into(), json!(take(&rows[0].1, 200))); // every passage of a long sheet names its columns
        }
        passages.extend(chunk_units(&rows, "sheet", "row", "end_row", &extra, &HashMap::new()));
    }
    Ok(passages)
}

fn cell(cell: &Node, shared: &[String]) -> String {
    let kind = cell.attribute("t");
    if kind == Some("inlineStr") {
        return clean(&iter(*cell, S, "t").map(|t| text_of(&t)).collect::<String>());
    }
    let Some(value) = find(*cell, S, &["v"]) else { return String::new() };
    let Some(text) = value.text() else { return String::new() };
    match kind {
        Some("s") => text.trim().parse::<usize>().ok().and_then(|i| shared.get(i)).map(|s| clean(s)).unwrap_or_default(),
        Some("b") => if text == "1" { "TRUE".into() } else { "FALSE".into() },
        _ => strip(text).to_string(),
    }
}

/// Python's text splitting for a long PDF page.
pub fn split(text: &str) -> Vec<String> {
    if chars(text) as f64 <= CHUNK_CHARS as f64 * 1.5 {
        return vec![text.to_string()];
    }
    let units: Vec<(i64, String)> = text.split('\n').enumerate().map(|(n, l)| (n as i64 + 1, l.to_string())).collect();
    chunk_units(&units, "page", "a", "b", &Loc::new(), &HashMap::new()).into_iter().map(|p| p.text).collect()
}

// ---------------------------------------------------------------- headers

/// A file's name-only passage: findable by its name before (or instead of) its text.
pub fn name_only(path: &str) -> Passage {
    let stem = Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut loc = Loc::new();
    loc.insert("name_only".into(), json!(true));
    Passage::new("file", stem, loc)
}

fn number_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Compact place for a citation row (short_location in Python): 'p. 3', 'slide 2', 'October, rows 2–3'.
pub fn short_location(kind: &str, loc: &Loc) -> String {
    let get = |k: &str| loc.get(k).map(number_text).unwrap_or_default();
    let truthy = |k: &str| loc.get(k).is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)) && v != &json!(0) && v != &json!(""));
    if kind == "picture" || truthy("visual") {
        if loc.contains_key("seconds") {
            return format!("picture at {}", crate::location::clock(loc["seconds"].as_f64().unwrap_or(0.0)));
        }
        return if loc.contains_key("page") { format!("p. {} (picture)", get("page")) } else { "picture".into() };
    }
    if loc.contains_key("seconds") {
        return format!("at {}", crate::location::clock(loc["seconds"].as_f64().unwrap_or(0.0)));
    }
    let range = |one: &str, many: &str, a: &str, b: &str| {
        if loc.get(a) == loc.get(b) { format!("{one} {}", get(a)) } else { format!("{many} {}–{}", get(a), get(b)) }
    };
    if loc.contains_key("slide") {
        return format!("slide {}", get("slide"));
    }
    if loc.contains_key("sheet") {
        return format!("{}, {}", get("sheet"), range("row", "rows", "row", "end_row"));
    }
    if loc.contains_key("page") {
        return format!("p. {}", get("page"));
    }
    if loc.contains_key("paragraph") {
        if truthy("section") {
            return get("section");
        }
        return range("¶", "¶", "paragraph", "end_paragraph");
    }
    if loc.contains_key("line") {
        return range("line", "lines", "line", "end_line");
    }
    if truthy("ocr") { "text in picture".into() } else { "text".into() }
}

/// The line put in front of a passage for search: 'travel-plan.docx · JunoSamples · Day 2 · ¶ 5–9'.
pub fn chunk_header(path: &str, folder: &str, kind: &str, loc: &Loc) -> String {
    let truthy = |v: Option<&Value>| v.is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)) && v != &json!(0) && v != &json!(""));
    let mut parts = vec![Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()];
    if !folder.is_empty() {
        parts.push(folder.to_string());
    }
    for key in ["title", "section"] {
        if truthy(loc.get(key)) {
            parts.push(number_text(&loc[key]));
        }
    }
    if truthy(loc.get("columns")) {
        parts.push(format!("columns: {}", number_text(&loc["columns"])));
    }
    let place = short_location(kind, loc);
    if !parts.contains(&place) {
        parts.push(place);
    }
    if truthy(loc.get("ocr")) && kind != "ocr" {
        parts.push("text read from the picture".into());
    }
    parts.join(" · ")
}

/// json.dumps as Python writes it (', ' and ': ' separators, non-ASCII escaped): the index stores locations so.
pub fn python_json(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
                out.push_str(&python_float(f));
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                        let mut units = [0u16; 2];
                        for unit in c.encode_utf16(&mut units) {
                            out.push_str(&format!("\\u{unit:04x}"));
                        }
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(&Value::String(key.clone()), out);
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

/// json.dumps(value, indent=2) as Python writes it (settings.json): one item per line, non-ASCII escaped.
pub fn python_json_pretty(value: &Value) -> String {
    let mut out = String::new();
    write_pretty(value, 0, &mut out);
    out
}

fn write_pretty(value: &Value, depth: usize, out: &mut String) {
    let pad = |depth: usize| "  ".repeat(depth);
    match value {
        Value::Array(items) if !items.is_empty() => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                out.push_str(if i > 0 { ",\n" } else { "\n" });
                out.push_str(&pad(depth + 1));
                write_pretty(item, depth + 1, out);
            }
            out.push('\n');
            out.push_str(&pad(depth));
            out.push(']');
        }
        Value::Object(map) if !map.is_empty() => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                out.push_str(if i > 0 { ",\n" } else { "\n" });
                out.push_str(&pad(depth + 1));
                write_json(&Value::String(key.clone()), out);
                out.push_str(": ");
                write_pretty(item, depth + 1, out);
            }
            out.push('\n');
            out.push_str(&pad(depth));
            out.push('}');
        }
        other => write_json(other, out),
    }
}

/// Python's repr of a float: '1.0', '0.1', '1765800000.25'.
pub fn python_float(f: f64) -> String {
    let text = format!("{f}");
    if f.is_finite() && !text.contains(['.', 'e', 'E']) { format!("{text}.0") } else { text }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffixes_and_support() {
        assert_eq!(suffix(r"C:\a\Report.PDF"), ".pdf");
        assert_eq!(suffix(r"C:\a\.env"), "");
        assert_eq!(suffix(r"C:\a\name."), ".");
        assert_eq!(unsupported_reason("a.doc").unwrap(), "Old .doc format — save it as DOCX to make it searchable");
        assert_eq!(unsupported_reason("a.exe").unwrap(), ".exe can’t be searched");
        assert_eq!(unsupported_reason("README").unwrap(), "Files without an extension can’t be searched");
        assert!(unsupported_reason("a.md").is_none());
    }

    #[test]
    fn cleaning_and_json() {
        assert_eq!(clean("a \t\u{a0} b\r\n\n\n\nc  "), "a b\n\nc");
        assert_eq!(python_json(&json!({"line": 1, "section": "Café ☕", "ok": true})), r#"{"line": 1, "section": "Caf\u00e9 \u2615", "ok": true}"#);
        assert_eq!(python_float(1765800000.0), "1765800000.0");
    }

    #[test]
    fn chunks_follow_headings() {
        let units: Vec<(i64, String)> =
            vec![(1, "# Intro".into()), (2, "Hello".into()), (3, "## Part".into()), (4, "World".into())];
        let headings: HashMap<i64, (String, u8)> = [(1, ("Intro".to_string(), 1)), (3, ("Part".to_string(), 2))].into();
        let passages = chunk_units(&units, "text", "line", "end_line", &Loc::new(), &headings);
        assert_eq!(passages.len(), 1);
        assert_eq!(python_json(&Value::Object(passages[0].loc.clone())), r#"{"line": 1, "end_line": 4, "section": "Intro"}"#);
    }
}
