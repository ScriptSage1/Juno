//! Code search, the reading side (juno/code_search.py CodeIndex.search): find code in the tracked folders by what it
//! does, by name, and by who calls it, for the MCP server's search_code tool.
//!
//! The index (code.sqlite in the data folder) is built by the indexer (crate::code_index); this opens it without
//! writing.
//! Ranking is reciprocal-rank fusion of the keyword list (FTS5, BM25 with symbol and file names weighted 3) and the
//! meaning list (EmbeddingGemma vectors), plus a boost when the query names a symbol outright. Each function or class
//! lists its callers and callees from a call graph built from the stored chunks (precision first: an unknown call
//! target gives no edge).

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path};
use std::sync::LazyLock;

use fancy_regex::Regex as FancyRegex;
use regex::Regex;
use rusqlite::{params_from_iter, Connection, OpenFlags};
use serde::Serialize;
use serde_json::Value;

pub(crate) const SCHEMA: &str = "code-v1";
const RRF_K: f64 = 60.0; // tried 5-60 on the benchmark: differences within one question
const CANDIDATES: usize = 60;
const EXACT_BOOST: f64 = 1.0; // beats any fused score (at most 2 / 61)
const NEIGHBOURS: usize = 6;
const SNIPPET_LINES: usize = 14;
const SNIPPET_CHARS: usize = 900;
const STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on", "with", "what", "where", "which", "how", "does", "do",
    "it", "that", "this", "by", "from", "when", "who", "be", "as", "at", "its", "into", "there", "code", "function", "functions",
    "method", "file", "files", "find", "show", "me", "i", "we", "called", "call", "calls",
];

static CAMEL: LazyLock<FancyRegex> = LazyLock::new(|| FancyRegex::new(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+").unwrap());
static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z0-9]+").unwrap());
static DOTTED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z_][A-Za-z0-9_.]*").unwrap());

#[derive(Debug)]
pub struct CodeIndexMissing(pub String);

impl std::fmt::Display for CodeIndexMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// '_embed_missing' → [embed, missing]; 'IndexBusy' → [index, busy]; 'HTTPServer2' → [http, server, 2].
pub fn split_identifier(name: &str) -> Vec<String> {
    let mut parts = vec![];
    for piece in name.split('_') {
        for found in CAMEL.find_iter(piece).flatten() {
            parts.push(found.as_str().to_lowercase());
        }
    }
    parts.retain(|p| !p.is_empty());
    parts
}

/// Search terms of a question: identifier parts, lower case, no stop words, in order, once each.
pub fn query_terms(query: &str) -> Vec<String> {
    let mut terms: Vec<String> = vec![];
    let spaced = query.replace('_', " ");
    for token in WORD.find_iter(&spaced) {
        let token = token.as_str();
        let mut parts = split_identifier(token);
        if parts.is_empty() {
            parts = vec![token.to_lowercase()];
        }
        for part in parts {
            let digits = part.chars().all(|c| c.is_ascii_digit());
            if !STOP.contains(&part.as_str()) && !terms.contains(&part) && (part.chars().count() > 1 || digits) {
                terms.push(part);
            }
        }
    }
    terms
}

/// Identifiers the query names outright: '_embed_missing', 'IndexBusy', 'search()', 'Index.search'. Sorted (Python
/// keeps them in a set, whose order differs from run to run).
pub fn named_symbols(query: &str) -> Vec<String> {
    let mut names = HashSet::new();
    for token in DOTTED.find_iter(query) {
        let token = token.as_str().trim_matches('.');
        let last = token.rsplit('.').next().unwrap_or("");
        if last.is_empty() {
            continue;
        }
        let mixed = last.chars().skip(1).any(|c| c.is_uppercase()) && last.chars().any(|c| c.is_lowercase());
        let looks_code = last.contains('_') || token.contains('.') || mixed;
        if looks_code || query.contains(&format!("{token}(")) {
            names.insert(last.to_string());
        }
    }
    let mut names: Vec<String> = names.into_iter().collect();
    names.sort();
    names
}

/// Test code: listed after the code under test, so real callers are not crowded out by the NEIGHBOURS cap.
fn is_test(path: &str) -> bool {
    let p = Path::new(path);
    let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let stem = p.file_stem().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let parents = p.parent().map(|parent| {
        parent.components().any(|c| match c {
            Component::Normal(part) => ["test", "tests", "__tests__", "spec"].contains(&part.to_string_lossy().to_lowercase().as_str()),
            _ => false,
        })
    });
    name.starts_with("test_") || stem.ends_with("_test") || parents.unwrap_or(false)
}

/// str.splitlines: every line break Python knows.
pub(crate) fn split_lines(text: &str) -> Vec<&str> {
    let mut lines = vec![];
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if matches!(c, '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}') {
            lines.push(&text[start..i]);
            let mut end = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(j, '\n')) = chars.peek() {
                    chars.next();
                    end = j + 1;
                }
            }
            start = end;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

// ------------------------------------------------------------------ the call graph

#[derive(Clone)]
struct GraphChunk {
    path: String,
    symbol: String,
    kind: String,
    def_line: i64,
    calls: Vec<String>,
    call_lines: Vec<i64>,
}

impl GraphChunk {
    fn name(&self) -> &str {
        self.symbol.rsplit('.').next().unwrap_or("")
    }
}

type Key = (String, i64);
/// An insertion-ordered dict of (path, def line) → symbol, as Python's dicts are.
type Found = Vec<(Key, String)>;

fn insert(found: &mut Found, key: Key, symbol: String) {
    match found.iter_mut().find(|(k, _)| *k == key) {
        Some(slot) => slot.1 = symbol,
        None => found.push((key, symbol)),
    }
}

#[derive(Default)]
struct CallGraph {
    /// (path, def line) → callers [(path, line of the call, symbol)] / callees [(path, def line, symbol)]
    callers: HashMap<Key, Vec<(String, i64, String)>>,
    callees: HashMap<Key, Vec<(String, i64, String)>>,
}

impl CallGraph {
    fn add(&mut self, a: (&str, i64, &str), b: (String, i64, String), at: i64) {
        let out = self.callees.entry((a.0.to_string(), a.1)).or_default();
        if !out.contains(&b) {
            out.push(b.clone());
        }
        let into = self.callers.entry((b.0, b.1)).or_default();
        let site = (a.0.to_string(), if at != 0 { at } else { a.1 }, a.2.to_string());
        if !into.contains(&site) {
            into.push(site);
        }
    }

    fn build(chunks: &[GraphChunk]) -> CallGraph {
        let mut defs: HashMap<String, Found> = HashMap::new();
        let mut by_symbol: HashMap<String, Found> = HashMap::new();
        let mut classes: HashMap<String, Vec<String>> = HashMap::new();
        let mut modules: HashMap<String, HashSet<String>> = HashMap::new();
        for c in chunks {
            if (c.kind == "function" || c.kind == "class") && c.def_line != 0 {
                let key = (c.path.clone(), c.def_line);
                insert(defs.entry(c.name().to_string()).or_default(), key.clone(), c.symbol.clone());
                insert(by_symbol.entry(c.symbol.clone()).or_default(), key, c.symbol.clone());
                if c.kind == "class" {
                    classes.entry(c.name().to_lowercase().trim_start_matches('_').to_string()).or_default().push(c.symbol.clone());
                }
            }
            let stem = Path::new(&c.path).file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
            modules.entry(stem).or_default().insert(c.path.clone());
        }
        let empty = Found::new();
        let resolve = |caller: &GraphChunk, call: &str| -> Found {
            let (receiver, name) = match call.rsplit_once('.') {
                Some((r, n)) => (r, n),
                None => ("", call),
            };
            let in_file = |found: &Found| -> Found { found.iter().filter(|(k, _)| k.0 == caller.path).cloned().collect() };
            if receiver.is_empty() {
                let options = defs.get(name).unwrap_or(&empty);
                let local = in_file(options);
                return if local.len() == 1 {
                    local
                } else if options.len() == 1 {
                    options.clone()
                } else {
                    vec![]
                };
            }
            if receiver == "self" || receiver == "cls" {
                if let Some((owner, _)) = caller.symbol.rsplit_once('.') {
                    let own = in_file(by_symbol.get(&format!("{owner}.{name}")).unwrap_or(&empty));
                    if !own.is_empty() {
                        return own;
                    }
                }
                let local = in_file(defs.get(name).unwrap_or(&empty));
                return if local.len() == 1 { local } else { vec![] };
            }
            if let Some(files) = modules.get(&receiver.to_lowercase()) {
                let found: Found = by_symbol.get(name).unwrap_or(&empty).iter().filter(|(k, _)| files.contains(&k.0)).cloned().collect();
                if found.len() == 1 {
                    return found;
                }
            }
            let mut found = Found::new();
            let owner_key = receiver.to_lowercase().trim_start_matches('_').replace('_', "");
            for owner in classes.get(&owner_key).into_iter().flatten() {
                for (k, v) in by_symbol.get(&format!("{owner}.{name}")).unwrap_or(&empty) {
                    insert(&mut found, k.clone(), v.clone());
                }
            }
            if found.len() == 1 { found } else { vec![] }
        };
        let mut graph = CallGraph::default();
        let mut seen = HashSet::new();
        for c in chunks {
            if c.calls.is_empty() || !seen.insert((c.path.clone(), c.def_line)) {
                continue;
            }
            let lines = if c.call_lines.len() == c.calls.len() { c.call_lines.clone() } else { vec![0; c.calls.len()] };
            for (call, at) in c.calls.iter().zip(lines) {
                for ((path, line), symbol) in resolve(c, call) {
                    if (path.as_str(), line) != (c.path.as_str(), c.def_line) {
                        graph.add((&c.path, c.def_line, &c.symbol), (path, line, symbol), at);
                    }
                }
            }
        }
        graph
    }
}

// ------------------------------------------------------------------ the index

#[derive(Debug, Clone, Serialize)]
pub struct CodeResult {
    pub path: String,
    pub lines: String,
    pub symbol: Option<String>,
    pub kind: String,
    pub matched_by: Vec<String>,
    pub snippet: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub def_line: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callers: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callees: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub more_callers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub more_callees: Option<usize>,
}

pub struct CodeIndex {
    con: Connection,
    version: Option<i64>,
    vectors: Option<(Vec<i64>, Vec<Vec<f32>>)>,
    graph: Option<CallGraph>,
}

fn like(path: &str) -> String {
    format!("%{}%", path.replace('\\', "/").replace('%', "").replace('_', "\\_"))
}

/// Stored paths keep Windows backslashes; the filter matches both spellings.
const PATH_CLAUSE: &str = "REPLACE(chunks.path, '\\', '/') LIKE ? ESCAPE '\\'";

impl CodeIndex {
    /// Opens code.sqlite without ever writing to it.
    pub fn open(db: &Path) -> Result<CodeIndex, CodeIndexMissing> {
        if !db.exists() {
            return Err(CodeIndexMissing("There is no code index yet.".into()));
        }
        // A normal connection that never writes: SQLite's read-only mode cannot open a WAL database whose -shm is gone.
        let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX)
            .map_err(|_| CodeIndexMissing("There is no code index yet.".into()))?;
        let _ = con.busy_timeout(std::time::Duration::from_secs(10));
        let schema: Option<String> = con.query_row("SELECT value FROM meta WHERE key='schema'", [], |r| r.get(0)).ok();
        if schema.as_deref() != Some(SCHEMA) {
            return Err(CodeIndexMissing("The code index was made by a different version of Juno.".into()));
        }
        Ok(CodeIndex { con, version: None, vectors: None, graph: None })
    }

    /// Drops the cached vectors and graph when another connection changed the file (the app re-indexed).
    fn fresh(&mut self) {
        let version: Option<i64> = self.con.query_row("PRAGMA data_version", [], |r| r.get(0)).ok();
        if version != self.version {
            self.version = version;
            self.vectors = None;
            self.graph = None;
        }
    }

    fn graph(&mut self) -> &CallGraph {
        self.fresh();
        if self.graph.is_none() {
            let mut chunks = vec![];
            if let Ok(mut statement) =
                self.con.prepare("SELECT path, start, end, symbol, kind, def_line, calls FROM chunks WHERE kind IN ('function','class')")
            {
                let rows = statement.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                        r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                        r.get::<_, Option<i64>>(5)?.unwrap_or(0),
                        r.get::<_, Option<String>>(6)?.unwrap_or_default(),
                    ))
                });
                for (path, symbol, kind, def_line, calls) in rows.into_iter().flatten().flatten() {
                    // [[name, line], ...] (or plain names)
                    let stored: Vec<Value> = serde_json::from_str(if calls.is_empty() { "[]" } else { &calls }).unwrap_or_default();
                    let names = stored.iter().map(|x| x.get(0).unwrap_or(x).as_str().unwrap_or("").to_string()).collect();
                    let lines = stored.iter().map(|x| if x.is_array() { x[1].as_i64().unwrap_or(0) } else { 0 }).collect();
                    chunks.push(GraphChunk { path, symbol, kind, def_line, calls: names, call_lines: lines });
                }
            }
            self.graph = Some(CallGraph::build(&chunks));
        }
        self.graph.as_ref().unwrap()
    }

    fn keyword_ranks(&self, query: &str, path: Option<&str>) -> Vec<i64> {
        let terms = query_terms(query);
        if terms.is_empty() {
            return vec![];
        }
        let mut sql = String::from("SELECT fts.rowid FROM fts JOIN chunks ON chunks.id = fts.rowid WHERE fts MATCH ?");
        let mut args: Vec<Value> = vec![Value::from(terms.iter().map(|t| format!("\"{t}\"")).collect::<Vec<_>>().join(" OR "))];
        if let Some(path) = path {
            sql += &format!(" AND {PATH_CLAUSE}");
            args.push(Value::from(like(path)));
        }
        sql += " ORDER BY bm25(fts, 1.0, 3.0) LIMIT ?";
        args.push(Value::from(CANDIDATES));
        self.ids(&sql, &args)
    }

    fn ids(&self, sql: &str, args: &[Value]) -> Vec<i64> {
        let Ok(mut statement) = self.con.prepare(sql) else { return vec![] };
        let params = args.iter().map(|v| match v {
            Value::String(s) => rusqlite::types::Value::Text(s.clone()),
            Value::Number(n) => rusqlite::types::Value::Integer(n.as_i64().unwrap_or(0)),
            _ => rusqlite::types::Value::Null,
        });
        statement
            .query_map(params_from_iter(params), |r| r.get::<_, i64>(0))
            .map(|rows| rows.flatten().collect())
            .unwrap_or_default()
    }

    fn meaning_ranks(&mut self, query_vector: Option<&[f32]>, path: Option<&str>) -> Vec<i64> {
        let Some(query) = query_vector else { return vec![] };
        self.fresh();
        if self.vectors.is_none() {
            let mut ids = vec![];
            let mut rows = vec![];
            if let Ok(mut statement) = self.con.prepare("SELECT id, vector FROM vectors ORDER BY id") {
                for (id, blob) in statement.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))).into_iter().flatten().flatten() {
                    ids.push(id);
                    rows.push(blob.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect());
                }
            }
            self.vectors = Some((ids, rows));
        }
        let (ids, rows) = self.vectors.as_ref().unwrap();
        if ids.is_empty() || rows[0].len() != query.len() {
            return vec![];
        }
        let allowed: Option<HashSet<i64>> =
            path.map(|p| self.ids(&format!("SELECT id FROM chunks WHERE {PATH_CLAUSE}"), &[Value::from(like(p))]).into_iter().collect());
        let mut scored: Vec<(f32, i64)> = ids
            .iter()
            .zip(rows)
            .filter(|(id, _)| allowed.as_ref().is_none_or(|a| a.contains(id)))
            .map(|(id, row)| (row.iter().zip(query).map(|(a, b)| a * b).sum::<f32>(), *id))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.into_iter().take(CANDIDATES).map(|(_, id)| id).collect()
    }

    fn exact_ids(&self, query: &str, path: Option<&str>) -> Vec<i64> {
        let mut out = vec![];
        for name in named_symbols(query) {
            let mut sql = String::from("SELECT id FROM chunks WHERE kind IN ('function','class') AND (symbol = ? OR symbol LIKE ? ESCAPE '\\')");
            let mut args = vec![Value::from(name.clone()), Value::from(format!("%.{}", name.replace('_', "\\_")))];
            if let Some(path) = path {
                sql += &format!(" AND {PATH_CLAUSE}");
                args.push(Value::from(like(path)));
            }
            out.extend(self.ids(&(sql + " ORDER BY start"), &args));
        }
        out
    }

    /// Ranked chunks. ``query_vector``: the query's EmbeddingGemma vector (None: keyword and names only).
    pub fn search(&mut self, query: &str, limit: usize, query_vector: Option<&[f32]>, path: Option<&str>) -> Vec<CodeResult> {
        let lists = [("keyword", self.keyword_ranks(query, path)), ("meaning", self.meaning_ranks(query_vector, path))];
        let mut order: Vec<i64> = vec![]; // first-seen order, as Python's dict keeps it
        let mut scores: HashMap<i64, f64> = HashMap::new();
        let mut signals: HashMap<i64, HashSet<&str>> = HashMap::new();
        let mut add = |id: i64, score: f64, signal: &'static str, order: &mut Vec<i64>| {
            if !scores.contains_key(&id) {
                order.push(id);
            }
            *scores.entry(id).or_insert(0.0) += score;
            signals.entry(id).or_default().insert(signal);
        };
        for (signal, ranked) in &lists {
            for (rank, id) in ranked.iter().enumerate() {
                add(*id, 1.0 / (RRF_K + rank as f64 + 1.0), signal, &mut order);
            }
        }
        for id in self.exact_ids(query, path) {
            add(id, EXACT_BOOST, "name", &mut order);
        }
        order.sort_by(|a, b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal)); // stable, as sorted()
        let mut results = vec![];
        let mut seen = HashSet::new();
        for id in order {
            let row = self.con.query_row("SELECT path, start, end, symbol, kind, text, def_line FROM chunks WHERE id=?1", [id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                    r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                    r.get::<_, Option<String>>(5)?.unwrap_or_default(),
                    r.get::<_, Option<i64>>(6)?.unwrap_or(0),
                ))
            });
            let Ok((file, start, end, symbol, kind, text, def_line)) = row else { continue };
            let key = if symbol.is_empty() { (file.clone(), start.to_string()) } else { (file.clone(), symbol.clone()) };
            let key = (key.0, key.1, symbol.is_empty());
            if !seen.insert(key) {
                continue;
            }
            let mut matched: Vec<String> = signals[&id].iter().map(|s| s.to_string()).collect();
            matched.sort();
            let snippet: String = split_lines(&text).into_iter().take(SNIPPET_LINES).collect::<Vec<_>>().join("\n").chars().take(SNIPPET_CHARS).collect();
            let mut result = CodeResult {
                path: file.clone(),
                lines: format!("{start}-{end}"),
                symbol: (!symbol.is_empty()).then(|| symbol.clone()),
                kind,
                matched_by: matched,
                snippet,
                def_line: (def_line != 0 && def_line != start).then_some(def_line), // a window of a long function, or a decorated one
                callers: None,
                callees: None,
                more_callers: None,
                more_callees: None,
            };
            if def_line != 0 {
                let graph = self.graph();
                let key = (file.clone(), def_line);
                let mut callers = graph.callers.get(&key).cloned().unwrap_or_default();
                let mut callees = graph.callees.get(&key).cloned().unwrap_or_default();
                callers.sort_by_key(|n| is_test(&n.0));
                callees.sort_by_key(|n| is_test(&n.0));
                let label = |(p, line, sym): &(String, i64, String)| format!("{sym} ({p}:{line})");
                result.callers = Some(callers.iter().take(NEIGHBOURS).map(label).collect());
                result.callees = Some(callees.iter().take(NEIGHBOURS).map(label).collect());
                result.more_callers = (callers.len() > NEIGHBOURS).then(|| callers.len() - NEIGHBOURS);
                result.more_callees = (callees.len() > NEIGHBOURS).then(|| callees.len() - NEIGHBOURS);
            }
            results.push(result);
            if results.len() >= limit {
                break;
            }
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words() {
        assert_eq!(split_identifier("_embed_missing"), ["embed", "missing"]);
        assert_eq!(split_identifier("IndexBusy"), ["index", "busy"]);
        assert_eq!(split_identifier("HTTPServer2"), ["http", "server", "2"]);
        assert_eq!(query_terms("where is the IndexBusy error raised"), ["index", "busy", "error", "raised"]);
        assert_eq!(named_symbols("what calls Index.search and _embed_missing() or run()"), ["_embed_missing", "run", "search"]);
        assert!(is_test(r"C:\code\tests\helpers.py") && is_test("test_x.py") && !is_test(r"C:\code\juno\index.py"));
        assert_eq!(split_lines("a\r\nb\rc\n"), ["a", "b", "c"]);
    }
}
