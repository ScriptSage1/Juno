//! Code search, the building side (juno/code_search.py: chunks, CodeIndex.update_root, keep_roots, embed_missing):
//! code.sqlite in the data folder, which the reading side (crate::code_search) and the MCP server's search_code use.
//!
//! * Chunks: Python is split by its syntax tree (ruff's parser stands in for Python's ast): the module header, each
//!   function and method, each class header with its member list; functions longer than MAX_FUNCTION_LINES in
//!   overlapping windows. Other languages, and Python that does not parse: WINDOW-line windows.
//! * Each Python function lists the calls in its body ('name' or 'receiver.name', with the line of the first use), in
//!   the order Python's ast.NodeVisitor meets them, so the call graph comes out the same.
//! * Keyword rows (FTS5): the chunk's text plus the camelCase parts of its identifiers, and a names column (symbol,
//!   its words, the file name's words) that search weighs higher.
//! * Vectors: EmbeddingGemma, titled with the file name and symbol, stored as Python stores them.
//!
//! Rows match the ones Python writes (rust/parity/code_parity.py); the only freedom is the order of the extra
//! camelCase words, which Python takes from a set.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use rusqlite::{params, Connection, ErrorCode, OptionalExtension};
use ruff_python_ast::{self as ast, Expr, InterpolatedStringElement, Stmt};
use ruff_text_size::{Ranged, TextSize};
use serde_json::{json, Value};
use unicode_normalization::UnicodeNormalization;

use crate::code_search::{split_identifier, split_lines, SCHEMA};
use crate::embed::{Embedder, SIGNATURE};
use crate::extract::{python_json, suffix};

pub const CODE_SUFFIXES: &[&str] = &[
    ".py", ".pyw", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".go", ".rs", ".java", ".kt", ".kts", ".c", ".h", ".cc", ".cpp", ".cxx",
    ".hpp", ".cs", ".rb", ".php", ".swift", ".scala", ".lua", ".sh", ".bash", ".ps1", ".sql", ".r", ".dart", ".vue", ".svelte", ".zig",
    ".m", ".mm", ".pl", ".ex", ".exs", ".erl", ".hs", ".ml", ".fs", ".jl", ".cmd", ".bat",
];
/// Folders of installed or generated code: never the user's own (discovery already drops dot-folders and the like).
const SKIP_PARTS: &[&str] = &[
    "node_modules", "__pycache__", ".venv", "venv", "site-packages", "dist-packages", "graphify-out", ".tox", ".mypy_cache",
    ".pytest_cache", "bower_components", "vendor", ".next", ".nuxt",
];
pub const MAX_FILE_BYTES: u64 = 2 * (1 << 20);
const MAX_FUNCTION_LINES: usize = 80;
const WINDOW: usize = 60;
const STEP: usize = 50;
const EMBED_BATCH: usize = 32;
const COMMIT_EVERY: usize = 50;

const DDL: &str = "
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, root TEXT, sig TEXT);
CREATE INDEX IF NOT EXISTS files_root ON files(root);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, start INTEGER, end INTEGER, symbol TEXT, kind TEXT,
                                  text TEXT, def_line INTEGER, calls TEXT);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, names, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS vectors(id INTEGER PRIMARY KEY, vector BLOB);
";

static IDENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z_][A-Za-z0-9_]*").unwrap());
static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z0-9]+").unwrap());

// ------------------------------------------------------------------ Python's string rules

/// str.isspace: Unicode white space plus the four information separators Python counts too.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(text: &str) -> &str {
    text.trim_matches(py_space)
}

fn py_rstrip(text: &str) -> &str {
    text.trim_end_matches(py_space)
}

/// '\n'.join(lines[a:b]) with Python's slice rules (1-based a..=b, clamped, empty when b < a).
fn join(lines: &[&str], first: usize, last: usize) -> String {
    let a = first.saturating_sub(1).min(lines.len());
    let b = last.min(lines.len());
    if b <= a {
        return String::new();
    }
    lines[a..b].join("\n")
}

/// Whether ``path`` is a code file this index reads (by suffix, outside installed-package folders).
pub fn is_code(path: &str) -> bool {
    let p = Path::new(path);
    if !CODE_SUFFIXES.contains(&suffix(path).as_str()) {
        return false;
    }
    !p.parent().is_some_and(|parent| {
        parent.components().any(|c| matches!(c, Component::Normal(part) if SKIP_PARTS.contains(&part.to_string_lossy().to_lowercase().as_str())))
    })
}

/// Words FTS should also see: the camelCase parts of identifiers (snake_case already splits on '_'). Python takes
/// the identifiers from a set (any order); here they come in order of first use.
pub fn code_words(text: &str) -> String {
    let mut seen = HashSet::new();
    let mut extra = vec![];
    for ident in IDENT.find_iter(text).map(|m| m.as_str()) {
        if !seen.insert(ident) {
            continue;
        }
        if ident.chars().skip(1).any(|c| c.is_ascii_uppercase()) && ident.chars().any(|c| c.is_ascii_lowercase()) {
            extra.extend(split_identifier(ident));
        }
    }
    extra.join(" ")
}

/// The file's text as Python's read_source reads it: None when over the size limit or binary.
pub fn read_source(path: &str) -> std::io::Result<Option<String>> {
    use std::io::Read;
    let mut data = vec![];
    std::fs::File::open(path)?.take(MAX_FILE_BYTES + 1).read_to_end(&mut data)?;
    if data.len() as u64 > MAX_FILE_BYTES || data[..data.len().min(4096)].contains(&0) {
        return Ok(None);
    }
    let body = data.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&data);
    if let Ok(text) = std::str::from_utf8(body) {
        return Ok(Some(text.to_string()));
    }
    // Python's cp1252 has no character for these five bytes (the WHATWG table used by encoding_rs does)
    if !data.iter().any(|b| matches!(b, 0x81 | 0x8d | 0x8f | 0x90 | 0x9d)) {
        return Ok(Some(encoding_rs::WINDOWS_1252.decode_without_bom_handling(&data).0.into_owned()));
    }
    Ok(Some(String::from_utf8_lossy(&data).into_owned()))
}

// ------------------------------------------------------------------ chunks

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub start: usize, // first line, 1-based
    pub end: usize,   // last line, inclusive
    pub symbol: String,
    pub kind: &'static str, // function | class | module | block
    pub text: String,
    pub def_line: usize, // the def / class line; 0 for a block
    pub calls: Vec<String>,
    pub call_lines: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn windows(lines: &[&str], first: usize, last: usize, symbol: &str, kind: &'static str, header: Option<&str>, def_line: usize) -> Vec<Chunk> {
    let mut out = vec![];
    let mut start = first;
    while start <= last {
        let end = last.min(start + WINDOW - 1);
        let mut body = join(lines, start, end);
        if let Some(header) = header.filter(|h| !h.is_empty() && start != first) {
            body = format!("{header}\n    ...\n{body}");
        }
        if !py_strip(&body).is_empty() {
            out.push(Chunk { start, end, symbol: symbol.into(), kind, text: body, def_line, calls: vec![], call_lines: vec![] });
        }
        if end == last {
            break;
        }
        start += STEP;
    }
    out
}

pub fn window_chunks(source: &str) -> Vec<Chunk> {
    let lines = split_lines(source);
    if lines.is_empty() {
        return vec![];
    }
    windows(&lines, 1, lines.len(), "", "block", None, 0)
}

pub fn chunks_of(path: &str, source: &str) -> Vec<Chunk> {
    let lower = path.to_lowercase();
    if lower.ends_with(".py") || lower.ends_with(".pyw") {
        python_chunks(source)
    } else {
        window_chunks(source)
    }
}

/// Line numbers as Python's parser counts them (\n, \r\n and \r end a line).
struct Lines(Vec<u32>);

impl Lines {
    fn new(source: &str) -> Lines {
        let bytes = source.as_bytes();
        let mut starts = vec![0u32];
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'\n' => starts.push(i as u32 + 1),
                b'\r' if bytes.get(i + 1) == Some(&b'\n') => {
                    starts.push(i as u32 + 2);
                    i += 1;
                }
                b'\r' => starts.push(i as u32 + 1),
                _ => {}
            }
            i += 1;
        }
        Lines(starts)
    }

    fn line(&self, at: TextSize) -> usize {
        self.0.partition_point(|&s| s <= at.to_u32())
    }
}

/// Python normalises identifiers to NFKC.
fn ident(name: &str) -> String {
    if name.is_ascii() {
        name.to_string()
    } else {
        name.nfkc().collect()
    }
}

/// The calls in a function body, as juno's _Calls visitor (an ast.NodeVisitor) collects them: 'name' for f(),
/// 'receiver.name' for x.f() (receiver = the last name before the dot; '?' when it is not a name), each once, with
/// the line of its first use. Children are visited in the order of Python's ast fields (a nested def's decorators
/// after its body, a dict's keys before its values, parameter defaults after the parameters).
struct Calls<'a> {
    lines: &'a Lines,
    names: Vec<String>,
    at: Vec<usize>,
}

impl Calls<'_> {
    fn body(&mut self, body: &[Stmt]) {
        for stmt in body {
            self.stmt(stmt);
        }
    }

    fn exprs<'e>(&mut self, exprs: impl IntoIterator<Item = &'e Expr>) {
        for e in exprs {
            self.expr(e);
        }
    }

    fn opt(&mut self, e: Option<&Expr>) {
        if let Some(e) = e {
            self.expr(e);
        }
    }

    /// ast.arguments: posonlyargs, args, vararg, kwonlyargs, kw_defaults, kwarg, defaults.
    fn parameters(&mut self, p: &ast::Parameters) {
        for a in p.posonlyargs.iter().chain(&p.args) {
            self.opt(a.parameter.annotation.as_deref());
        }
        if let Some(v) = &p.vararg {
            self.opt(v.annotation.as_deref());
        }
        for a in &p.kwonlyargs {
            self.opt(a.parameter.annotation.as_deref());
        }
        for a in &p.kwonlyargs {
            self.opt(a.default.as_deref());
        }
        if let Some(k) = &p.kwarg {
            self.opt(k.annotation.as_deref());
        }
        for a in p.posonlyargs.iter().chain(&p.args) {
            self.opt(a.default.as_deref());
        }
    }

    fn type_params(&mut self, params: Option<&ast::TypeParams>) {
        for p in params.into_iter().flat_map(|p| &p.type_params) {
            match p {
                ast::TypeParam::TypeVar(t) => {
                    self.opt(t.bound.as_deref());
                    self.opt(t.default.as_deref());
                }
                ast::TypeParam::TypeVarTuple(t) => self.opt(t.default.as_deref()),
                ast::TypeParam::ParamSpec(t) => self.opt(t.default.as_deref()),
            }
        }
    }

    fn arguments(&mut self, a: &ast::Arguments) {
        self.exprs(&a.args);
        for k in &a.keywords {
            self.expr(&k.value);
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::FunctionDef(f) => {
                self.parameters(&f.parameters);
                self.body(&f.body);
                for d in &f.decorator_list {
                    self.expr(&d.expression);
                }
                self.opt(f.returns.as_deref());
                self.type_params(f.type_params.as_deref());
            }
            Stmt::ClassDef(c) => {
                if let Some(a) = &c.arguments {
                    self.arguments(a);
                }
                self.body(&c.body);
                for d in &c.decorator_list {
                    self.expr(&d.expression);
                }
                self.type_params(c.type_params.as_deref());
            }
            Stmt::Return(s) => self.opt(s.value.as_deref()),
            Stmt::Delete(s) => self.exprs(&s.targets),
            Stmt::TypeAlias(s) => {
                self.expr(&s.name);
                self.type_params(s.type_params.as_deref());
                self.expr(&s.value);
            }
            Stmt::Assign(s) => {
                self.exprs(&s.targets);
                self.expr(&s.value);
            }
            Stmt::AugAssign(s) => {
                self.expr(&s.target);
                self.expr(&s.value);
            }
            Stmt::AnnAssign(s) => {
                self.expr(&s.target);
                self.expr(&s.annotation);
                self.opt(s.value.as_deref());
            }
            Stmt::For(s) => {
                self.expr(&s.target);
                self.expr(&s.iter);
                self.body(&s.body);
                self.body(&s.orelse);
            }
            Stmt::While(s) => {
                self.expr(&s.test);
                self.body(&s.body);
                self.body(&s.orelse);
            }
            Stmt::If(s) => {
                self.expr(&s.test);
                self.body(&s.body);
                for clause in &s.elif_else_clauses {
                    self.opt(clause.test.as_ref());
                    self.body(&clause.body);
                }
            }
            Stmt::With(s) => {
                for item in &s.items {
                    self.expr(&item.context_expr);
                    self.opt(item.optional_vars.as_deref());
                }
                self.body(&s.body);
            }
            Stmt::Match(s) => {
                self.expr(&s.subject);
                for case in &s.cases {
                    // patterns hold no calls
                    self.opt(case.guard.as_deref());
                    self.body(&case.body);
                }
            }
            Stmt::Raise(s) => {
                self.opt(s.exc.as_deref());
                self.opt(s.cause.as_deref());
            }
            Stmt::Try(s) => {
                self.body(&s.body);
                for ast::ExceptHandler::ExceptHandler(h) in &s.handlers {
                    self.opt(h.type_.as_deref());
                    self.body(&h.body);
                }
                self.body(&s.orelse);
                self.body(&s.finalbody);
            }
            Stmt::Assert(s) => {
                self.expr(&s.test);
                self.opt(s.msg.as_deref());
            }
            Stmt::Expr(s) => self.expr(&s.value),
            _ => {}
        }
    }

    fn comprehensions(&mut self, generators: &[ast::Comprehension]) {
        for g in generators {
            self.expr(&g.target);
            self.expr(&g.iter);
            self.exprs(&g.ifs);
        }
    }

    fn elements<'e>(&mut self, elements: impl IntoIterator<Item = &'e InterpolatedStringElement>) {
        for element in elements {
            if let InterpolatedStringElement::Interpolation(i) = element {
                self.expr(&i.expression);
                if let Some(spec) = &i.format_spec {
                    self.elements(spec.elements.iter());
                }
            }
        }
    }

    fn record(&mut self, call: &ast::ExprCall) {
        let name = match call.func.as_ref() {
            Expr::Name(n) => Some(ident(n.id.as_str())),
            Expr::Attribute(a) => {
                let receiver = match a.value.as_ref() {
                    Expr::Name(n) => ident(n.id.as_str()),
                    Expr::Attribute(b) => ident(b.attr.as_str()),
                    _ => "?".into(),
                };
                Some(format!("{receiver}.{}", ident(a.attr.as_str())))
            }
            _ => None,
        };
        if let Some(name) = name {
            if !self.names.contains(&name) {
                self.names.push(name);
                self.at.push(self.lines.line(call.start()));
            }
        }
    }

    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::BoolOp(x) => self.exprs(&x.values),
            Expr::Named(x) => {
                self.expr(&x.target);
                self.expr(&x.value);
            }
            Expr::BinOp(x) => {
                self.expr(&x.left);
                self.expr(&x.right);
            }
            Expr::UnaryOp(x) => self.expr(&x.operand),
            Expr::Lambda(x) => {
                if let Some(p) = &x.parameters {
                    self.parameters(p);
                }
                self.expr(&x.body);
            }
            Expr::If(x) => {
                self.expr(&x.test);
                self.expr(&x.body);
                self.expr(&x.orelse);
            }
            Expr::Dict(x) => {
                for item in &x.items {
                    self.opt(item.key.as_ref());
                }
                for item in &x.items {
                    self.expr(&item.value);
                }
            }
            Expr::Set(x) => self.exprs(&x.elts),
            Expr::ListComp(x) => {
                self.expr(&x.elt);
                self.comprehensions(&x.generators);
            }
            Expr::SetComp(x) => {
                self.expr(&x.elt);
                self.comprehensions(&x.generators);
            }
            Expr::Generator(x) => {
                self.expr(&x.elt);
                self.comprehensions(&x.generators);
            }
            Expr::DictComp(x) => {
                self.opt(x.key.as_deref());
                self.expr(&x.value);
                self.comprehensions(&x.generators);
            }
            Expr::Await(x) => self.expr(&x.value),
            Expr::Yield(x) => self.opt(x.value.as_deref()),
            Expr::YieldFrom(x) => self.expr(&x.value),
            Expr::Compare(x) => self.exprs(x.operands.iter()),
            Expr::Call(x) => {
                self.record(x);
                self.expr(&x.func);
                self.arguments(&x.arguments);
            }
            Expr::FString(x) => {
                for part in x.value.iter() {
                    if let ast::FStringPartRef::FString(f) = part {
                        self.elements(f.elements.iter());
                    }
                }
            }
            Expr::TString(x) => {
                for t in x.value.iter() {
                    self.elements(t.elements.iter());
                }
            }
            Expr::Attribute(x) => self.expr(&x.value),
            Expr::Subscript(x) => {
                self.expr(&x.value);
                self.expr(&x.slice);
            }
            Expr::Starred(x) => self.expr(&x.value),
            Expr::List(x) => self.exprs(&x.elts),
            Expr::Tuple(x) => self.exprs(&x.elts),
            Expr::Slice(x) => {
                self.opt(x.lower.as_deref());
                self.opt(x.upper.as_deref());
                self.opt(x.step.as_deref());
            }
            _ => {}
        }
    }
}

struct PythonChunker<'a> {
    lines: Vec<&'a str>,
    at: Lines,
    out: Vec<Chunk>,
    covered: Vec<(usize, usize)>,
}

impl PythonChunker<'_> {
    /// The first line of a def or class: its first decorator's, if any.
    fn start_of(&self, stmt: &Stmt) -> Option<(usize, usize)> {
        let (name, decorators) = match stmt {
            Stmt::FunctionDef(f) => (&f.name, &f.decorator_list),
            Stmt::ClassDef(c) => (&c.name, &c.decorator_list),
            _ => return None,
        };
        let def_line = self.at.line(name.start());
        let first = decorators.iter().map(|d| self.at.line(d.expression.start())).fold(def_line, usize::min);
        Some((first, def_line))
    }

    fn visit(&mut self, body: &[Stmt], prefix: &str) {
        for stmt in body {
            let Some((first, def_line)) = self.start_of(stmt) else { continue };
            let last = self.at.line(stmt.end());
            self.covered.push((first, last));
            match stmt {
                Stmt::FunctionDef(f) => {
                    let symbol = format!("{prefix}{}", ident(f.name.as_str()));
                    let mut calls = Calls { lines: &self.at, names: vec![], at: vec![] };
                    calls.body(&f.body);
                    let (names, at) = (calls.names, calls.at);
                    if last + 1 - first > MAX_FUNCTION_LINES {
                        let header = self.lines.get(def_line - 1).map(|l| py_rstrip(l)).unwrap_or("");
                        for mut part in windows(&self.lines, first, last, &symbol, "function", Some(header), def_line) {
                            part.calls = names.clone();
                            part.call_lines = at.clone();
                            self.out.push(part);
                        }
                    } else {
                        let text = join(&self.lines, first, last);
                        self.out.push(Chunk { start: first, end: last, symbol, kind: "function", text, def_line, calls: names, call_lines: at });
                    }
                }
                Stmt::ClassDef(c) => {
                    let symbol = format!("{prefix}{}", ident(c.name.as_str()));
                    let members: Vec<&Stmt> = c.body.iter().filter(|s| matches!(s, Stmt::FunctionDef(_) | Stmt::ClassDef(_))).collect();
                    let head = match members.first() {
                        Some(m) => self.start_of(m).map(|(f, _)| f).unwrap_or(first) as i64 - 1,
                        None => last as i64,
                    };
                    let head_end = head.min((first + MAX_FUNCTION_LINES - 1) as i64).max(0) as usize;
                    let mut text = py_rstrip(&join(&self.lines, first, head_end)).to_string();
                    if !members.is_empty() {
                        let names: Vec<String> = members
                            .iter()
                            .map(|m| match m {
                                Stmt::FunctionDef(f) => ident(f.name.as_str()),
                                Stmt::ClassDef(c) => ident(c.name.as_str()),
                                _ => unreachable!(),
                            })
                            .collect();
                        text += &format!("\n    # members: {}", names.join(", "));
                    }
                    self.out.push(Chunk { start: first, end: head_end, symbol: symbol.clone(), kind: "class", text, def_line, calls: vec![], call_lines: vec![] });
                    self.visit(&c.body, &format!("{symbol}."));
                }
                _ => {}
            }
        }
    }
}

const FUTURE_FEATURES: &[&str] = &[
    "nested_scopes", "generators", "division", "absolute_import", "with_statement", "print_function", "unicode_literals", "barry_as_FLUFL",
    "generator_stop", "annotations",
];

/// Python's parser refuses an unknown feature in the leading __future__ imports (after an optional docstring):
/// 'from __future__ import braces' is a SyntaxError there, which ruff's parser leaves to later checks.
fn bad_future(body: &[Stmt]) -> bool {
    let docstring = matches!(body.first(), Some(Stmt::Expr(e)) if matches!(e.value.as_ref(), Expr::StringLiteral(_)));
    for stmt in body.iter().skip(usize::from(docstring)) {
        match stmt {
            Stmt::ImportFrom(i) if i.level == 0 && i.module.as_ref().is_some_and(|m| m.as_str() == "__future__") => {
                if i.names.iter().any(|a| !FUTURE_FEATURES.contains(&a.name.as_str())) {
                    return true;
                }
            }
            _ => return false,
        }
    }
    false
}

pub fn python_chunks(source: &str) -> Vec<Chunk> {
    if source.contains('\0') {
        return window_chunks(source); // Python's parser refuses null bytes
    }
    let Ok(parsed) = ruff_python_parser::parse_module(source) else { return window_chunks(source) };
    let module = parsed.into_syntax();
    if bad_future(&module.body) {
        return window_chunks(source);
    }
    let mut chunker = PythonChunker { lines: split_lines(source), at: Lines::new(source), out: vec![], covered: vec![] };
    chunker.visit(&module.body, "");
    let PythonChunker { lines, mut out, covered, .. } = chunker;
    // Top-level code outside every def and class (docstring, imports, constants, script code): windows.
    let n = lines.len();
    let mut taken = vec![false; n + 2];
    for (first, last) in covered {
        for slot in taken.iter_mut().take(last.min(n) + 1).skip(first) {
            *slot = true;
        }
    }
    let first_text = (1..=n).find(|&k| !py_strip(lines[k - 1]).is_empty()).unwrap_or(1);
    let mut i = 1;
    while i <= n {
        if taken[i] || py_strip(lines[i - 1]).is_empty() {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !taken[j + 1] {
            j += 1;
        }
        for mut chunk in windows(&lines, i, j, "", "block", None, 0) {
            if chunk.start == first_text {
                chunk.kind = "module";
            }
            out.push(chunk);
        }
        i = j + 1;
    }
    out.sort_by_key(|c| (c.start, c.end));
    out
}

// ------------------------------------------------------------------ the index file

fn names_column(path: &str, symbol: &str) -> String {
    let name = Path::new(path).file_name().map(|n| n.to_string_lossy().replace('_', " ")).unwrap_or_default();
    let path_words: Vec<&str> = WORD.find_iter(&name).map(|m| m.as_str()).collect();
    let symbol_words: Vec<String> = symbol.split('.').flat_map(split_identifier).collect();
    format!("{symbol} {} {}", symbol_words.join(" "), path_words.join(" "))
}

fn calls_json(chunk: &Chunk) -> String {
    let value = if chunk.call_lines.is_empty() {
        json!(chunk.calls)
    } else {
        Value::Array(chunk.calls.iter().zip(&chunk.call_lines).map(|(n, at)| json!([n, at])).collect())
    };
    python_json(&value)
}

/// A code file as discovery found it: path, size, modification time in nanoseconds.
pub struct CodeFile {
    pub path: String,
    pub size: u64,
    pub mtime_ns: i64,
}

impl CodeFile {
    fn sig(&self) -> String {
        format!("{}:{}", self.size, self.mtime_ns)
    }
}

/// code.sqlite opened for writing (the indexer only; search opens it with crate::code_search::CodeIndex).
pub struct CodeIndexWriter {
    con: Connection,
}

fn err(e: rusqlite::Error) -> String {
    e.to_string()
}

fn damaged(e: &rusqlite::Error) -> bool {
    matches!(e.sqlite_error_code(), Some(ErrorCode::NotADatabase | ErrorCode::DatabaseCorrupt))
}

impl CodeIndexWriter {
    pub fn open(db: &Path) -> Result<CodeIndexWriter, String> {
        if let Some(parent) = db.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        match Self::prepare(db) {
            Ok(con) => Ok(CodeIndexWriter { con }),
            // Not a database (or damaged): it holds nothing that cannot be rebuilt, so start a new one.
            Err(e) if damaged(&e) => {
                remove(db);
                Self::prepare(db).map(|con| CodeIndexWriter { con }).map_err(err)
            }
            Err(e) => Err(err(e)),
        }
    }

    fn prepare(db: &Path) -> rusqlite::Result<Connection> {
        let con = Connection::open(db)?;
        con.busy_timeout(Duration::from_secs(10))?;
        con.pragma_update(None, "journal_mode", "WAL")?; // the MCP server can read while the indexer writes
        con.execute_batch(DDL)?;
        let schema: Option<String> = con.query_row("SELECT value FROM meta WHERE key='schema'", [], |r| r.get(0)).optional()?;
        if schema.as_deref().is_some_and(|s| s != SCHEMA) {
            // an older layout: start over
            con.execute_batch("DELETE FROM files; DELETE FROM chunks; DELETE FROM fts; DELETE FROM vectors; DELETE FROM meta;")?;
        }
        con.execute("INSERT OR REPLACE INTO meta VALUES(?1,?2)", params!["schema", SCHEMA])?;
        Ok(con)
    }

    fn drop_file(&self, path: &str) -> rusqlite::Result<()> {
        let ids: Vec<i64> = self.con.prepare_cached("SELECT id FROM chunks WHERE path=?1")?.query_map([path], |r| r.get(0))?.collect::<Result<_, _>>()?;
        for batch in ids.chunks(500) {
            let list = serde_json::to_string(batch).unwrap_or_default();
            self.con.execute("DELETE FROM fts WHERE rowid IN (SELECT value FROM json_each(?1))", [&list])?;
            self.con.execute("DELETE FROM vectors WHERE id IN (SELECT value FROM json_each(?1))", [&list])?;
        }
        self.con.execute("DELETE FROM chunks WHERE path=?1", [path])?;
        self.con.execute("DELETE FROM files WHERE path=?1", [path])?;
        Ok(())
    }

    /// Brings one tracked folder up to date. ``files``: its files as discovery found them (code files are picked
    /// here). Re-reads only files whose size or modification time changed; drops files of this root that are gone.
    /// Returns (files read, files removed).
    pub fn update_root(&mut self, root: &str, files: &[CodeFile], stopping: &dyn Fn() -> bool) -> Result<(usize, usize), String> {
        let known: HashMap<String, String> = self
            .con
            .prepare("SELECT path, sig FROM files WHERE root=?1")
            .and_then(|mut s| s.query_map([root], |r| Ok((r.get(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?.collect())
            .map_err(err)?;
        let mut present: Vec<&CodeFile> = vec![];
        let mut names = HashSet::new();
        for file in files {
            if file.size <= MAX_FILE_BYTES && is_code(&file.path) && names.insert(file.path.as_str()) {
                present.push(file);
            }
        }
        let removed: Vec<&String> = known.keys().filter(|p| !names.contains(p.as_str())).collect();
        let changed: Vec<&CodeFile> = present.into_iter().filter(|f| known.get(&f.path) != Some(&f.sig())).collect();
        self.con.execute_batch("BEGIN").map_err(err)?;
        let result = (|| -> rusqlite::Result<usize> {
            for path in &removed {
                self.drop_file(path)?;
            }
            let mut done = 0;
            for file in changed {
                if stopping() {
                    break;
                }
                self.drop_file(&file.path)?;
                let Ok(source) = read_source(&file.path) else { continue };
                for chunk in source.as_deref().map(|s| chunks_of(&file.path, s)).unwrap_or_default() {
                    self.con
                        .prepare_cached("INSERT INTO chunks(path, start, end, symbol, kind, text, def_line, calls) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)")?
                        .execute(params![
                            file.path,
                            chunk.start as i64,
                            chunk.end as i64,
                            chunk.symbol,
                            chunk.kind,
                            chunk.text,
                            chunk.def_line as i64,
                            calls_json(&chunk)
                        ])?;
                    let id = self.con.last_insert_rowid();
                    self.con.prepare_cached("INSERT INTO fts(rowid, text, names) VALUES(?1,?2,?3)")?.execute(params![
                        id,
                        format!("{}\n{}", chunk.text, code_words(&chunk.text)),
                        names_column(&file.path, &chunk.symbol)
                    ])?;
                }
                self.con.prepare_cached("INSERT OR REPLACE INTO files VALUES(?1,?2,?3)")?.execute(params![file.path, root, file.sig()])?;
                done += 1;
                if done % COMMIT_EVERY == 0 {
                    self.con.execute_batch("COMMIT; BEGIN")?;
                }
            }
            Ok(done)
        })();
        match result {
            Ok(done) => {
                self.con.execute_batch("COMMIT").map_err(err)?;
                Ok((done, removed.len()))
            }
            Err(e) => {
                let _ = self.con.execute_batch("ROLLBACK");
                Err(err(e))
            }
        }
    }

    /// Drops every file whose root is not in ``roots`` (a folder was untracked). Returns how many.
    pub fn keep_roots(&mut self, roots: &[String]) -> Result<usize, String> {
        let rows: Vec<(String, String)> = self
            .con
            .prepare("SELECT path, root FROM files")
            .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?.collect())
            .map_err(err)?;
        let gone: Vec<String> = rows.into_iter().filter(|(_, root)| !roots.contains(root)).map(|(p, _)| p).collect();
        let tx = self.con.unchecked_transaction().map_err(err)?;
        for path in &gone {
            self.drop_file(path).map_err(err)?;
        }
        tx.commit().map_err(err)?;
        Ok(gone.len())
    }

    pub fn files(&self) -> usize {
        self.con.query_row("SELECT COUNT(*) FROM files", [], |r| r.get::<_, i64>(0)).unwrap_or(0) as usize
    }

    /// Vectors for chunks that have none (all of them again after a model change). Returns how many were embedded.
    pub fn embed_missing(&mut self, embedder: &Embedder, cancel: &AtomicBool, progress: &mut dyn FnMut(usize, usize)) -> Result<usize, String> {
        let stored: Option<String> =
            self.con.query_row("SELECT value FROM meta WHERE key='vector_signature'", [], |r| r.get(0)).optional().map_err(err)?;
        let tx = self.con.unchecked_transaction().map_err(err)?;
        if stored.as_deref().is_some_and(|s| s != SIGNATURE) {
            tx.execute("DELETE FROM vectors", []).map_err(err)?;
        }
        tx.execute("INSERT OR REPLACE INTO meta VALUES(?1,?2)", params!["vector_signature", SIGNATURE]).map_err(err)?;
        tx.commit().map_err(err)?;
        let todo: Vec<(i64, String, String, String)> = self
            .con
            .prepare("SELECT id, path, symbol, text FROM chunks WHERE id NOT IN (SELECT id FROM vectors) ORDER BY id")
            .and_then(|mut s| {
                s.query_map([], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                        r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                    ))
                })?
                .collect()
            })
            .map_err(err)?;
        if todo.is_empty() {
            return Ok(0);
        }
        let role = embedder.runtime.role_for_job(todo.len());
        let planned = if role == "search" { embedder.runtime.small_job().1 } else { embedder.batch };
        let batch = EMBED_BATCH.min(if planned == 0 { EMBED_BATCH } else { planned }).max(1);
        let mut done = 0;
        for part in todo.chunks(batch) {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let texts: Vec<String> = part.iter().map(|(_, _, _, t)| t.clone()).collect();
            let titles: Vec<String> = part
                .iter()
                .map(|(_, p, s, _)| {
                    let name = Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    py_strip(&format!("{name} {s}")).to_string()
                })
                .collect();
            let vectors = embedder.embed_documents(role, &texts, &titles)?;
            let tx = self.con.unchecked_transaction().map_err(err)?;
            for ((id, _, _, _), vector) in part.iter().zip(&vectors) {
                // as Python stores it: the unit vector cast to float32
                let blob: Vec<u8> = vector.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect();
                tx.prepare_cached("INSERT OR REPLACE INTO vectors VALUES(?1,?2)").and_then(|mut s| s.execute(params![id, blob])).map_err(err)?;
            }
            tx.commit().map_err(err)?;
            done += part.len();
            progress(done, todo.len());
        }
        Ok(done)
    }
}

/// Deletes the code index (search_code turned off). True when there was one.
pub fn remove(db: &Path) -> bool {
    let mut found = false;
    for end in ["", "-wal", "-shm"] {
        let mut name = db.as_os_str().to_owned();
        name.push(end);
        found |= std::fs::remove_file(&name).is_ok();
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = r#""""A module."""
import os


@decorated(
    x=1)
def outer(a, b=make()):
    value = {key(): val() for key in keys()}
    helper.run(a)
    self.index.search(b)
    f().g()
    def inner(c=default()):
        return deep()
    return value


class Thing(Base):
    """A thing."""
    size = compute()

    def method(self):
        return self.other()

    class Nested:
        pass
"#;

    #[test]
    fn python_chunks_and_calls() {
        let chunks = python_chunks(SOURCE);
        let summary: Vec<(usize, usize, &str, &str, usize)> =
            chunks.iter().map(|c| (c.start, c.end, c.symbol.as_str(), c.kind, c.def_line)).collect();
        assert_eq!(
            summary,
            [
                (1, 4, "", "module", 0),
                (5, 14, "outer", "function", 7),
                (17, 20, "Thing", "class", 17),
                (21, 22, "Thing.method", "function", 21),
                (24, 25, "Thing.Nested", "class", 24),
            ]
        );
        let outer = &chunks[1];
        // the dict comprehension: key() before val() before keys() (Python's field order: key, value, generators);
        // the nested def: its defaults' calls before its body; 'f().g()' has '?' as its receiver
        assert_eq!(outer.calls, ["key", "val", "keys", "helper.run", "index.search", "?.g", "f", "default", "deep"]);
        assert_eq!(outer.call_lines, [8, 8, 8, 9, 10, 11, 11, 12, 13]);
        assert_eq!(chunks[2].text, "class Thing(Base):\n    \"\"\"A thing.\"\"\"\n    size = compute()\n    # members: method, Nested");
        assert_eq!(calls_json(outer).chars().take(28).collect::<String>(), r#"[["key", 8], ["val", 8], ["k"#);
        assert_eq!(calls_json(&chunks[2]), "[]");
    }

    #[test]
    fn fallbacks_and_words() {
        assert_eq!(python_chunks("def broken(:\n    pass\n")[0].kind, "block");
        assert_eq!(python_chunks("\"doc\"\nfrom __future__ import annotations, braces\n")[0].kind, "block");
        assert_eq!(python_chunks("x = 1\nfrom __future__ import braces\n")[0].kind, "module");
        let long: String = (1..=130).map(|i| format!("line {i}\n")).collect();
        let parts = window_chunks(&long);
        assert_eq!(parts.iter().map(|c| (c.start, c.end)).collect::<Vec<_>>(), [(1, 60), (51, 110), (101, 130)]);
        assert!(is_code(r"C:\code\juno\index.py") && !is_code(r"C:\code\node_modules\x.js") && !is_code(r"C:\code\a.txt"));
        assert_eq!(code_words("IndexBusy x_y HTTPServer IndexBusy"), "index busy http server");
        assert_eq!(names_column(r"C:\code\code_search.py", "CodeIndex.update_root"), "CodeIndex.update_root code index update root code search py");
        assert_eq!(Lines::new("a\r\nb\rc\nd").line(TextSize::from(7)), 4);
    }
}
