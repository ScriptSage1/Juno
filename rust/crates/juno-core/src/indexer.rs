//! Brings the index up to date with the tracked folders: a port of Index.update in juno/index.py, layers 1 and 2.
//!
//! * Layer 1, names: every new file gets a files row and a name-only passage, so it is findable by name at once.
//! * Layer 2, text: new and changed documents are read (several at a time, on worker threads) and their passages
//!   written as Python writes them: the same rows, location JSON, search text (with its header line) and
//!   "pending" layer rows for scanned PDF pages.
//!
//! * Layer 3, meaning: passages without a vector are embedded (with an embedder), as Python's _embed_missing does.
//!
//! * The code layer, for AI tools (search_code): code files of the scanned folders are chunked into code.sqlite and
//!   embedded (crate::code_index); with code search off, code.sqlite is deleted.
//!
//! OCR, picture vectors and PDF tables are still the Python app's (milestone 6): an index written here is one the
//! Python app carries on from, and Python's next update finds nothing to re-read or re-embed.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, LazyLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use regex::Regex;
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use serde_json::{json, Value};

use crate::extract::{self, chunk_header, name_only, python_float, python_json, suffix, ExtractError, Passage};
use crate::code_index::{self, CodeFile, CodeIndexWriter};
use crate::embed::{Embedder, SIGNATURE};
use crate::settings::Settings;

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, root TEXT, mtime_ns INTEGER, size INTEGER, status TEXT, error TEXT,
                                 passages INTEGER, indexed_at REAL);
CREATE INDEX IF NOT EXISTS files_root ON files(root);
CREATE TABLE IF NOT EXISTS segments(id INTEGER PRIMARY KEY, path TEXT, ord INTEGER, kind TEXT, text TEXT, location TEXT);
CREATE INDEX IF NOT EXISTS segments_path ON segments(path);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(text, name, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS vectors(segment_id INTEGER PRIMARY KEY, dim INTEGER, vector BLOB);
CREATE INDEX IF NOT EXISTS vectors_dim ON vectors(dim);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS contexts(key TEXT PRIMARY KEY, signature TEXT, context TEXT);
CREATE TABLE IF NOT EXISTS pdf_tables(path TEXT PRIMARY KEY, reader TEXT);
CREATE TABLE IF NOT EXISTS layers(path TEXT, layer TEXT, signature TEXT, status TEXT, error TEXT, detail TEXT,
                                  seconds REAL, done_at REAL, PRIMARY KEY(path, layer));
CREATE TABLE IF NOT EXISTS media_cache(hash TEXT, layer TEXT, signature TEXT, payload BLOB, used_at REAL,
                                       PRIMARY KEY(hash, layer, signature));
";
pub const SCHEMA_VERSION: &str = "3";
pub const ENRICH_VERSION: &str = "header-v1";
const EMBED_PAGE: usize = 2000; // passages read from the database at a time while embedding
/// Name passages of "only new files" folders' old files get no vector.
const NOT_SKIPPED: &str = "s.path NOT IN (SELECT path FROM files WHERE status='skipped')";
const OCR_VERSION: &str = "rapidocr-v1";
const CACHE_DAYS: f64 = 180.0;
const REREAD_FOR_ENRICH: &[&str] = &[".docx", ".pptx", ".xlsx", ".md", ".markdown", ".txt"];
const SKIPPED_NOTE: &str = "Already in the folder when it was tracked with only new files: found by its name only";

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub phase: &'static str,
    pub done: usize,
    pub total: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Summary {
    pub found: usize,
    pub changed: usize,
    pub unchanged: usize,
    pub skipped: usize,
    pub removed: usize,
    pub indexed: usize,
    pub errors: usize,
    pub embedded: usize,
    pub unsupported: usize,
    pub warnings: Vec<String>,
    pub seconds_to_names: Option<f64>,
    pub seconds_to_text: Option<f64>,
    pub seconds_to_core: Option<f64>,
    pub seconds: f64,
    pub threads: usize,
    pub code_files: usize,
    pub code_embedded: usize,
    /// 'battery' when an automatic run stopped after the text layer to wait for mains power.
    pub paused: Option<String>,
}

#[derive(Debug, Clone, Copy)]
struct Stat {
    mtime_ns: i64,
    size: i64,
    /// The later of modified and created, in epoch seconds (_file_time in Python).
    file_time: f64,
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

// ------------------------------------------------------------------ files on disk

const SKIP_DIRS: &[&str] = &["node_modules", "__pycache__", "$recycle.bin", "system volume information", "appdata"];
const SECRET_SUFFIXES: &[&str] =
    &[".pem", ".key", ".pfx", ".p12", ".kdbx", ".keychain", ".ovpn", ".gpg", ".asc", ".jks", ".keystore", ".ppk"];
static SECRET_NAMES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(^id_(rsa|dsa|ecdsa|ed25519)\b)|(^\.?env(\..*)?$)|(^\.(netrc|npmrc|pypirc|git-credentials)$)|password|passwd|secret|credential|private[_-]?key|api[_-]?key|token",
    )
    .unwrap()
});

/// File names that typically hold keys, passwords or tokens (paths.looks_secret).
pub fn looks_secret(name: &str) -> bool {
    let lowered = name.to_lowercase();
    SECRET_SUFFIXES.contains(&suffix(&lowered).as_str()) || SECRET_NAMES.is_match(&lowered)
}

pub(crate) fn skip_dir(name: &str) -> bool {
    name.starts_with('.') || SKIP_DIRS.contains(&name.to_lowercase().as_str())
}

#[cfg(windows)]
fn stat_of(meta: &std::fs::Metadata) -> Stat {
    use std::os::windows::fs::MetadataExt;
    const EPOCH: i64 = 116_444_736_000_000_000; // 1601 → 1970 in 100 ns ticks
    let mtime_ns = (meta.last_write_time() as i64 - EPOCH) * 100;
    let created = (meta.creation_time() as i64 - EPOCH) as f64 / 1e7;
    Stat { mtime_ns, size: meta.len() as i64, file_time: (mtime_ns as f64 / 1e9).max(created) }
}

#[cfg(not(windows))]
fn stat_of(meta: &std::fs::Metadata) -> Stat {
    let seconds = |t: std::io::Result<SystemTime>| t.ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    let mtime = seconds(meta.modified()).unwrap_or_default();
    let created = seconds(meta.created()).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    Stat { mtime_ns: mtime.as_nanos() as i64, size: meta.len() as i64, file_time: mtime.as_secs_f64().max(created) }
}

/// Every regular file under ``root`` Juno may read (discover in Python): links, junctions, hidden and system
/// entries, dot-folders and credential-looking files are skipped, and nothing outside ``root`` is returned.
fn discover(root: &Path) -> Vec<(String, Stat)> {
    let mut found = vec![];
    let mut pending = vec![root.to_path_buf()];
    while let Some(base) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&base) else { continue };
        for entry in entries.flatten() {
            let Ok(meta) = std::fs::symlink_metadata(entry.path()) else { continue };
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                if meta.file_attributes() & (0x400 | 0x2 | 0x4) != 0 {
                    continue; // reparse points (links, junctions), hidden and system entries
                }
            }
            if meta.file_type().is_symlink() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if meta.is_dir() {
                if !skip_dir(&name) {
                    pending.push(entry.path());
                }
            } else if meta.is_file() && !name.starts_with('.') && !name.starts_with("~$") && !looks_secret(&name) {
                found.push((entry.path().to_string_lossy().into_owned(), stat_of(&meta)));
            }
        }
    }
    found
}

/// The code files under ``root`` as discovery finds them (the code layer's input; the CLI's code-index command).
pub fn code_files(root: &Path) -> Vec<CodeFile> {
    discover(root)
        .into_iter()
        .filter(|(p, _)| code_index::is_code(p))
        .map(|(path, st)| CodeFile { path, size: st.size as u64, mtime_ns: st.mtime_ns })
        .collect()
}

/// File-name words for the FTS name column: 'Q3_budget-final.xlsx' → 'Q3 budget final xlsx'.
pub fn name_terms(path: &str) -> String {
    static SPLIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\W_]+").unwrap());
    let name = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    SPLIT.split(&name).collect::<Vec<_>>().join(" ")
}

/// os.path.normcase(os.path.realpath(path)): how folders are compared.
fn canonical(path: &Path) -> String {
    let real = dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let text = real.to_string_lossy().into_owned();
    if cfg!(windows) { text.replace('/', "\\").to_lowercase() } else { text }
}

// ------------------------------------------------------------------ the database

fn open(db: &Path) -> Result<Connection, String> {
    let con = Connection::open(db).map_err(|e| e.to_string())?;
    con.busy_timeout(Duration::from_secs(30)).map_err(|e| e.to_string())?;
    con.pragma_update(None, "journal_mode", "WAL").map_err(|e| e.to_string())?;
    con.pragma_update(None, "synchronous", "NORMAL").map_err(|e| e.to_string())?;
    con.execute_batch(SCHEMA).map_err(|e| e.to_string())?;
    let version: Option<String> =
        con.query_row("SELECT value FROM meta WHERE key='schema_version'", [], |r| r.get(0)).optional().map_err(|e| e.to_string())?;
    match version.as_deref() {
        Some(SCHEMA_VERSION) => {}
        None if con.query_row("SELECT count(*) FROM files", [], |r| r.get::<_, i64>(0)).unwrap_or(0) == 0 => {
            set_meta(&con, "schema_version", SCHEMA_VERSION)?; // a new index
        }
        _ => return Err("This index was made by an older Juno: open it in the Juno app once to bring it up to date".into()),
    }
    Ok(con)
}

fn set_meta(con: &Connection, key: &str, value: &str) -> Result<(), String> {
    con.execute("INSERT OR REPLACE INTO meta VALUES(?1,?2)", params![key, value]).map(|_| ()).map_err(|e| e.to_string())
}

fn touch_vectors(con: &Connection) -> Result<(), String> {
    set_meta(con, "vectors_version", &python_float(now()))
}

fn delete_segments(con: &Connection, ids: &[i64]) -> Result<(), String> {
    for batch in ids.chunks(500) {
        let marks = vec!["?"; batch.len()].join(",");
        for sql in [
            format!("DELETE FROM fts WHERE rowid IN ({marks})"),
            format!("DELETE FROM vectors WHERE segment_id IN ({marks})"),
            format!("DELETE FROM segments WHERE id IN ({marks})"),
        ] {
            con.execute(&sql, rusqlite::params_from_iter(batch)).map_err(|e| e.to_string())?;
        }
    }
    if !ids.is_empty() {
        touch_vectors(con)?;
    }
    Ok(())
}

fn ids_of(con: &Connection, sql: &str, path: &str) -> Result<Vec<i64>, String> {
    let mut statement = con.prepare_cached(sql).map_err(|e| e.to_string())?;
    let ids = statement.query_map([path], |r| r.get(0)).map_err(|e| e.to_string())?.collect::<Result<Vec<i64>, _>>();
    ids.map_err(|e| e.to_string())
}

/// Everything about these files but their files rows: passages, full-text rows, vectors, PDF tables, layers.
fn delete_passages(con: &Connection, files: &[String]) -> Result<(), String> {
    for path in files {
        let ids = ids_of(con, "SELECT id FROM segments WHERE path=?1", path)?;
        for batch in ids.chunks(500) {
            let marks = vec!["?"; batch.len()].join(",");
            con.execute(&format!("DELETE FROM fts WHERE rowid IN ({marks})"), rusqlite::params_from_iter(batch)).map_err(|e| e.to_string())?;
            con.execute(&format!("DELETE FROM vectors WHERE segment_id IN ({marks})"), rusqlite::params_from_iter(batch))
                .map_err(|e| e.to_string())?;
        }
        for sql in ["DELETE FROM segments WHERE path=?1", "DELETE FROM pdf_tables WHERE path=?1", "DELETE FROM layers WHERE path=?1"] {
            con.execute(sql, [path]).map_err(|e| e.to_string())?;
        }
    }
    touch_vectors(con)
}

fn delete_files(con: &mut Connection, files: &[String]) -> Result<(), String> {
    if files.is_empty() {
        return Ok(());
    }
    let tx = con.transaction().map_err(|e| e.to_string())?;
    delete_passages(&tx, files)?;
    for batch in files.chunks(500) {
        let marks = vec!["?"; batch.len()].join(",");
        tx.execute(&format!("DELETE FROM files WHERE path IN ({marks})"), rusqlite::params_from_iter(batch)).map_err(|e| e.to_string())?;
    }
    tx.commit().map_err(|e| e.to_string())
}

fn insert_passage(con: &Connection, path: &str, order: i64, passage: &Passage, search_text: &str, name: &str) -> Result<i64, String> {
    con.prepare_cached("INSERT INTO segments(path,ord,kind,text,location) VALUES(?1,?2,?3,?4,?5)")
        .and_then(|mut s| s.execute(params![path, order, passage.kind, passage.text, python_json(&Value::Object(passage.loc.clone()))]))
        .map_err(|e| e.to_string())?;
    let id = con.last_insert_rowid();
    con.prepare_cached("INSERT INTO fts(rowid,text,name) VALUES(?1,?2,?3)")
        .and_then(|mut s| s.execute(params![id, search_text, name]))
        .map_err(|e| e.to_string())?;
    Ok(id)
}

fn files_row(con: &Connection, path: &str, root: &str, st: &Stat, status: &str, error: &str, passages: usize) -> Result<(), String> {
    con.prepare_cached("INSERT OR REPLACE INTO files VALUES(?1,?2,?3,?4,?5,?6,?7,?8)")
        .and_then(|mut s| s.execute(params![path, root, st.mtime_ns, st.size, status, error, passages as i64, now()]))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

// ------------------------------------------------------------------ the run

struct Roots {
    /// (canonical root, its key as files.root stores it)
    roots: Vec<(PathBuf, String)>,
}

impl Roots {
    /// 'Downloads › Reports' for a file in Downloads\Reports (display_folder in Python).
    fn folder(&self, path: &str) -> String {
        let lowered = if cfg!(windows) { path.to_lowercase() } else { path.to_string() };
        let sep = std::path::MAIN_SEPARATOR;
        let parent = Path::new(path).parent().unwrap_or(Path::new(""));
        for (root, key) in &self.roots {
            let r = if cfg!(windows) { key.to_lowercase() } else { key.clone() };
            if lowered == r || lowered.starts_with(&format!("{}{sep}", r.trim_end_matches(sep))) {
                let skip = root.components().count();
                let mut parts = vec![root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()];
                parts.extend(parent.components().skip(skip).map(|c| c.as_os_str().to_string_lossy().into_owned()));
                return parts.join(" › ");
            }
        }
        parent.to_string_lossy().into_owned()
    }
}

/// What layer 2 made of one file.
struct Read {
    status: &'static str,
    error: String,
    passages: Vec<Passage>,
    deferred: Vec<i64>,
}

fn read_file(path: &str) -> Read {
    if extract::is_media(&suffix(path)) {
        // a picture or video: its name until OCR and picture vectors (the Python app's layers) read it
        return Read { status: "ok", error: String::new(), passages: vec![name_only(path)], deferred: vec![] };
    }
    let mut deferred = vec![];
    match extract::extract(path, &mut deferred) {
        Ok(passages) if passages.is_empty() && !deferred.is_empty() => {
            Read { status: "ok", error: String::new(), passages: vec![name_only(path)], deferred } // a scan: its name until OCR
        }
        Ok(passages) if passages.is_empty() => Read { status: "error", error: "No readable text".into(), passages, deferred },
        Ok(passages) => Read { status: "ok", error: String::new(), passages, deferred },
        Err(ExtractError::Unsupported(reason)) => Read { status: "unsupported", error: reason, passages: vec![], deferred: vec![] },
        Err(ExtractError::Failed(error)) => {
            Read { status: "error", error: error.chars().take(300).collect(), passages: vec![], deferred: vec![] }
        }
    }
}

fn search_text(roots: &Roots, path: &str, passage: &Passage) -> String {
    if passage.kind == "file" {
        return passage.text.clone();
    }
    let header = chunk_header(path, &roots.folder(path), &passage.kind, &passage.loc);
    [header.as_str(), passage.text.as_str()].iter().filter(|p| !p.is_empty()).copied().collect::<Vec<_>>().join("\n")
}

/// Stores one file's layer-2 result (_write in Python, clear=True): everything about the file goes first; passages
/// that read the same as before keep their vectors, so an edited file only re-embeds what changed.
fn write(con: &Connection, roots: &Roots, root: &str, path: &str, st: &Stat, read: &Read, ocr_on: bool) -> Result<(), String> {
    let mut kept: HashMap<String, (i64, Vec<u8>)> = HashMap::new();
    {
        let mut statement = con
            .prepare_cached(
                "SELECT f.text, v.dim, v.vector FROM segments s JOIN fts f ON f.rowid = s.id \
                 JOIN vectors v ON v.segment_id = s.id WHERE s.path=?1 AND s.kind != 'picture'",
            )
            .map_err(|e| e.to_string())?;
        let rows = statement.query_map([path], |r| Ok((r.get::<_, String>(0)?, (r.get(1)?, r.get(2)?)))).map_err(|e| e.to_string())?;
        for row in rows.flatten() {
            kept.insert(row.0, row.1);
        }
    }
    delete_passages(con, &[path.to_string()])?;
    let name = name_terms(path);
    for (order, passage) in read.passages.iter().enumerate() {
        let text = search_text(roots, path, passage);
        let id = insert_passage(con, path, order as i64, passage, &text, &name)?;
        if let Some((dim, vector)) = kept.get(&text) {
            con.execute("INSERT OR REPLACE INTO vectors VALUES(?1,?2,?3)", params![id, dim, vector]).map_err(|e| e.to_string())?;
        }
    }
    files_row(con, path, root, st, read.status, &read.error, read.passages.len())?;
    if suffix(path) == ".pdf" {
        con.execute("DELETE FROM pdf_tables WHERE path=?1", [path]).map_err(|e| e.to_string())?; // tables are read later
    }
    if read.status == "ok" && !read.deferred.is_empty() {
        let detail = python_json(&json!({"pages": read.deferred}));
        let mut layers = vec![("picture", "")];
        if ocr_on {
            layers.push(("ocr", OCR_VERSION));
        }
        for (layer, signature) in layers {
            con.execute("INSERT OR REPLACE INTO layers VALUES(?1,?2,?3,?4,?5,?6,?7,?8)", params![path, layer, signature, "pending", "", detail, 0.0, now()])
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Whether layer 2 must (re)read a file (_needs_text in Python).
fn needs_text(path: &str, st: &Stat, known: Option<&(i64, i64, String)>, reread_documents: bool) -> bool {
    let suffix = suffix(path);
    let media = extract::is_media(&suffix);
    let Some((mtime, size, status)) = known else {
        return extract::unsupported_reason(path).is_none() && !media;
    };
    let changed = (*mtime, *size) != (st.mtime_ns, st.size);
    if status == "skipped" {
        return changed;
    }
    if changed || status == "pending" {
        return true;
    }
    if reread_documents && REREAD_FOR_ENRICH.contains(&suffix.as_str()) {
        return true;
    }
    media && status != "ok"
}

/// OCR switched off: passages read by OCR leave the index. Switched back on: scanned PDF pages are queued again.
fn ocr_switch(con: &mut Connection, ocr_on: bool, meta: &HashMap<String, String>) -> Result<(), String> {
    let now_value = if ocr_on { "1" } else { "0" };
    let previous = meta.get("ocr_enabled").map(String::as_str);
    if previous == Some(now_value) {
        return Ok(());
    }
    let tx = con.transaction().map_err(|e| e.to_string())?;
    if !ocr_on && previous == Some("1") {
        let rows: Vec<(i64, String)> = tx
            .prepare("SELECT id, path FROM segments WHERE json_extract(location, '$.ocr')")
            .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect())
            .map_err(|e: rusqlite::Error| e.to_string())?;
        delete_segments(&tx, &rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
        tx.execute("DELETE FROM layers WHERE layer='ocr'", []).map_err(|e| e.to_string())?;
        let paths: HashSet<&String> = rows.iter().map(|r| &r.1).collect();
        for path in paths {
            let left: i64 = tx
                .query_row("SELECT count(*) FROM segments WHERE path=?1 AND kind != 'picture'", [path], |r| r.get(0))
                .map_err(|e| e.to_string())?;
            if left == 0 {
                let passage = name_only(path);
                insert_passage(&tx, path, 0, &passage, &passage.text, &name_terms(path))?;
            }
            tx.execute("UPDATE files SET passages=(SELECT count(*) FROM segments WHERE path=?1 AND ord >= 0) WHERE path=?1", [path])
                .map_err(|e| e.to_string())?;
        }
    } else if ocr_on && previous == Some("0") {
        tx.execute(
            "INSERT OR IGNORE INTO layers SELECT path, 'ocr', ?1, 'pending', '', detail, 0, ?2 FROM layers \
             WHERE layer='picture' AND detail IS NOT NULL",
            params![OCR_VERSION, now()],
        )
        .map_err(|e| e.to_string())?;
    }
    set_meta(&tx, "ocr_enabled", now_value)?;
    tx.commit().map_err(|e| e.to_string())
}

/// Rewrites what search sees for every passage after the header format changed; changed passages lose their vector.
fn refresh_search_text(con: &mut Connection, roots: &Roots) -> Result<(), String> {
    let rows: Vec<(i64, String, String, String, String, String)> = con
        .prepare("SELECT s.id, s.path, s.kind, s.text, s.location, f.text FROM segments s JOIN fts f ON f.rowid = s.id")
        .and_then(|mut s| {
            s.query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, Option<String>>(3)?.unwrap_or_default(), r.get::<_, Option<String>>(4)?.unwrap_or_default(), r.get::<_, Option<String>>(5)?.unwrap_or_default()))
            })?
            .collect()
        })
        .map_err(|e: rusqlite::Error| e.to_string())?;
    let tx = con.transaction().map_err(|e| e.to_string())?;
    let mut changed = 0;
    for (id, path, kind, text, location, old) in rows {
        let loc = serde_json::from_str::<Value>(if location.is_empty() { "{}" } else { &location })
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        let new = search_text(roots, &path, &Passage { kind, text, loc });
        if new != old {
            tx.execute("UPDATE fts SET text=?1 WHERE rowid=?2", params![new, id]).map_err(|e| e.to_string())?;
            tx.execute("DELETE FROM vectors WHERE segment_id=?1", [id]).map_err(|e| e.to_string())?;
            changed += 1;
        }
    }
    if changed > 0 {
        set_meta(&tx, "vectors_version", &python_float(now()))?;
    }
    tx.commit().map_err(|e| e.to_string())
}

fn read_meta(con: &Connection) -> Result<HashMap<String, String>, String> {
    con.prepare("SELECT key, value FROM meta")
        .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?.collect())
        .map_err(|e: rusqlite::Error| e.to_string())
}

fn round2(seconds: f64) -> f64 {
    (seconds * 100.0).round() / 100.0
}

/// Threads that read files: all usable CPUs but two (thread_budget in Python).
/// CPU threads indexing may use: the index_threads setting, else all but two (a quarter of them in the background).
fn thread_budget(settings: &Settings, background: bool) -> usize {
    if settings.index_threads > 0 {
        return settings.index_threads;
    }
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    if background { (cpus / 4).max(1) } else { cpus.saturating_sub(2).max(1) }
}

/// True only when Windows says the PC runs on battery; unknown counts as mains power (power.on_battery).
pub fn on_battery() -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
        let mut status: SYSTEM_POWER_STATUS = unsafe { std::mem::zeroed() };
        (unsafe { GetSystemPowerStatus(&mut status) }) != 0 && status.ACLineStatus == 0
    }
    #[cfg(not(windows))]
    false
}

const BATTERY_NOTE: &str = "On battery: text is searchable; the rest of indexing waits for mains power";

/// Brings the index in ``settings``' data folder up to date with its tracked folders (layers 1 and 2).
pub fn update(settings: &Settings, embedder: Option<&Embedder>, cancel: &AtomicBool, progress: &mut dyn FnMut(Progress)) -> Result<Summary, String> {
    update_with(settings, embedder, cancel, progress, false)
}

/// ``background``: an automatic run (the folder watcher, the catch-up at start): a quarter of the CPUs, and on battery
/// (unless index_on_battery) only names and text are brought up to date; Summary.paused says so.
pub fn update_with(
    settings: &Settings,
    embedder: Option<&Embedder>,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
    background: bool,
) -> Result<Summary, String> {
    if settings.contextual_chunks {
        return Err("AI passage contexts are on: this index is still updated by the Juno app".into());
    }
    let started = Instant::now();
    let mut summary = Summary { threads: thread_budget(settings, background), ..Summary::default() };
    // Past the text layer a run stops when cancelled, or (an automatic run on battery) pauses until mains power.
    let battery = background && !settings.index_on_battery;
    let paused = std::cell::Cell::new(false);
    let stopping = || {
        if battery && !paused.get() && on_battery() {
            paused.set(true);
        }
        cancel.load(Ordering::Relaxed) || paused.get()
    };
    std::fs::create_dir_all(&settings.home).map_err(|e| e.to_string())?;
    let mut con = open(&settings.db_path())?;
    let roots = Roots {
        roots: settings
            .tracked_folders
            .iter()
            .map(|f| {
                let real = dunce::canonicalize(f).unwrap_or_else(|_| f.clone());
                let key = real.to_string_lossy().into_owned();
                (real, key)
            })
            .collect(),
    };
    let tracked: HashSet<&String> = roots.roots.iter().map(|(_, k)| k).collect();

    // Files of folders that are no longer tracked leave the index.
    let rows: Vec<(String, String)> = con
        .prepare("SELECT path, root FROM files")
        .and_then(|mut s| s.query_map([], |r| Ok((r.get(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?.collect())
        .map_err(|e: rusqlite::Error| e.to_string())?;
    let stale: Vec<String> = rows.into_iter().filter(|(_, root)| !tracked.contains(root)).map(|(p, _)| p).collect();
    delete_files(&mut con, &stale)?;
    summary.removed += stale.len();

    let ocr_on = settings.ocr_enabled;
    let meta = read_meta(&con)?;
    ocr_switch(&mut con, ocr_on, &meta)?;
    let signature = format!("{ENRICH_VERSION}|context:off");
    let reread_documents = meta.get("search_signature").map(|s| s.split('|').next().unwrap_or("")) != Some(ENRICH_VERSION);

    // Layer 1: names. Every new file is findable by its name, in one transaction per folder.
    let mut code_files: Vec<(String, Vec<CodeFile>)> = vec![]; // per folder, for the code layer
    let mut todo: Vec<(String, String, Stat)> = vec![];
    for (root, key) in &roots.roots {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        if !root.is_dir() {
            summary.warnings.push(format!("{} is missing", root.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()));
            continue;
        }
        progress(Progress { phase: "scanning", done: 0, total: 0 });
        let found = discover(root);
        let found_code: Vec<&(String, Stat)> = found.iter().filter(|(p, _)| code_index::is_code(p)).collect();
        let known: HashMap<String, (i64, i64, String)> = con
            .prepare("SELECT path, mtime_ns, size, status FROM files WHERE root=?1")
            .and_then(|mut s| {
                s.query_map([key], |r| {
                    Ok((r.get(0)?, (r.get::<_, Option<i64>>(1)?.unwrap_or(0), r.get::<_, Option<i64>>(2)?.unwrap_or(0), r.get::<_, Option<String>>(3)?.unwrap_or_default())))
                })?
                .collect()
            })
            .map_err(|e: rusqlite::Error| e.to_string())?;
        let present: HashSet<&String> = found.iter().map(|(p, _)| p).collect();
        let removed: Vec<String> = known.keys().filter(|p| !present.contains(p)).cloned().collect();
        delete_files(&mut con, &removed)?;
        let new: Vec<&(String, Stat)> = found.iter().filter(|(p, _)| !known.contains_key(p)).collect();

        // "Only new files from now on": files already there when the folder was tracked are found by name only.
        let root_key = canonical(root);
        let since = settings.folder_since.iter().find(|(folder, _)| canonical(Path::new(folder)) == root_key).map(|(_, s)| *s);
        let since = since.filter(|s| meta.get(&format!("since_baseline:{key}")) != Some(&python_float(*s)));
        let skipped: HashSet<&String> = match since {
            Some(since) => new.iter().filter(|(p, st)| st.file_time < since && extract::unsupported_reason(p).is_none()).map(|(p, _)| p).collect(),
            None => HashSet::new(),
        };

        let tx = con.transaction().map_err(|e| e.to_string())?;
        for (path, st) in &new {
            if let Some(reason) = extract::unsupported_reason(path) {
                files_row(&tx, path, key, st, "unsupported", &reason, 0)?;
                summary.unsupported += 1;
                continue;
            }
            let media = extract::is_media(&suffix(path));
            let passage = name_only(path);
            insert_passage(&tx, path, 0, &passage, &passage.text, &name_terms(path))?;
            if skipped.contains(path) {
                files_row(&tx, path, key, st, "skipped", SKIPPED_NOTE, 1)?;
                continue;
            }
            files_row(&tx, path, key, st, if media { "ok" } else { "pending" }, "", 1)?;
            if media {
                summary.indexed += 1;
            }
        }
        if !new.is_empty() {
            touch_vectors(&tx)?;
        }
        if let Some(since) = since {
            set_meta(&tx, &format!("since_baseline:{key}"), &python_float(since))?;
        }
        tx.commit().map_err(|e| e.to_string())?;

        let waiting: Vec<(String, String, Stat)> = found
            .iter()
            .filter(|(p, st)| !skipped.contains(p) && needs_text(p, st, known.get(p), reread_documents))
            .map(|(p, st)| (key.clone(), p.clone(), *st))
            .collect();
        let rereads = waiting.iter().filter(|(_, p, _)| known.contains_key(p)).count();
        summary.found += found.len();
        summary.skipped += skipped.len();
        summary.changed += new.len() - skipped.len() + rereads;
        summary.unchanged += found.len() - new.len() + skipped.len() - rereads;
        summary.removed += removed.len();
        todo.extend(waiting);
        if settings.code_search {
            let files = found_code.into_iter().filter(|(p, _)| !skipped.contains(p));
            code_files.push((key.clone(), files.map(|(p, st)| CodeFile { path: p.clone(), size: st.size as u64, mtime_ns: st.mtime_ns }).collect()));
        }
        progress(Progress { phase: "names", done: found.len(), total: found.len() });
    }
    if !cancel.load(Ordering::Relaxed) {
        summary.seconds_to_names = Some(round2(started.elapsed().as_secs_f64()));
    }

    // Layer 2: text. Text-like files first, then Office files, then PDFs; smaller files first in each. Files are read
    // on worker threads and written here, in that order, a batch per transaction.
    let order = |path: &str| {
        let s = suffix(path);
        if extract::is_media(&s) {
            0
        } else if extract::TEXT_SUFFIXES.contains(&s.as_str()) {
            1
        } else if extract::OFFICE_SUFFIXES.contains(&s.as_str()) {
            2
        } else if s == ".pdf" {
            3
        } else {
            4
        }
    };
    todo.sort_by_key(|(_, p, st)| (order(p), st.size));
    let total = todo.len();
    let next = AtomicUsize::new(0);
    let (sender, inbox) = mpsc::sync_channel::<(usize, Read)>(summary.threads * 4);
    let written = std::thread::scope(|scope| -> Result<usize, String> {
        for _ in 0..summary.threads {
            let sender = sender.clone();
            let (todo, next) = (&todo, &next);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= todo.len() || cancel.load(Ordering::Relaxed) {
                    break;
                }
                if sender.send((i, read_file(&todo[i].1))).is_err() {
                    break;
                }
            });
        }
        drop(sender);
        let mut waiting: BTreeMap<usize, Read> = BTreeMap::new();
        let (mut at, mut batch_started) = (0usize, Instant::now());
        let sql = |con: &Connection, s: &str| con.execute_batch(s).map_err(|e| e.to_string());
        sql(&con, "BEGIN")?;
        for (i, read) in inbox.iter() {
            waiting.insert(i, read);
            while let Some(read) = waiting.remove(&at) {
                let (root, path, st) = &todo[at];
                if let Err(error) = write(&con, &roots, root, path, st, &read, ocr_on) {
                    let _ = sql(&con, "ROLLBACK");
                    return Err(error);
                }
                match read.status {
                    "ok" => summary.indexed += 1,
                    "error" => summary.errors += 1,
                    _ => summary.unsupported += 1,
                }
                at += 1;
                if batch_started.elapsed() > Duration::from_millis(500) {
                    // commit what is written: a stopped run keeps it, and search sees it
                    sql(&con, "COMMIT")?;
                    progress(Progress { phase: "indexing", done: at, total });
                    sql(&con, "BEGIN")?;
                    batch_started = Instant::now();
                }
            }
        }
        sql(&con, "COMMIT")?;
        Ok(at)
    })?;
    progress(Progress { phase: "indexing", done: written, total });
    if cancel.load(Ordering::Relaxed) {
        summary.warnings.push("Stopped early; finished files were kept".into());
    } else {
        summary.seconds_to_text = Some(round2(started.elapsed().as_secs_f64()));
        if meta.get("search_signature") != Some(&signature) {
            refresh_search_text(&mut con, &roots)?;
        }
    }

    if let Some(embedder) = embedder.filter(|_| !stopping()) {
        summary.embedded += embed_missing(&mut con, embedder, &stopping, progress, &mut summary.warnings)?;
        summary.seconds_to_core = Some(round2(started.elapsed().as_secs_f64()));
    }

    // The code layer, for AI tools (search_code). Its own database; off: the database is deleted.
    if !settings.code_search {
        code_index::remove(&settings.code_db_path());
    } else if !stopping() {
        let keys: Vec<String> = roots.roots.iter().map(|(_, k)| k.clone()).collect();
        if let Err(error) = update_code(settings, &code_files, &keys, embedder, &stopping, progress, &mut summary) {
            // the code layer is extra: file search must not suffer for it
            summary.warnings.push(format!("Code search could not be updated: {error}"));
        }
    }

    if paused.get() && !cancel.load(Ordering::Relaxed) {
        summary.paused = Some("battery".into());
        summary.warnings.push(BATTERY_NOTE.into());
    }
    let tx = con.transaction().map_err(|e| e.to_string())?;
    set_meta(&tx, "last_indexed", &chrono::Local::now().format("%Y-%m-%d %H:%M").to_string())?;
    if !cancel.load(Ordering::Relaxed) {
        set_meta(&tx, "search_signature", &signature)?;
        tx.execute("DELETE FROM media_cache WHERE used_at < ?1", [now() - CACHE_DAYS * 86400.0]).map_err(|e| e.to_string())?;
    }
    tx.commit().map_err(|e| e.to_string())?;
    summary.seconds = round2(started.elapsed().as_secs_f64());
    progress(Progress { phase: "done", done: 1, total: 1 });
    Ok(summary)
}

/// The code layer: chunks and keyword rows for changed code files of the scanned folders, files of untracked
/// folders dropped, then vectors for new chunks (Index._update_code).
fn update_code(
    settings: &Settings,
    files: &[(String, Vec<CodeFile>)],
    tracked: &[String],
    embedder: Option<&Embedder>,
    stopping: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(Progress),
    summary: &mut Summary,
) -> Result<(), String> {
    let mut index = CodeIndexWriter::open(&settings.code_db_path())?;
    index.keep_roots(tracked)?;
    let total = files.iter().map(|(_, f)| f.len()).sum();
    progress(Progress { phase: "reading code", done: 0, total });
    for (root, found) in files {
        if stopping() {
            return Ok(());
        }
        index.update_root(root, found, stopping)?;
    }
    summary.code_files = index.files();
    progress(Progress { phase: "reading code", done: total, total });
    if let Some(embedder) = embedder.filter(|_| !stopping()) {
        let result = index.embed_missing(embedder, stopping, &mut |done, count| progress(Progress { phase: "learning code", done, total: count }));
        embedder.runtime.release("index", Duration::from_secs(crate::runtime::LINGER_SECONDS));
        summary.code_embedded = result?;
    }
    Ok(())
}

/// Embeds passages that have no vector yet, in batches; re-embeds everything after a model change (_embed_missing).
/// A small job goes through the search server, a larger one to the index server, which exits a minute after.
fn embed_missing(con: &mut Connection, embedder: &Embedder, stopping: &dyn Fn() -> bool, progress: &mut dyn FnMut(Progress), warnings: &mut Vec<String>) -> Result<usize, String> {
    let signature = crate::index::vector_signature(SIGNATURE);
    let meta = read_meta(con)?;
    if meta.get("embed_signature") != Some(&signature) {
        let tx = con.transaction().map_err(|e| e.to_string())?;
        tx.execute("DELETE FROM vectors", []).map_err(|e| e.to_string())?;
        set_meta(&tx, "embed_signature", &signature)?;
        tx.commit().map_err(|e| e.to_string())?;
    }
    // what keyword search sees too: the passage with its header
    let missing = format!(
        "FROM segments s JOIN fts f ON f.rowid = s.id LEFT JOIN vectors v ON v.segment_id=s.id WHERE v.segment_id IS NULL AND {NOT_SKIPPED}"
    );
    let total: usize = con.query_row(&format!("SELECT count(*) {missing}"), [], |r| r.get::<_, i64>(0)).map_err(|e| e.to_string())? as usize;
    if total == 0 {
        return Ok(0);
    }
    let role = embedder.runtime.role_for_job(total);
    let size = if role == "search" { embedder.runtime.small_job().1 } else { embedder.batch };
    let (mut done, mut last) = (0usize, -1i64);
    let mut page: std::collections::VecDeque<(i64, String, String)> = Default::default();
    let sql = format!("SELECT s.id, s.path, f.text {missing} AND s.id > ?1 ORDER BY s.id LIMIT ?2");
    let result = loop {
        if stopping() {
            break Ok(());
        }
        if page.is_empty() {
            let rows: Vec<(i64, String, String)> = con
                .prepare_cached(&sql)
                .and_then(|mut st| {
                    st.query_map(params![last, size.max(EMBED_PAGE) as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, Option<String>>(2)?.unwrap_or_default())))?
                        .collect()
                })
                .map_err(|e: rusqlite::Error| e.to_string())?;
            let Some(end) = rows.last() else { break Ok(()) };
            last = end.0;
            page.extend(rows);
        }
        let batch: Vec<(i64, String, String)> = page.drain(..size.min(page.len())).collect();
        progress(Progress { phase: "embedding", done, total });
        let titles: Vec<String> =
            batch.iter().map(|(_, p, _)| Path::new(p).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()).collect();
        let texts: Vec<String> = batch.iter().map(|(_, _, t)| t.clone()).collect();
        let vectors = match embedder.embed_documents(role, &texts, &titles) {
            Ok(v) => v,
            Err(error) => {
                warnings.push(format!("Search by meaning paused: {error}"));
                break Ok(());
            }
        };
        let tx = con.transaction().map_err(|e| e.to_string())?;
        for ((id, _, _), vector) in batch.iter().zip(&vectors) {
            // stored as Python stores it: float32, at unit length in float32
            let mut values: Vec<f32> = vector.iter().map(|x| *x as f32).collect();
            let norm = values.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            values.iter_mut().for_each(|x| *x /= norm);
            let blob: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            tx.prepare_cached("INSERT OR REPLACE INTO vectors VALUES(?1,?2,?3)")
                .and_then(|mut st| st.execute(params![id, values.len() as i64, blob]))
                .map_err(|e| e.to_string())?;
        }
        touch_vectors(&tx)?;
        tx.commit().map_err(|e| e.to_string())?;
        done += batch.len();
    };
    progress(Progress { phase: "embedding", done, total });
    embedder.runtime.release("index", Duration::from_secs(crate::runtime::LINGER_SECONDS));
    result.map(|_: ()| done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_secrets() {
        assert_eq!(name_terms(r"C:\a\Q3_budget-final.xlsx"), "Q3 budget final xlsx");
        assert_eq!(name_terms(r"C:\a\_x.txt"), " x txt");
        assert!(looks_secret("id_rsa"));
        assert!(looks_secret(".env.local"));
        assert!(looks_secret("server.pem"));
        assert!(looks_secret("my_api-key.txt"));
        assert!(!looks_secret("budget.xlsx"));
    }
}
