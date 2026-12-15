//! The index file (index.sqlite, schema version 3, shared with the Python app) and keyword search over it.
//! A port of Index.search, _keyword, _phrases, _semantic, _matrix, _fuse, _rows and _place in juno/index.py: keyword
//! and meaning matches fused by reciprocal rank.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use rusqlite::{params, Connection, OpenFlags};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::embed::{QueryVectors, MIN_SIMILARITY, CONFIDENT_PICTURE_SIMILARITY};
use crate::location::location_label;
use crate::settings::Settings;
use crate::text::{is_confident, snippet, tokens, variants, QueryProfile};

pub const RRF_K: f64 = 60.0;
/// Per identifier a passage contains exactly; fused RRF scores stay below 2 / RRF_K.
pub const PHRASE_BOOST: f64 = 1.0;
/// Meaning matches must be this close to the best one (EmbeddingGemma cosine).
pub const SEMANTIC_BAND: f64 = 0.06;
/// What the vectors were made with: the model's vector space and the search text's header format.
pub fn vector_signature(model: &str) -> String {
    format!("{model}|{}", crate::indexer::ENRICH_VERSION)
}
const SEARCH_SQL: &str = "SELECT rowid, bm25(fts, 1.0, 2.5) FROM fts WHERE fts MATCH ?1 ORDER BY bm25(fts, 1.0, 2.5) LIMIT ?2";
const SCOPED_SQL: &str = "SELECT rowid, bm25(fts, 1.0, 2.5) FROM fts WHERE fts MATCH ?1 AND rowid IN (SELECT value FROM json_each(?3)) \
                          ORDER BY bm25(fts, 1.0, 2.5) LIMIT ?2";

/// The passages of one file a chat about it searches (as JSON for SQL, and as a set).
pub struct Scope {
    json: String,
    ids: std::collections::HashSet<i64>,
    target: String,
}

/// A passage that may answer a question (retrieve in Python): its fused score and where it is.
#[derive(Debug, Clone)]
pub struct Candidate {
    pub segment_id: i64,
    pub path: String,
    pub ord: i64,
    pub kind: String,
    pub text: String,
    pub loc: Map<String, Value>,
    pub header: String,
    pub score: f64,
    pub relevance: f64,
}

/// A passage next to another one of the same file.
#[derive(Debug, Clone)]
pub struct Neighbour {
    pub segment_id: i64,
    pub ord: i64,
    pub kind: String,
    pub text: String,
    pub loc: Map<String, Value>,
}

fn parse_loc(text: Option<String>) -> Map<String, Value> {
    text.and_then(|l| serde_json::from_str::<Value>(&l).ok()).and_then(|v| v.as_object().cloned()).unwrap_or_default()
}

/// Python's paths.canonical: the real path, case-folded on Windows.
pub fn canonical(path: &str) -> String {
    normcase(&realpath(Path::new(path)).to_string_lossy())
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub limit: usize,
    pub per_file: usize,
    pub include_weak: bool,
    /// Only passages of this one file.
    pub path: Option<String>,
    /// Only files with these suffixes ('.pdf'); from extract::kind_suffixes.
    pub suffixes: Option<HashSet<String>>,
    /// Only files changed at or after / before these times (nanoseconds since 1970, as files.mtime_ns).
    pub modified_after: Option<f64>,
    pub modified_before: Option<f64>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions { limit: 10, per_file: 2, include_weak: false, path: None, suffixes: None, modified_after: None, modified_before: None }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub segment_id: i64,
    pub path: String,
    pub filename: String,
    pub folder: String,
    pub kind: String,
    pub file_type: String,
    pub location: String,
    pub snippet: String,
    pub score: f64,
    pub keyword_rank: Option<usize>,
    pub semantic_rank: Option<usize>,
    pub semantic_similarity: Option<f64>,
    pub size: i64,
    pub modified: String,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub weak: bool,
    /// On the first result: why meaning search was left out ("catching up", "unavailable").
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// The passage's place in its file (page, line, slide, …), as stored, merged into the result as Python does.
    #[serde(flatten)]
    pub loc: Map<String, Value>,
}

#[derive(Debug, Clone, Default)]
struct Fused {
    score: f64,
    keyword_rank: Option<usize>,
    semantic_rank: Option<usize>,
    semantic_score: Option<f64>,
}

/// Every stored vector at unit length, one row each, rebuilt when meta's vectors_version changes.
struct Matrix {
    version: Option<String>,
    ids: Vec<i64>,
    data: Vec<f32>,
    dim: usize,
    picture: Vec<bool>,
}

struct Row {
    path: String,
    kind: String,
    text: String,
    location: String,
    size: i64,
    mtime_ns: i64,
    seen: String,
}

pub struct Index {
    con: Connection,
    roots: Vec<PathBuf>,
    matrix: RefCell<Option<Matrix>>,
}

#[derive(Debug)]
pub enum IndexError {
    Missing(PathBuf),
    Sqlite(rusqlite::Error),
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexError::Missing(path) => write!(f, "No index at {} yet: index a folder first", path.display()),
            IndexError::Sqlite(error) => write!(f, "The index could not be read: {error}"),
        }
    }
}

impl std::error::Error for IndexError {}

impl From<rusqlite::Error> for IndexError {
    fn from(error: rusqlite::Error) -> Self {
        IndexError::Sqlite(error)
    }
}

/// Python's os.path.normcase: case and separators folded on Windows, unchanged elsewhere.
fn normcase(path: &str) -> String {
    if cfg!(windows) { path.replace('/', "\\").to_lowercase() } else { path.to_string() }
}

/// Python's os.path.realpath, without Windows' \\?\ prefix; a path that cannot be resolved stays as given.
fn realpath(path: &Path) -> PathBuf {
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

impl Index {
    /// Opens the index read-only (query_only), next to the Python app, which may be writing it.
    pub fn open(settings: &Settings) -> Result<Index, IndexError> {
        let db = settings.db_path();
        if !db.is_file() {
            return Err(IndexError::Missing(db));
        }
        let con = Connection::open_with_flags(&db, OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
        con.busy_timeout(Duration::from_secs(30))?;
        con.pragma_update(None, "query_only", true)?;
        let roots = settings.tracked_folders.iter().map(|f| realpath(f)).collect();
        Ok(Index { con, roots, matrix: RefCell::new(None) })
    }

    /// Files whose text is searchable (the footer's count; status()['files'] in Python).
    pub fn file_count(&self) -> i64 {
        self.con.query_row("SELECT count(*) FROM files WHERE status='ok'", [], |r| r.get(0)).unwrap_or(0)
    }

    /// (root, display folder) of an indexed file, or None when no tracked folder holds it.
    pub fn place(&self, path: &str) -> Option<String> {
        let lowered = normcase(path);
        let sep = if cfg!(windows) { '\\' } else { '/' };
        let root = self.roots.iter().find(|r| {
            let r = normcase(&r.to_string_lossy());
            lowered == r || lowered.starts_with(&format!("{}{sep}", r.trim_end_matches(sep)))
        })?;
        let parent = Path::new(path).parent().unwrap_or(Path::new(""));
        let parent_parts: Vec<Component> = parent.components().collect();
        let root_len = root.components().count();
        let mut parts = vec![root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()];
        if parent_parts.len() > root_len {
            parts.extend(parent_parts[root_len..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned()));
        }
        Some(parts.join(" › "))
    }

    fn ranked(&self, matching: &str, pool: usize, scope: Option<&Scope>) -> Vec<(i64, f64)> {
        let Ok(mut statement) = self.con.prepare_cached(if scope.is_some() { SCOPED_SQL } else { SEARCH_SQL }) else { return vec![] };
        let map = |row: &rusqlite::Row| Ok((row.get::<_, i64>(0)?, -row.get::<_, f64>(1)?));
        let rows = match scope {
            Some(scope) => statement.query_map(params![matching, pool as i64, scope.json], map),
            None => statement.query_map(params![matching, pool as i64], map),
        };
        match rows {
            Ok(rows) => rows.collect::<Result<Vec<_>, _>>().unwrap_or_default(), // a query FTS can't parse: nothing
            Err(_) => vec![],
        }
    }

    /// Whole words (and simple singulars) first; then 3+ letter prefixes so results appear while typing.
    fn keyword(&self, query: &str, pool: usize, scope: Option<&Scope>) -> Vec<(i64, f64)> {
        let toks = tokens(query);
        if toks.is_empty() {
            return vec![];
        }
        let mut forms: Vec<String> = vec![];
        for token in &toks {
            for v in variants(token) {
                if !forms.contains(&v) {
                    forms.push(v);
                }
            }
        }
        let quoted: Vec<String> = forms.iter().map(|v| format!("\"{}\"", v.replace('"', "\"\""))).collect();
        let exact = quoted.join(" OR ");
        let prefix = quoted
            .iter()
            .zip(&forms)
            .filter(|(_, v)| v.chars().count() >= 3)
            .map(|(q, _)| format!("{q}*"))
            .collect::<Vec<_>>()
            .join(" OR ");
        let mut ranked = self.ranked(&exact, pool, scope);
        if !prefix.is_empty() && ranked.len() < pool {
            let seen: std::collections::HashSet<i64> = ranked.iter().map(|(id, _)| *id).collect();
            let more: Vec<(i64, f64)> =
                self.ranked(&prefix, pool, scope).into_iter().filter(|(id, _)| !seen.contains(id)).take(pool - ranked.len()).collect();
            ranked.extend(more);
        }
        ranked
    }

    /// For each identifier or date in the query, the passages that contain it as a phrase (its pieces adjacent and in
    /// order, in any of its written forms), best BM25 first.
    fn phrases(&self, profile: &QueryProfile, pool: usize, scope: Option<&Scope>) -> Vec<Vec<(i64, f64)>> {
        let mut lists = vec![];
        for (number, forms) in profile.identifiers.iter().enumerate() {
            let phrases: Vec<String> = forms.iter().map(|f| format!("\"{}\"", f.join(" "))).collect();
            let mut matches = vec![phrases.join(" OR ")];
            if profile.typing == Some(number) {
                // being typed: its last piece may be a prefix; whole matches stay ahead (they are in both lists)
                matches.push(phrases.iter().map(|p| format!("{p} *")).collect::<Vec<_>>().join(" OR "));
            }
            for m in matches {
                lists.push(self.ranked(&m, pool, scope));
            }
        }
        lists
    }

    /// Reciprocal-rank fusion of the keyword and meaning lists: [(segment_id, info)] best first. Each identifier a
    /// passage contains lifts it above every passage that contains fewer. Ties keep the order passages were first met
    /// in (as Python's dict and sort).
    fn fuse(keyword: &[(i64, f64)], semantic: &[(i64, f64)], phrases: &[Vec<(i64, f64)>], semantic_weight: f64) -> Vec<(i64, Fused)> {
        let mut order: Vec<(i64, Fused)> = vec![];
        let mut at: HashMap<i64, usize> = HashMap::new();
        let mut entry = |id: i64, order: &mut Vec<(i64, Fused)>| -> usize {
            *at.entry(id).or_insert_with(|| {
                order.push((id, Fused::default()));
                order.len() - 1
            })
        };
        for (rank, (id, _)) in keyword.iter().enumerate() {
            let i = entry(*id, &mut order);
            order[i].1.score += 1.0 / (RRF_K + rank as f64 + 1.0);
            order[i].1.keyword_rank = Some(rank + 1);
        }
        for (rank, (id, similarity)) in semantic.iter().enumerate() {
            let i = entry(*id, &mut order);
            order[i].1.score += semantic_weight / (RRF_K + rank as f64 + 1.0);
            order[i].1.semantic_rank = Some(rank + 1);
            order[i].1.semantic_score = Some(*similarity);
        }
        for ranked in phrases {
            for (rank, (id, _)) in ranked.iter().enumerate() {
                let i = entry(*id, &mut order);
                order[i].1.score += PHRASE_BOOST + 1.0 / (RRF_K + rank as f64 + 1.0);
            }
        }
        order.sort_by(|a, b| b.1.score.partial_cmp(&a.1.score).unwrap_or(std::cmp::Ordering::Equal));
        order
    }

    fn meta(&self, key: &str) -> Option<String> {
        self.con.query_row("SELECT value FROM meta WHERE key=?1", [key], |r| r.get(0)).ok()
    }

    /// Loads the stored vectors when they changed since the last search (meta's vectors_version).
    fn load_matrix(&self) -> rusqlite::Result<()> {
        let version = self.meta("vectors_version");
        if self.matrix.borrow().as_ref().is_some_and(|m| m.version == version) {
            return Ok(());
        }
        *self.matrix.borrow_mut() = None; // let the old matrix go before the new one is built
        let (count, dim, dims): (i64, Option<i64>, i64) =
            self.con.query_row("SELECT count(*), max(dim), count(DISTINCT dim) FROM vectors", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
        let dim = dim.unwrap_or(0).max(0) as usize;
        let mut matrix = Matrix { version, ids: Vec::with_capacity(count as usize), data: vec![], dim, picture: vec![] };
        if count > 0 && dims == 1 {
            matrix.data.reserve(count as usize * dim);
            let mut statement = self.con.prepare("SELECT v.segment_id, v.vector, s.kind FROM vectors v LEFT JOIN segments s ON s.id = v.segment_id")?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                let blob: Vec<u8> = row.get(1)?;
                if blob.len() != dim * 4 {
                    continue;
                }
                matrix.ids.push(row.get(0)?);
                matrix.picture.push(row.get::<_, Option<String>>(2)?.as_deref() == Some("picture"));
                matrix.data.extend(blob.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            }
        }
        *self.matrix.borrow_mut() = Some(matrix);
        Ok(())
    }

    /// Meaning matches [(segment id, similarity)], best first. Text passages and picture vectors each keep the matches
    /// near their own best one (a picture's similarity to a text query runs on its own scale). Also a note when
    /// meaning search had to be left out.
    fn semantic(
        &self,
        query: &str,
        pool: usize,
        meaning: Option<&dyn QueryVectors>,
        band: f64,
        scope: Option<&Scope>,
        pictures: bool,
    ) -> (Vec<(i64, f64)>, Option<String>) {
        let Some(meaning) = meaning else { return (vec![], None) };
        if self.meta("embed_signature") != Some(vector_signature(&meaning.signature())) {
            return (vec![], Some("Search by meaning is catching up — Rescan to finish.".into()));
        }
        if self.load_matrix().is_err() {
            return (vec![], None);
        }
        let matrix = self.matrix.borrow();
        let Some(matrix) = matrix.as_ref().filter(|m| !m.ids.is_empty() && m.dim > 0) else { return (vec![], None) };
        let mut vector = match meaning.query_vector(query) {
            Ok(v) => v,
            Err(error) => return (vec![], Some(format!("Search by meaning unavailable ({error}); showing keyword matches."))),
        };
        if vector.len() != matrix.dim {
            return (vec![], Some("Search by meaning needs a Rescan (the model changed).".into()));
        }
        let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        vector.iter_mut().for_each(|x| *x /= norm);
        let scores = dot_all(&matrix.data, &vector, matrix.dim);
        let mut found: Vec<(i64, f64)> = vec![];
        let groups: &[bool] = if pictures && matrix.picture.iter().any(|p| *p) { &[false, true] } else { &[false] };
        // with a scope, only that file's passages compete (and set the bar for "close to the best")
        let inside = |i: usize| scope.is_none_or(|s| s.ids.contains(&matrix.ids[i]));
        for picture in groups {
            let mut order: Vec<usize> = (0..scores.len()).filter(|i| matrix.picture[*i] == *picture && inside(*i)).collect();
            order.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap_or(std::cmp::Ordering::Equal));
            order.truncate(pool);
            let Some(best) = order.first().map(|i| scores[*i] as f64) else { continue };
            // near the best one and above the model's relevance floor: an unrelated query finds nothing
            let floor = MIN_SIMILARITY.max(best - band);
            found.extend(order.iter().filter(|i| scores[**i] as f64 >= floor).map(|i| (matrix.ids[*i], scores[*i] as f64)));
        }
        found.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        (found, None)
    }

    fn rows(&self, ids: &[i64]) -> rusqlite::Result<HashMap<i64, Row>> {
        let mut statement = self.con.prepare_cached(
            "SELECT s.id, s.path, s.kind, s.text, s.location, f.size, f.mtime_ns, x.text, x.name FROM segments s \
             JOIN files f ON f.path = s.path LEFT JOIN fts x ON x.rowid = s.id WHERE s.id IN (SELECT value FROM json_each(?1))",
        )?;
        let ids = serde_json::to_string(ids).unwrap();
        let rows = statement.query_map([ids], |r| {
            let (x_text, x_name): (Option<String>, Option<String>) = (r.get(7)?, r.get(8)?);
            let text: String = r.get::<_, Option<String>>(3)?.unwrap_or_default();
            let seen = [x_text, x_name].into_iter().flatten().filter(|p| !p.is_empty()).collect::<Vec<_>>().join("\n");
            Ok((
                r.get::<_, i64>(0)?,
                Row {
                    path: r.get(1)?,
                    kind: r.get(2)?,
                    seen: if seen.is_empty() { text.clone() } else { seen },
                    text,
                    location: r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                    size: r.get::<_, Option<i64>>(5)?.unwrap_or(0),
                    mtime_ns: r.get::<_, Option<i64>>(6)?.unwrap_or(0),
                },
            ))
        })?;
        rows.collect()
    }

    /// Ranked keyword results across the tracked folders: confident matches only, then (with include_weak) the weaker
    /// ones, each file at most ``per_file`` times, ``limit`` in all.
    /// ``meaning``: the model for meaning matches (None: keyword search only).
    pub fn search(&self, query: &str, options: &SearchOptions, meaning: Option<&dyn QueryVectors>) -> Result<Vec<SearchResult>, IndexError> {
        let query = query.trim();
        if query.is_empty() {
            return Ok(vec![]);
        }
        let limit = options.limit.clamp(1, 50);
        let (after, before) = (options.modified_after, options.modified_before);
        let filtered = options.suffixes.is_some() || after.is_some() || before.is_some();
        let pool = (limit * 4).max(40) * if filtered { 5 } else { 1 }; // a filter drops candidates after ranking: look further down
        let scope = options.path.as_deref().map(|p| self.scope(p));
        let profile = QueryProfile::new(query);
        let keyword = self.keyword(query, pool, scope.as_ref());
        let phrases = self.phrases(&profile, pool, scope.as_ref());
        let (semantic, note) = self.semantic(query, pool, meaning, SEMANTIC_BAND, scope.as_ref(), true);
        let mut ordered = Self::fuse(&keyword, &semantic, &phrases, profile.semantic_weight);
        let ids: Vec<i64> = ordered.iter().map(|(id, _)| *id).collect();
        let rows = self.rows(&ids)?;
        if meaning.is_some() {
            // A picture has no words, so it is never in the keyword list and would always rank below a passage in
            // both lists, however weak. A confident picture match counts for both.
            let mut lifted = false;
            for (id, info) in ordered.iter_mut() {
                if rows.get(id).is_some_and(|r| r.kind == "picture") && info.semantic_score.unwrap_or(0.0) >= CONFIDENT_PICTURE_SIMILARITY {
                    info.score *= 2.0;
                    lifted = true;
                }
            }
            if lifted {
                ordered.sort_by(|a, b| b.1.score.partial_cmp(&a.1.score).unwrap_or(std::cmp::Ordering::Equal));
            }
        }
        let toks = tokens(query);

        let make = |id: i64, info: &Fused, row: &Row, folder: String, weak: bool| -> SearchResult {
            let loc: Map<String, Value> = serde_json::from_str(if row.location.is_empty() { "{}" } else { &row.location })
                .ok()
                .and_then(|v: Value| v.as_object().cloned())
                .unwrap_or_default();
            let path = Path::new(&row.path);
            SearchResult {
                segment_id: id,
                path: row.path.clone(),
                filename: path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                folder,
                kind: row.kind.clone(),
                file_type: path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default(),
                location: location_label(&row.kind, &loc),
                snippet: if row.kind == "picture" { String::new() } else { snippet(&row.text, &toks, 240) },
                score: (info.score * 1e5).round() / 1e5,
                keyword_rank: info.keyword_rank,
                semantic_rank: info.semantic_rank,
                semantic_similarity: info.semantic_score.map(|s| (s * 1e4).round() / 1e4),
                size: row.size,
                modified: modified(row.mtime_ns),
                weak,
                notes: vec![],
                loc,
            }
        };

        let mut results = vec![];
        let mut weak = vec![];
        let mut per: HashMap<&str, usize> = HashMap::new();
        for (id, info) in &ordered {
            let Some(row) = rows.get(id) else { continue };
            let Some(folder) = self.place(&row.path) else { continue };
            if filtered {
                let suffix = Path::new(&row.path).extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase())).unwrap_or_default();
                let mtime = row.mtime_ns as f64;
                if options.suffixes.as_ref().is_some_and(|s| !s.contains(&suffix))
                    || after.is_some_and(|a| mtime < a)
                    || before.is_some_and(|b| mtime >= b)
                {
                    continue;
                }
            }
            if !is_confident(&profile, &row.seen, &row.kind, info.semantic_score) {
                if options.include_weak {
                    weak.push((*id, info, row, folder));
                }
                continue;
            }
            let count = per.entry(row.path.as_str()).or_insert(0);
            if *count >= options.per_file {
                continue;
            }
            *count += 1;
            results.push(make(*id, info, row, folder, false));
            if results.len() >= limit {
                break;
            }
        }
        for (id, info, row, folder) in weak {
            // weaker matches after every confident one
            if results.len() >= limit {
                break;
            }
            let count = per.entry(row.path.as_str()).or_insert(0);
            if *count >= options.per_file {
                continue;
            }
            *count += 1;
            results.push(make(id, info, row, folder, true));
        }
        if let (Some(note), Some(first)) = (note, results.first_mut()) {
            first.notes.push(note);
        }
        Ok(results)
    }
}

impl Index {
    /// 'Downloads › Reports' for a file in Downloads\\Reports (the parent folder when no tracked folder holds it).
    pub fn display_folder(&self, path: &str) -> String {
        self.place(path).unwrap_or_else(|| Path::new(path).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default())
    }

    /// The passage ids of one file, matched the way paths are compared everywhere else.
    pub fn scope(&self, path: &str) -> Scope {
        let target = canonical(path);
        let indexed: Vec<String> = self
            .con
            .prepare_cached("SELECT path FROM files")
            .and_then(|mut s| s.query_map([], |r| r.get(0)).and_then(|rows| rows.collect()))
            .unwrap_or_default();
        // Indexed paths are real paths: compare them as text first, and resolve each one only if none matches.
        let mut files: Vec<&String> = indexed.iter().filter(|p| normcase(p) == target).collect();
        if files.is_empty() {
            files = indexed.iter().filter(|p| canonical(p) == target).collect();
        }
        let mut ids = vec![];
        for file in files {
            if let Ok(mut s) = self.con.prepare_cached("SELECT id FROM segments WHERE path=?1") {
                if let Ok(rows) = s.query_map([file], |r| r.get::<_, i64>(0)) {
                    ids.extend(rows.filter_map(Result::ok));
                }
            }
        }
        Scope { json: serde_json::to_string(&ids).unwrap(), ids: ids.into_iter().collect(), target }
    }

    /// Candidate passages for answering ``query``: keyword and meaning matches, ``pool`` of each, fused by reciprocal
    /// rank to the best ``keep``. No per-file limit; file-name-only entries and pictures are left out.
    pub fn retrieve(
        &self,
        query: &str,
        meaning: Option<&dyn QueryVectors>,
        pool: usize,
        keep: usize,
        path: Option<&str>,
        band: f64,
    ) -> Vec<Candidate> {
        let query = query.trim();
        if query.is_empty() {
            return vec![];
        }
        let scope = path.map(|p| self.scope(p));
        let profile = QueryProfile::new(query);
        let keyword = self.keyword(query, pool, scope.as_ref());
        let (semantic, _) = self.semantic(query, pool, meaning, band, scope.as_ref(), false); // answers need text
        let phrases = self.phrases(&profile, pool, scope.as_ref());
        let ordered = Self::fuse(&keyword, &semantic, &phrases, profile.semantic_weight);
        let ids: Vec<i64> = ordered.iter().map(|(id, _)| *id).collect();
        let Ok(mut statement) = self.con.prepare_cached(
            "SELECT s.id, s.path, s.ord, s.kind, s.text, s.location FROM segments s JOIN files f ON f.path = s.path \
             WHERE s.id IN (SELECT value FROM json_each(?1)) AND f.status='ok'",
        ) else {
            return vec![];
        };
        let rows: HashMap<i64, (String, i64, String, String, Option<String>)> = statement
            .query_map([serde_json::to_string(&ids).unwrap()], |r| {
                Ok((r.get(0)?, (r.get(1)?, r.get(2)?, r.get(3)?, r.get::<_, Option<String>>(4)?.unwrap_or_default(), r.get(5)?)))
            })
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default();
        let mut found = vec![];
        for (id, info) in ordered {
            let Some((file, ord, kind, text, location)) = rows.get(&id) else { continue };
            if kind == "file" || kind == "picture" {
                continue;
            }
            if scope.as_ref().is_some_and(|s| canonical(file) != s.target) {
                continue;
            }
            let Some(folder) = self.place(file) else { continue };
            let loc = parse_loc(location.clone());
            found.push(Candidate {
                segment_id: id,
                path: file.clone(),
                ord: *ord,
                kind: kind.clone(),
                text: text.clone(),
                header: crate::extract::chunk_header(file, &folder, kind, &loc),
                loc,
                score: info.score,
                relevance: 0.0,
            });
            if found.len() >= keep {
                break;
            }
        }
        found
    }

    /// Passages next to passage ``ord`` of ``path`` (same file, readable text only), in order.
    pub fn neighbours(&self, path: &str, ord: i64, radius: i64) -> Vec<Neighbour> {
        let Ok(mut statement) = self.con.prepare_cached(
            "SELECT id, ord, kind, text, location FROM segments WHERE path=?1 AND ord BETWEEN ?2 AND ?3 \
             AND ord >= 0 AND kind NOT IN ('file', 'picture') ORDER BY ord",
        ) else {
            return vec![];
        };
        statement
            .query_map(params![path, ord - radius, ord + radius], |r| {
                Ok(Neighbour {
                    segment_id: r.get(0)?,
                    ord: r.get(1)?,
                    kind: r.get(2)?,
                    text: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                    loc: parse_loc(r.get(4)?),
                })
            })
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    /// {segment id: unit vector} for the passages that have one (for diversity among an answer's sources).
    pub fn vectors_for(&self, ids: &[i64]) -> HashMap<i64, Vec<f32>> {
        if self.load_matrix().is_err() {
            return HashMap::new();
        }
        let matrix = self.matrix.borrow();
        let Some(matrix) = matrix.as_ref().filter(|m| m.dim > 0) else { return HashMap::new() };
        let wanted: std::collections::HashSet<i64> = ids.iter().copied().collect();
        let mut out = HashMap::new();
        for (row, id) in matrix.ids.iter().enumerate() {
            if wanted.contains(id) {
                out.insert(*id, matrix.data[row * matrix.dim..(row + 1) * matrix.dim].to_vec());
            }
        }
        out
    }
}

/// Every row's dot product with ``vector`` (rows of ``dim`` numbers); split over threads for a large index.
fn dot_all(data: &[f32], vector: &[f32], dim: usize) -> Vec<f32> {
    let rows = data.len() / dim;
    let mut scores = vec![0f32; rows];
    let dot = |row: &[f32]| row.iter().zip(vector).map(|(a, b)| a * b).sum::<f32>();
    let threads = if rows > 50_000 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8) } else { 1 };
    if threads == 1 {
        for (score, row) in scores.iter_mut().zip(data.chunks_exact(dim)) {
            *score = dot(row);
        }
        return scores;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (out, rows) in scores.chunks_mut(per).zip(data.chunks(per * dim)) {
            scope.spawn(move || {
                for (score, row) in out.iter_mut().zip(rows.chunks_exact(dim)) {
                    *score = dot(row);
                }
            });
        }
    });
    scores
}

/// The indexed text of one file from its matching passage on: what the preview shows (read_excerpt in Python).
#[derive(Debug, Clone, Serialize)]
pub struct Excerpt {
    /// None when the file has no text passages (a picture without text).
    pub location: Option<String>,
    pub text: String,
    pub truncated: bool,
}

impl Index {
    pub fn excerpt(&self, path: &str, segment_id: Option<i64>, max_chars: usize) -> Result<Excerpt, String> {
        self.read_excerpt(path, segment_id, None, None, max_chars)
    }

    /// Indexed text of one file, starting at the passage ``segment_id``, the first on ``page`` or the one holding
    /// ``line`` (read_excerpt in Python). Only a file that is still inside a tracked folder.
    pub fn read_excerpt(&self, path: &str, segment_id: Option<i64>, page: Option<i64>, line: Option<i64>, max_chars: usize) -> Result<Excerpt, String> {
        let max_chars = max_chars.clamp(200, 8000);
        let target = canonical(path);
        let sep = if cfg!(windows) { '\\' } else { '/' };
        let inside = self.roots.iter().any(|root| {
            let root = canonical(&root.to_string_lossy());
            target == root || target.starts_with(&format!("{}{sep}", root.trim_end_matches(sep)))
        });
        if !inside {
            return Err("This file is no longer in a tracked folder".into());
        }
        if !realpath(Path::new(path)).is_file() {
            return Err("File not found — it may have been moved or deleted".into());
        }
        let status: Option<(String, Option<String>)> = self
            .con
            .query_row("SELECT status, error FROM files WHERE path=?1", [path], |r| Ok((r.get(0)?, r.get(1)?)))
            .ok();
        match status {
            None => return Err("This file is not indexed yet.".into()),
            Some((s, _)) if s == "pending" => return Err("This file is still being indexed — its text is not read yet.".into()),
            Some((s, error)) if s != "ok" => return Err(error.unwrap_or_else(|| "This file has no searchable text".into())),
            _ => {}
        }
        let mut statement = self
            .con
            .prepare_cached("SELECT id, kind, text, location FROM segments WHERE path=?1 ORDER BY ord")
            .map_err(|e| e.to_string())?;
        let passages: Vec<(i64, String, String, Map<String, Value>)> = statement
            .query_map([path], |r| {
                let loc: Option<String> = r.get(3)?;
                let loc = loc.and_then(|l| serde_json::from_str::<Value>(&l).ok()).and_then(|v| v.as_object().cloned());
                Ok((r.get(0)?, r.get(1)?, r.get::<_, Option<String>>(2)?.unwrap_or_default(), loc.unwrap_or_default()))
            })
            .map_err(|e| e.to_string())?
            .filter_map(Result::ok)
            .filter(|(_, kind, _, _)| kind != "file" && kind != "picture") // just the name / no text
            .collect();
        let number = |loc: &Map<String, Value>, key: &str| loc.get(key).and_then(Value::as_i64);
        let start = passages
            .iter()
            .position(|(id, _, _, loc)| {
                segment_id.is_some_and(|s| s == *id)
                    || page.is_some_and(|p| number(loc, "page") == Some(p))
                    || line.is_some_and(|l| number(loc, "line").unwrap_or(0) <= l && l <= number(loc, "end_line").unwrap_or(0))
            })
            .unwrap_or(0);
        let (mut parts, mut used, mut first, mut last) = (vec![], 0usize, None::<String>, String::new());
        for (_, kind, text, loc) in &passages[start..] {
            if used >= max_chars {
                break;
            }
            let piece: String = text.chars().take(max_chars - used).collect();
            used += piece.chars().count();
            let label = location_label(kind, loc);
            let ocr = loc.get("ocr").and_then(Value::as_bool).unwrap_or(false);
            parts.push(if kind == "video" || kind == "slide" || ocr { format!("[{label}]\n{piece}") } else { piece });
            first.get_or_insert_with(|| label.clone());
            last = label;
        }
        Ok(Excerpt {
            location: first.map(|first| if first == last { first } else { format!("{first} to {last}") }),
            truncated: used >= max_chars || start + parts.len() < passages.len(),
            text: parts.join("\n\n"),
        })
    }
}

/// '%Y-%m-%d %H:%M' in local time, as the Python app shows it.
fn modified(mtime_ns: i64) -> String {
    use chrono::{Local, TimeZone};
    let seconds = mtime_ns.div_euclid(1_000_000_000);
    Local.timestamp_opt(seconds, 0).single().map(|t| t.format("%Y-%m-%d %H:%M").to_string()).unwrap_or_default()
}
