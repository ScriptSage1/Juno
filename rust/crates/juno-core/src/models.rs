//! The model files Juno runs with llama.cpp, and their downloads: a port of juno/models.py.
//!
//! Where a file is found (Juno's own copy, the one that came with Juno, JUNO_MODELS_DIR's, Ollama's) is crate::runtime's
//! ``find_*``; this module adds what Settings and first-run setup need: each file's state, downloads and removal, and the
//! llama.cpp engine's download.
//!
//! Downloads are resumable (HTTP Range into ``<name>.part``), checked by SHA-256 before the file is put in place, and
//! show nothing themselves: they report bytes through ``progress`` and stop when ``cancel`` is set, keeping the part file
//! for the next try. Only https addresses are used (plus http://127.0.0.1, which the tests serve).

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Serialize;

use crate::runtime::{self, Runtime};

/// A model file Juno can use (models.ModelFile).
#[derive(Debug, Clone, Copy)]
pub struct ModelFile {
    pub key: &'static str,
    /// what uses it: 'embed' (search and indexing), 'pictures' (the index server only), 'answer'
    pub role: &'static str,
    pub label: &'static str,
    /// under JUNO_HOME\models
    pub folder: &'static str,
    pub name: &'static str,
    pub size: u64,
    /// also the name of Ollama's blob (sha256-<hash>)
    pub sha256: &'static str,
    pub licence: &'static str,
    /// download addresses; empty: Juno has none for this file
    pub urls: &'static [&'static str],
}

// The two EmbeddingGemma 2 files are assets of a release on Juno's GitHub repository (the user's decision, 2026-11-13).
const EMBED_LICENCE: &str = "Apache-2.0 (Google DeepMind); Gemma Prohibited Use Policy applies";

pub const EMBED_TEXT: ModelFile = ModelFile {
    key: "embed-text",
    role: "embed",
    label: "EmbeddingGemma 2, text, 8-bit",
    folder: "embeddinggemma-2",
    name: "embeddinggemma-2-text-q8_0.gguf",
    size: 303_957_280,
    sha256: "111e84992a0406bacb70d11dddd8874001c783cc56b82c462ec82a2f5b8d08b1",
    licence: EMBED_LICENCE,
    urls: &["https://github.com/ScriptSage1/Juno/releases/download/models-embeddinggemma-2/embeddinggemma-2-text-q8_0.gguf"],
};

pub const EMBED_PICTURES: ModelFile = ModelFile {
    key: "embed-pictures",
    role: "pictures",
    label: "EmbeddingGemma 2, picture projector",
    folder: "embeddinggemma-2",
    name: "embeddinggemma-2-mmproj.gguf",
    size: 980_895_232,
    sha256: "74bf65c860d292a1eebafd7ca85b44532a2528f03017f9204fe1695916d2c66f",
    licence: EMBED_LICENCE,
    urls: &["https://github.com/ScriptSage1/Juno/releases/download/models-embeddinggemma-2/embeddinggemma-2-mmproj.gguf"],
};

pub const ANSWER: ModelFile = ModelFile {
    key: "answer",
    role: "answer",
    label: "gemma3:4b",
    folder: "gemma3-4b",
    name: "gemma3-4b-q4_k_m.gguf",
    size: 2_499_012_288,
    sha256: "f06e91e18fc74295d0c781bf91622508c75655e2c18ed869d52447ffe1e667e1",
    licence: "Gemma Terms of Use",
    urls: &[],
};

pub const FILES: [&ModelFile; 3] = [&EMBED_TEXT, &EMBED_PICTURES, &ANSWER];

/// The llama.cpp build Juno is tested with; its zip's hash is pinned here (models.BUILD).
pub struct Build {
    pub name: &'static str,
    pub label: &'static str,
    pub zip: &'static str,
    pub size: u64,
    /// bytes once unpacked: the server, its libraries and licence files
    pub unpacked: u64,
    pub sha256: &'static str,
    pub urls: &'static [&'static str],
}

pub const BUILD: Build = Build {
    name: "llama-b12318",
    label: "llama.cpp b12318 (Vulkan)",
    zip: "llama-b12318-bin-win-vulkan-x64.zip",
    size: 38_052_654,
    unpacked: 94_131_485,
    sha256: "bbf0403e8608f8638073842c71a6e8ddeed6bc8aa5d89e4d569994d57ddc8a10",
    // Windows only for now: the macOS build (a .tar.gz with Metal) comes with the Mac port
    urls: if cfg!(windows) { &["https://github.com/ggml-org/llama.cpp/releases/download/b12318/llama-b12318-bin-win-vulkan-x64.zip"] } else { &[] },
};

const SERVER: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
/// The key ``state`` and the UI use for the engine.
pub const ENGINE: &str = "engine";
/// What search by meaning needs; the first-run question offers these.
pub const FIRST_RUN: [&str; 2] = [ENGINE, "embed-text"];
/// Free disk space a download leaves on the drive, beyond the file itself.
pub const MARGIN: u64 = 200 << 20;
const BLOCK: usize = 1 << 20;
const TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq)]
pub enum DownloadError {
    Failed(String),
    /// Stopped through ``cancel``; the part file is kept and the next download continues from it.
    Cancelled,
}

impl std::fmt::Display for DownloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DownloadError::Failed(m) => f.write_str(m),
            DownloadError::Cancelled => f.write_str("Download stopped; it continues from here next time"),
        }
    }
}

impl std::error::Error for DownloadError {}

fn failed(message: impl Into<String>) -> DownloadError {
    DownloadError::Failed(message.into())
}

pub fn file(key: &str) -> Option<&'static ModelFile> {
    FILES.into_iter().find(|f| f.key == key)
}

pub fn own_path(home: &Path, file: &ModelFile) -> PathBuf {
    home.join("models").join(file.folder).join(file.name)
}

/// Where a found file is: 'juno' (Juno's own copy), 'included' (it came with Juno), 'external' (JUNO_MODELS_DIR, or a
/// development override), 'ollama' (Ollama's).
pub fn source(home: &Path, path: &Path) -> &'static str {
    if path.starts_with(home.join("models")) {
        return "juno";
    }
    if path.starts_with(runtime::install_dir().join("models")) {
        return "included";
    }
    let dev = ["JUNO_MODELS_DIR", "JUNO_EMBED_MODEL", "JUNO_PICTURE_MODEL", "JUNO_ANSWER_MODEL"];
    if dev.iter().filter_map(std::env::var_os).any(|v| path.starts_with(PathBuf::from(v))) {
        return "external";
    }
    "ollama"
}

fn find(home: &Path, file: &ModelFile) -> Option<PathBuf> {
    match file.key {
        "embed-text" => runtime::find_model(home),
        "embed-pictures" => runtime::find_picture_model(home),
        _ => runtime::find_answer_model(home),
    }
}

/// Where a file is, for Settings (models.state).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct State {
    pub key: String,
    pub label: String,
    pub size: u64,
    /// 'juno', 'ollama', 'external', 'included' or 'missing'
    pub r#where: String,
    pub path: Option<String>,
    /// bytes of an unfinished download (0 when none)
    pub part: u64,
    /// whether Juno has an address (and a pinned checksum)
    pub downloadable: bool,
}

fn part_of(target: &Path) -> PathBuf {
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    target.with_file_name(name)
}

fn size_on_disk(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

/// Where the downloaded engine goes: JUNO_HOME\runtime\llama-<build>.
pub fn engine_dir(home: &Path) -> PathBuf {
    home.join("runtime").join(BUILD.name)
}

fn engine_zip(home: &Path) -> PathBuf {
    home.join("runtime").join(BUILD.zip)
}

pub fn state(home: &Path, key: &str) -> Option<State> {
    if key == ENGINE {
        let found = runtime::program_dir(home);
        let r#where = match &found {
            None => "missing",
            Some(dir) if *dir == engine_dir(home) => "juno",
            Some(dir) if std::env::var_os("JUNO_LLAMA_DIR").is_some_and(|v| PathBuf::from(v) == *dir) => "external",
            Some(_) => "included",
        };
        return Some(State {
            key: key.into(),
            label: BUILD.label.into(),
            size: BUILD.size,
            r#where: r#where.into(),
            path: found.map(|p| p.to_string_lossy().into_owned()),
            part: size_on_disk(&part_of(&engine_zip(home))),
            downloadable: !BUILD.urls.is_empty() && !BUILD.sha256.is_empty(),
        });
    }
    let file = file(key)?;
    let found = find(home, file);
    Some(State {
        key: key.into(),
        label: file.label.into(),
        size: file.size,
        r#where: found.as_deref().map(|p| source(home, p)).unwrap_or("missing").into(),
        path: found.map(|p| p.to_string_lossy().into_owned()),
        part: size_on_disk(&part_of(&own_path(home, file))),
        downloadable: !file.urls.is_empty() && !file.sha256.is_empty(),
    })
}

/// The keys of FIRST_RUN that are missing and can be downloaded (the first-run question offers these).
pub fn first_run_needs(home: &Path) -> Vec<&'static str> {
    FIRST_RUN.into_iter().filter(|key| state(home, key).is_some_and(|s| s.r#where == "missing" && s.downloadable)).collect()
}

pub fn size_of(key: &str) -> u64 {
    if key == ENGINE { BUILD.size } else { file(key).map(|f| f.size).unwrap_or(0) }
}

// ------------------------------------------------------------------ downloads

fn allowed(url: &str) -> bool {
    url.starts_with("https://") || url.starts_with("http://127.0.0.1:") || url.starts_with("http://127.0.0.1/")
}

/// Free bytes on the drive that holds ``path`` (its nearest existing folder).
pub fn free_bytes(path: &Path) -> u64 {
    let mut path = path.to_path_buf();
    while !path.exists() {
        match path.parent() {
            Some(parent) if parent != path => path = parent.to_path_buf(),
            _ => break,
        }
    }
    free_space_at(&path)
}

#[cfg(windows)]
fn free_space_at(path: &Path) -> u64 {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut free: u64 = 0;
    let ok = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut())
    };
    if ok == 0 { u64::MAX } else { free }
}

#[cfg(not(windows))]
fn free_space_at(_path: &Path) -> u64 {
    u64::MAX
}

/// '1,234 MB' (Python's f'{size / 1e6:,.0f} MB').
pub fn mb(size: u64) -> String {
    let digits = format!("{:.0}", size as f64 / 1e6);
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    format!("{out} MB")
}

fn check_space(target: &Path, needed: u64) -> Result<(), DownloadError> {
    let free = free_bytes(target.parent().unwrap_or(target));
    if free < needed + MARGIN {
        return Err(failed(format!(
            "Not enough free disk space: the download needs {} (including {} to spare) and the drive has {}",
            mb(needed + MARGIN),
            mb(MARGIN),
            mb(free)
        )));
    }
    Ok(())
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(TIMEOUT))
        .timeout_recv_response(Some(TIMEOUT))
        .tls_config(crate::providers::tls())
        .build()
        .into()
}

/// Why one address failed: an HTTP status, or anything else (the next address is tried either way).
enum GetError {
    Status(u16),
    Other(String),
    Stop(DownloadError),
}

/// Fetches ``url`` into ``part``, continuing from the bytes already there; returns when the part file is complete.
fn get(url: &str, part: &Path, size: u64, progress: &mut dyn FnMut(u64, u64), cancel: &AtomicBool) -> Result<(), GetError> {
    let mut done = size_on_disk(part);
    if done >= size {
        return Ok(());
    }
    let mut request = agent().get(url).header("User-Agent", "Juno");
    if done > 0 {
        request = request.header("Range", &format!("bytes={done}-"));
    }
    let response = request.call().map_err(|e| GetError::Other(e.to_string()))?;
    use ureq::ResponseExt;
    let final_url = response.get_uri().to_string();
    if !allowed(&final_url) {
        return Err(GetError::Stop(failed(format!("The address led to {final_url}, which is not https"))));
    }
    let status = response.status().as_u16();
    if status >= 400 {
        return Err(GetError::Status(status));
    }
    let append = if done > 0 && status == 206 {
        let range = response.headers().get("Content-Range").and_then(|v| v.to_str().ok()).unwrap_or("");
        let first = range.replace("bytes ", "");
        if first.split('-').next().unwrap_or("").trim() != done.to_string() {
            return Err(GetError::Other("The server sent the wrong part of the file".into()));
        }
        true
    } else {
        done = 0; // a plain 200: the server does not continue downloads, so start again
        false
    };
    let mut out = OpenOptions::new().create(true).write(true).append(append).truncate(!append).open(part).map_err(|e| GetError::Other(e.to_string()))?;
    let mut reader = response.into_body().into_reader();
    let mut block = vec![0u8; BLOCK];
    progress(done, size);
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(GetError::Stop(DownloadError::Cancelled));
        }
        let n = reader.read(&mut block).map_err(|e| GetError::Other(e.to_string()))?;
        if n == 0 {
            break;
        }
        let take = n.min((size - done) as usize);
        out.write_all(&block[..take]).map_err(|e| GetError::Other(e.to_string()))?;
        done += take as u64;
        if done >= size {
            break;
        }
        progress(done, size);
    }
    if done < size {
        return Err(GetError::Other(format!("The connection ended after {} of {}", mb(done), mb(size))));
    }
    progress(done, size);
    Ok(())
}

fn sha256_of(path: &Path) -> Option<String> {
    use sha2::Digest;
    let mut handle = File::open(path).ok()?;
    let mut digest = sha2::Sha256::new();
    let mut block = vec![0u8; 4 << 20];
    loop {
        match handle.read(&mut block) {
            Ok(0) => break,
            Ok(n) => digest.update(&block[..n]),
            Err(_) => return None,
        }
    }
    Some(digest.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Downloads one file into ``target`` (see the module notes). ``extra``: more disk space needed afterwards (unpacking).
#[allow(clippy::too_many_arguments)]
pub fn fetch(
    label: &str,
    urls: &[&str],
    size: u64,
    sha256: &str,
    target: &Path,
    progress: &mut dyn FnMut(u64, u64),
    cancel: &AtomicBool,
    extra: u64,
) -> Result<PathBuf, DownloadError> {
    if sha256.is_empty() {
        return Err(failed(format!("{label} has no pinned checksum, so Juno does not download it")));
    }
    if urls.is_empty() {
        return Err(failed(format!("{label} has no download address")));
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| failed(e.to_string()))?;
    }
    let part = part_of(target);
    let mut done = size_on_disk(&part);
    if done > size {
        let _ = std::fs::remove_file(&part);
        done = 0;
    }
    check_space(target, size - done + extra)?;
    let mut errors = vec![];
    let mut fetched = false;
    for url in urls {
        if !allowed(url) {
            errors.push(format!("{url} is not an https address"));
            continue;
        }
        match get(url, &part, size, progress, cancel) {
            Ok(()) => {
                fetched = true;
                break;
            }
            Err(GetError::Stop(DownloadError::Cancelled)) => return Err(DownloadError::Cancelled),
            Err(GetError::Status(code)) => errors.push(format!("HTTP {code} from {url}")),
            Err(GetError::Other(error)) | Err(GetError::Stop(DownloadError::Failed(error))) => errors.push(format!("{url}: {error}")),
        }
    }
    if !fetched {
        return Err(failed(format!("Could not download {label}: {}", errors.join("; "))));
    }
    if sha256_of(&part).as_deref() != Some(sha256) {
        let _ = std::fs::remove_file(&part);
        return Err(failed(format!("{label} did not match its checksum, so it was deleted. Try again later.")));
    }
    std::fs::rename(&part, target).map_err(|e| failed(e.to_string()))?;
    Ok(target.to_path_buf())
}

/// Downloads model file ``key`` into JUNO_HOME\models\<folder>\<name>; returns its path.
pub fn download(home: &Path, key: &str, progress: &mut dyn FnMut(u64, u64), cancel: &AtomicBool) -> Result<PathBuf, DownloadError> {
    let file = file(key).ok_or_else(|| failed(format!("Unknown model file: {key}")))?;
    download_file(home, file, progress, cancel)
}

pub fn download_file(home: &Path, file: &ModelFile, progress: &mut dyn FnMut(u64, u64), cancel: &AtomicBool) -> Result<PathBuf, DownloadError> {
    let target = own_path(home, file);
    if size_on_disk(&target) == file.size {
        return Ok(target);
    }
    fetch(file.label, file.urls, file.size, file.sha256, &target, progress, cancel, 0)
}

fn users(file: &ModelFile) -> &'static [&'static str] {
    match file.role {
        "embed" => &["search", "index"],
        "pictures" => &["index"],
        _ => &["answer"],
    }
}

fn in_use(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::PermissionDenied || matches!(error.raw_os_error(), Some(32 | 33))
}

fn remove_if_there(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

/// Deletes Juno's own copy of ``key`` (and its part file), after stopping this process's servers that use it. A copy
/// found elsewhere (the one that came with Juno, Ollama's, JUNO_MODELS_DIR's) is never touched. Returns whether a file
/// was deleted.
pub fn remove(home: &Path, key: &str, runtime: Option<&Runtime>) -> Result<bool, DownloadError> {
    let file = file(key).ok_or_else(|| failed(format!("Unknown model file: {key}")))?;
    let own = own_path(home, file);
    if !own.exists() && !part_of(&own).exists() {
        return Ok(false);
    }
    if let Some(runtime) = runtime {
        for role in users(file) {
            runtime.stop(role);
        }
    }
    remove_if_there(&own).and_then(|_| remove_if_there(&part_of(&own))).map_err(|e| {
        if in_use(&e) {
            failed(format!("{} is in use by another Juno program (for example the one AI tools use); close it and try again", file.label))
        } else {
            failed(e.to_string())
        }
    })?;
    Ok(true)
}

// ------------------------------------------------------------------ the engine

/// Which files of the release zip Juno keeps: the server, its libraries and the licence files.
fn kept(name: &str) -> bool {
    let base = name.replace('\\', "/").rsplit('/').next().unwrap_or("").to_lowercase();
    base == "llama-server.exe"
        || base == SERVER
        || base.ends_with(".dll")
        || base.ends_with(".dylib")
        || ["license", "licence", "copying"].iter().any(|p| base.starts_with(p))
}

/// Unpacks the kept files of ``archive`` into ``final``: into a temporary folder first, then renamed into place. A path
/// that would leave the folder refuses the whole zip.
pub fn unpack_engine(archive: &Path, target: &Path) -> Result<PathBuf, DownloadError> {
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    let temp = target.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp);
    std::fs::create_dir_all(&temp).map_err(|e| failed(e.to_string()))?;
    let result = (|| {
        let bad = |e: zip::result::ZipError| failed(format!("The engine download is not a valid zip: {e}"));
        let mut bundle = zip::ZipArchive::new(File::open(archive).map_err(|e| failed(e.to_string()))?).map_err(bad)?;
        let mut members = vec![];
        for i in 0..bundle.len() {
            let member = bundle.by_index(i).map_err(bad)?;
            let raw = member.name().map_err(bad)?.to_string();
            if member.is_dir() || !kept(&raw) {
                continue;
            }
            let path = raw.replace('\\', "/");
            let safe = !path.starts_with('/')
                && !path.contains(':')
                && Path::new(&path).components().all(|c| matches!(c, Component::Normal(_)))
                && !path.is_empty();
            if !safe {
                return Err(failed(format!("The engine download holds an unsafe path ({raw}); nothing was unpacked")));
            }
            members.push((i, path));
        }
        for (i, path) in members {
            let mut member = bundle.by_index(i).map_err(bad)?;
            let out = temp.join(&path);
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(|e| failed(e.to_string()))?;
            }
            let mut file = File::create(&out).map_err(|e| failed(e.to_string()))?;
            std::io::copy(&mut member, &mut file).map_err(|e| failed(e.to_string()))?;
        }
        if !temp.join("llama-server.exe").is_file() {
            return Err(failed("The engine download has no llama-server.exe"));
        }
        if target.exists() {
            std::fs::remove_dir_all(target).map_err(|e| failed(e.to_string()))?;
        }
        std::fs::rename(&temp, target).map_err(|e| failed(e.to_string()))?;
        Ok(target.to_path_buf())
    })();
    let _ = std::fs::remove_dir_all(&temp);
    result
}

/// Downloads the pinned llama.cpp build and unpacks llama-server.exe, its libraries and licence files into
/// JUNO_HOME\runtime\llama-<build>; returns that folder.
pub fn download_engine(home: &Path, progress: &mut dyn FnMut(u64, u64), cancel: &AtomicBool) -> Result<PathBuf, DownloadError> {
    download_build(home, &BUILD, progress, cancel)
}

pub fn download_build(home: &Path, build: &Build, progress: &mut dyn FnMut(u64, u64), cancel: &AtomicBool) -> Result<PathBuf, DownloadError> {
    let target = home.join("runtime").join(build.name);
    if target.join(SERVER).is_file() {
        return Ok(target);
    }
    let archive = home.join("runtime").join(build.zip);
    if !archive.exists() {
        fetch(build.label, build.urls, build.size, build.sha256, &archive, progress, cancel, build.unpacked)?;
    }
    unpack_engine(&archive, &target)?;
    let _ = std::fs::remove_file(&archive);
    Ok(target)
}

/// Deletes the downloaded engine (never one that came with Juno or JUNO_LLAMA_DIR), after stopping this process's
/// servers. Returns whether anything was deleted.
pub fn remove_engine(home: &Path, runtime: Option<&Runtime>) -> Result<bool, DownloadError> {
    let (target, part) = (engine_dir(home), part_of(&engine_zip(home)));
    if !target.exists() && !part.exists() {
        return Ok(false);
    }
    if let Some(runtime) = runtime {
        runtime.stop_all();
    }
    let removed = remove_if_there(&part).and_then(|_| if target.exists() { std::fs::remove_dir_all(&target) } else { Ok(()) });
    removed.map_err(|e| {
        if in_use(&e) {
            failed("The engine is in use by another Juno program (for example the one AI tools use); close it and try again")
        } else {
            failed(e.to_string())
        }
    })?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// A small HTTP server on 127.0.0.1 with Range support (no internet), as tests/test_downloads.py has.
    struct Server {
        port: u16,
        seen: Arc<Mutex<Vec<(String, Option<String>)>>>,
    }

    fn serve(files: HashMap<String, Vec<u8>>, ranges: bool) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen: Arc<Mutex<Vec<(String, Option<String>)>>> = Default::default();
        let log = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap_or(0);
                let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut range = None;
                loop {
                    let mut header = String::new();
                    if reader.read_line(&mut header).unwrap_or(0) == 0 || header.trim().is_empty() {
                        break;
                    }
                    if let Some(value) = header.strip_prefix("Range:").or_else(|| header.strip_prefix("range:")) {
                        range = Some(value.trim().to_string());
                    }
                }
                log.lock().unwrap().push((path.clone(), range.clone()));
                let mut out = stream;
                let Some(data) = files.get(&path) else {
                    let _ = out.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                };
                let (head, body) = match range.filter(|_| ranges) {
                    Some(r) => {
                        let start: usize = r.trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap();
                        let head = format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\n", data.len() - 1, data.len());
                        (head, &data[start..])
                    }
                    None => ("HTTP/1.1 200 OK\r\n".to_string(), &data[..]),
                };
                let _ = out.write_all(format!("{head}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes());
                let _ = out.write_all(body);
            }
        });
        Server { port, seen }
    }

    impl Server {
        fn url(&self, path: &str) -> String {
            format!("http://127.0.0.1:{}{path}", self.port)
        }
    }

    fn leak(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }

    fn sha(data: &[u8]) -> String {
        use sha2::Digest;
        sha2::Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
    }

    fn fake(content: &[u8], urls: Vec<String>, sha256: Option<&str>) -> ModelFile {
        let urls: Vec<&'static str> = urls.into_iter().map(leak).collect();
        ModelFile {
            key: "embed-text",
            role: "embed",
            label: "Fake embed-text",
            folder: "fake-model",
            name: "embed-text.gguf",
            size: content.len() as u64,
            sha256: leak(sha256.map(String::from).unwrap_or_else(|| sha(content))),
            licence: "none",
            urls: Box::leak(urls.into_boxed_slice()),
        }
    }

    fn content() -> Vec<u8> {
        (0..3 * BLOCK + 12345).map(|i| (i * 7 % 251) as u8).collect()
    }

    fn home() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("juno-models-test-{}-{}", std::process::id(), rand_suffix()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn rand_suffix() -> u64 {
        let mut bytes = [0u8; 8];
        getrandom::fill(&mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }

    #[test]
    fn full_download_is_checked_and_put_in_place() {
        let data = content();
        let server = serve(HashMap::from([("/text.gguf".to_string(), data.clone())]), true);
        let (home, file) = (home(), fake(&data, vec![server.url("/text.gguf")], None));
        let mut seen = vec![];
        let path = download_file(&home, &file, &mut |d, t| seen.push((d, t)), &AtomicBool::new(false)).unwrap();
        assert_eq!(path, own_path(&home, &file));
        assert_eq!(std::fs::read(&path).unwrap(), data);
        assert!(!part_of(&path).exists());
        assert_eq!(*seen.last().unwrap(), (data.len() as u64, data.len() as u64));
    }

    #[test]
    fn cancel_keeps_the_part_file_and_the_next_download_resumes() {
        let data = content();
        let server = serve(HashMap::from([("/text.gguf".to_string(), data.clone())]), true);
        let (home, file) = (home(), fake(&data, vec![server.url("/text.gguf")], None));
        let cancel = AtomicBool::new(false);
        let error = download_file(&home, &file, &mut |d, _| if d >= BLOCK as u64 { cancel.store(true, Ordering::Relaxed) }, &cancel);
        assert_eq!(error, Err(DownloadError::Cancelled));
        let kept = size_on_disk(&part_of(&own_path(&home, &file)));
        assert!(kept > 0 && kept < data.len() as u64);
        assert!(!own_path(&home, &file).exists());
        let path = download_file(&home, &file, &mut |_, _| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(server.seen.lock().unwrap().last().unwrap().1, Some(format!("bytes={kept}-")));
        assert_eq!(std::fs::read(path).unwrap(), data);
    }

    #[test]
    fn a_server_without_range_starts_again() {
        let data = content();
        let server = serve(HashMap::from([("/text.gguf".to_string(), data.clone())]), false);
        let (home, file) = (home(), fake(&data, vec![server.url("/text.gguf")], None));
        let part = part_of(&own_path(&home, &file));
        std::fs::create_dir_all(part.parent().unwrap()).unwrap();
        std::fs::write(&part, b"junk".repeat(100)).unwrap();
        let path = download_file(&home, &file, &mut |_, _| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), data);
    }

    #[test]
    fn a_hash_mismatch_deletes_the_part_file() {
        let data = content();
        let server = serve(HashMap::from([("/text.gguf".to_string(), data.clone())]), true);
        let zeros = "0".repeat(64);
        let (home, file) = (home(), fake(&data, vec![server.url("/text.gguf")], Some(&zeros)));
        let error = download_file(&home, &file, &mut |_, _| {}, &AtomicBool::new(false)).unwrap_err();
        assert!(error.to_string().contains("checksum"), "{error}");
        assert!(!own_path(&home, &file).exists() && !part_of(&own_path(&home, &file)).exists());
    }

    #[test]
    fn the_next_address_is_tried_and_http_is_never_used() {
        let data = content();
        let server = serve(HashMap::from([("/text.gguf".to_string(), data.clone())]), true);
        let urls = vec!["http://example.com/text.gguf".to_string(), server.url("/missing.gguf"), server.url("/text.gguf")];
        let (home, file) = (home(), fake(&data, urls, None));
        let path = download_file(&home, &file, &mut |_, _| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), data);
        let paths: Vec<String> = server.seen.lock().unwrap().iter().map(|(p, _)| p.clone()).collect();
        assert_eq!(paths, ["/missing.gguf", "/text.gguf"]);
    }

    #[test]
    fn every_address_failing_says_so() {
        let data = content();
        let server = serve(HashMap::new(), true);
        let (home, file) = (home(), fake(&data, vec![server.url("/missing.gguf")], None));
        let error = download_file(&home, &file, &mut |_, _| {}, &AtomicBool::new(false)).unwrap_err().to_string();
        assert!(error.starts_with("Could not download Fake embed-text: HTTP 404 from http://127.0.0.1:"), "{error}");
    }

    #[test]
    fn the_answer_model_has_no_address() {
        let home = home();
        assert!(!state(&home, "answer").unwrap().downloadable);
        let error = download(&home, "answer", &mut |_, _| {}, &AtomicBool::new(false)).unwrap_err().to_string();
        assert_eq!(error, "gemma3:4b has no download address");
    }

    fn engine_zip(extra: &[&str]) -> Vec<u8> {
        let mut buffer = std::io::Cursor::new(vec![]);
        let mut bundle = zip::ZipWriter::new(&mut buffer);
        for name in ["llama-server.exe", "ggml.dll", "LICENSE-curl", "llama-bench.exe", "README.md"].iter().chain(extra) {
            bundle.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            bundle.write_all(format!("fake {name}").as_bytes()).unwrap();
        }
        bundle.finish().unwrap();
        buffer.into_inner()
    }

    #[test]
    fn the_engine_keeps_only_the_server_libraries_and_licences() {
        let data = engine_zip(&[]);
        let server = serve(HashMap::from([("/engine.zip".to_string(), data.clone())]), true);
        let urls: &'static [&'static str] = Box::leak(vec![leak(server.url("/engine.zip"))].into_boxed_slice());
        let build = Build { size: data.len() as u64, unpacked: 1000, sha256: leak(sha(&data)), urls, ..BUILD };
        let home = home();
        let folder = download_build(&home, &build, &mut |_, _| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(folder, home.join("runtime").join(BUILD.name));
        let mut names: Vec<String> = std::fs::read_dir(&folder).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        assert_eq!(names, ["LICENSE-curl", "ggml.dll", "llama-server.exe"]);
        let left: Vec<String> = std::fs::read_dir(home.join("runtime")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, [BUILD.name]); // no zip, no temporary folder
        assert!(remove_engine(&home, None).unwrap());
        assert!(!folder.exists());
    }

    #[test]
    fn a_path_leaving_the_folder_refuses_the_zip() {
        let root = home();
        for bad in ["../evil.dll", "sub/../../evil.dll", "C:/evil.dll", "/evil.dll"] {
            let archive = root.join("bad.zip");
            std::fs::write(&archive, engine_zip(&[bad])).unwrap();
            let target = root.join("unpacked").join("llama");
            std::fs::create_dir_all(root.join("unpacked")).unwrap();
            let error = unpack_engine(&archive, &target).unwrap_err().to_string();
            assert!(error.contains("unsafe path"), "{bad}: {error}");
            assert!(!target.exists());
            assert_eq!(std::fs::read_dir(root.join("unpacked")).unwrap().count(), 0, "{bad}");
            assert!(!root.join("evil.dll").exists());
        }
    }

    #[test]
    fn no_pinned_hash_means_no_download() {
        let build = Build { sha256: "", urls: &["http://127.0.0.1:9/engine.zip"], ..BUILD };
        let error = download_build(&home(), &build, &mut |_, _| {}, &AtomicBool::new(false)).unwrap_err().to_string();
        assert!(error.contains("no pinned checksum"), "{error}");
    }

    #[test]
    fn the_real_files_are_pinned() {
        assert_eq!(BUILD.sha256.len(), 64);
        assert!(BUILD.urls.iter().all(|u| u.starts_with("https://")));
        for file in FILES {
            assert_eq!(file.sha256.len(), 64);
            assert!(file.urls.iter().all(|u| u.starts_with("https://")));
        }
        assert_eq!(mb(303_957_280), "304 MB");
        assert_eq!(mb(2_499_012_288), "2,499 MB");
        assert_eq!(mb(200 << 20), "210 MB");
    }
}
