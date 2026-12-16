//! The llama.cpp servers Juno owns: a port of juno/runtime.py for the two embedding roles.
//!
//!   search  the text model, 1 slot; on the CPU unless settings' search_on_gpu. Queries and small indexing jobs.
//!   index   the text model; on the GPU once the graphics check passed, else the CPU. Larger indexing jobs, and
//!           every picture (it then also loads the picture projector, if the memory budget allows).
//!
//!   answer  gemma3:4b for Ask Juno (text only): started on the first question, stopped keep_alive_minutes after the
//!           last answer. Device from settings' device; no vector check, but a failed GPU verdict is respected.
//!
//! Servers are shared with the Python app and every other Juno process exactly as Python shares them: the starter
//! writes JUNO_HOME\run\<role>.json once /health answers; anyone else checks that record's process and /health and
//! uses the server. A lock file per role lets one process start a server at a time (Windows releases it if its
//! holder dies), and a job object ends every server with the process that started it. The key travels in the
//! environment (LLAMA_API_KEY), never on the command line.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::settings::Settings;

pub const EMBED_DIM: usize = 768;
pub const BUILD: &str = "b12318";
const BUILD_NAME: &str = "llama-b12318";
const SERVER: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
pub const SMALL_JOB_CPU: (usize, usize) = (16, 4); // a small indexing job: at most this many passages, in batches this size,
pub const SMALL_JOB_GPU: (usize, usize) = (64, 16); // through the search server (on the CPU / on the GPU)
pub const LINGER_SECONDS: u64 = 60; // the index server waits this long for a new run before it exits
const START_WAIT: Duration = Duration::from_secs(90); // a start may take this long (model load; Vulkan's slow first use)
pub const FIRST_TIMEOUT: Duration = Duration::from_secs(60); // the first request after a start
pub const QUERY_TIMEOUT: Duration = Duration::from_secs(30);
pub const BATCH_TIMEOUT: Duration = Duration::from_secs(180);
const FAILURE_WINDOW: Duration = Duration::from_secs(600); // a second GPU failure within this moves the role to the CPU
const SEARCH_CPU_THREADS: usize = 4;
const GPU_MARGIN_MIB: u64 = 512;
const MIN_GPU_MIB: u64 = 1024;
const NEED_MIB: u64 = 512; // the text model, search or index (measured: 0.5 GB)
const NEED_PICTURES_MIB: u64 = 1640; // the index server with the picture projector (measured: 1.6 GB)
const GPU_CHECK_COSINE: f64 = 0.995;
const APP_OVERHEAD_MIB: u64 = 350;

/// The search model: EmbeddingGemma 2, text part (models.FILES['embed-text'] in Python).
pub struct ModelFile {
    pub folder: &'static str,
    pub name: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const EMBED_TEXT: ModelFile = ModelFile {
    folder: "embeddinggemma-2",
    name: "embeddinggemma-2-text-q8_0.gguf",
    size: 303_957_280,
    sha256: "111e84992a0406bacb70d11dddd8874001c783cc56b82c462ec82a2f5b8d08b1",
};

/// The search model's picture projector (models.FILES['embed-pictures']).
pub const EMBED_PICTURES: ModelFile = ModelFile {
    folder: "embeddinggemma-2",
    name: "embeddinggemma-2-mmproj.gguf",
    size: 980_895_232,
    sha256: "74bf65c860d292a1eebafd7ca85b44532a2528f03017f9204fe1695916d2c66f",
};

/// The answer model on this PC (models.FILES['answer']).
pub const ANSWER: ModelFile = ModelFile {
    folder: "gemma3-4b",
    name: "gemma3-4b-q4_k_m.gguf",
    size: 2_499_012_288,
    sha256: "f06e91e18fc74295d0c781bf91622508c75655e2c18ed869d52447ffe1e667e1",
};
const ANSWER_NEED_MIB: u64 = 3900; // gemma3:4b: at most 3.8 GB measured
pub const ANSWER_CONTEXT: i64 = 10240;

/// The reference vectors the graphics check compares with (shipped with the Python app; moves at switch-over).
const REFERENCE: &str = include_str!("../../../../juno/data/gpu_reference.json");

#[derive(Debug, Clone)]
pub enum ServerError {
    /// The server answered with an error status.
    Http { status: u16, detail: String },
    /// The server is not reachable (it stopped, or crashed).
    Gone(String),
    Other(String),
}

impl std::fmt::Display for ServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ServerError::Http { status, detail } => write!(f, "HTTP {status}: {}", detail.chars().take(300).collect::<String>()),
            ServerError::Gone(m) | ServerError::Other(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ServerError {}

fn other(message: impl Into<String>) -> ServerError {
    ServerError::Other(message.into())
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn folder(home: &Path, name: &str) -> PathBuf {
    let path = home.join(name);
    let _ = std::fs::create_dir_all(&path);
    path
}

pub(crate) fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

// ------------------------------------------------------------- where things are

/// The folder Juno runs from: the executable's (a build ships runtime\llama and models\ beside it).
fn install_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default()
}

/// JUNO_LLAMA_DIR (tests, development) → the install folder's runtime\llama → JUNO_HOME\runtime\llama-<build>.
pub fn program_dir(home: &Path) -> Option<PathBuf> {
    let candidates =
        [std::env::var_os("JUNO_LLAMA_DIR").map(PathBuf::from), Some(install_dir().join("runtime").join("llama")), Some(home.join("runtime").join(BUILD_NAME))];
    candidates.into_iter().flatten().find(|dir| dir.join(SERVER).is_file())
}

fn ollama_blob_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![];
    if let Some(models) = std::env::var_os("OLLAMA_MODELS") {
        dirs.push(PathBuf::from(models).join("blobs"));
    }
    let profile = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_default();
    dirs.push(profile.join(".ollama").join("models").join("blobs"));
    dirs
}

/// Whether ``path`` really is ``file``: hashed once, remembered by size and modification time in models\hashes.json
/// (the store the Python app keeps too).
fn verified(path: &Path, file: &ModelFile, home: &Path) -> bool {
    use sha2::Digest;
    let Ok(meta) = std::fs::metadata(path) else { return false };
    if meta.len() != file.size {
        return false;
    }
    let mtime_ns = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos() as i64).unwrap_or(0);
    let store = home.join("models").join("hashes.json");
    let mut known: Map<String, Value> =
        std::fs::read_to_string(&store).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let entry = path.to_string_lossy().into_owned();
    if let Some(seen) = known.get(&entry) {
        if seen["size"].as_u64() == Some(meta.len()) && seen["mtime_ns"].as_i64() == Some(mtime_ns) {
            return seen["sha256"].as_str() == Some(file.sha256);
        }
    }
    let Ok(mut handle) = File::open(path) else { return false };
    let mut digest = sha2::Sha256::new();
    let mut block = vec![0u8; 4 << 20];
    loop {
        match handle.read(&mut block) {
            Ok(0) => break,
            Ok(n) => digest.update(&block[..n]),
            Err(_) => return false,
        }
    }
    let hex: String = digest.finalize().iter().map(|b| format!("{b:02x}")).collect();
    known.insert(entry, json!({"size": meta.len(), "mtime_ns": mtime_ns, "sha256": hex}));
    let _ = std::fs::create_dir_all(store.parent().unwrap());
    let _ = write_json(&store, &Value::Object(known));
    hex == file.sha256
}

/// The search model's file: Juno's own copy, the one that came with Juno, JUNO_MODELS_DIR's, or Ollama's.
/// JUNO_EMBED_MODEL (development only) names a file that is used as it is.
pub fn find_model(home: &Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("JUNO_EMBED_MODEL").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(path);
    }
    find_file(home, &EMBED_TEXT)
}

/// The picture projector's file (JUNO_PICTURE_MODEL, development only, names one used as it is).
pub fn find_picture_model(home: &Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("JUNO_PICTURE_MODEL").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(path);
    }
    find_file(home, &EMBED_PICTURES)
}

/// The answer model's file (JUNO_ANSWER_MODEL, development only, names one used as it is).
pub fn find_answer_model(home: &Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("JUNO_ANSWER_MODEL").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(path);
    }
    find_file(home, &ANSWER)
}

fn find_file(home: &Path, file: &ModelFile) -> Option<PathBuf> {
    for path in [home.join("models").join(file.folder).join(file.name), install_dir().join("models").join(file.folder).join(file.name)] {
        if std::fs::metadata(&path).is_ok_and(|m| m.len() == file.size) {
            return Some(path);
        }
    }
    if let Some(dir) = std::env::var_os("JUNO_MODELS_DIR").map(PathBuf::from) {
        for candidate in [dir.join(file.name), dir.join(format!("sha256-{}", file.sha256))] {
            if verified(&candidate, file, home) {
                return Some(candidate);
            }
        }
    }
    ollama_blob_dirs().into_iter().map(|d| d.join(format!("sha256-{}", file.sha256))).find(|blob| verified(blob, file, home))
}

/// Why answers on this PC cannot run now, or None.
pub fn missing_answer(home: &Path) -> Option<String> {
    if program_dir(home).is_none() {
        return Some("The search engine (llama.cpp) is not installed".into());
    }
    if find_answer_model(home).is_none() {
        return Some("The answer model (gemma3:4b) is not downloaded".into());
    }
    None
}

/// Why search by what pictures show cannot run now, or None.
pub fn missing_pictures(home: &Path) -> Option<String> {
    if let Some(reason) = missing(home) {
        return Some(reason);
    }
    find_picture_model(home).is_none().then(|| "The picture part of the search model is not downloaded".into())
}

/// Why search by meaning cannot run now, or None.
pub fn missing(home: &Path) -> Option<String> {
    if program_dir(home).is_none() {
        return Some("The search engine (llama.cpp) is not installed".into());
    }
    if find_model(home).is_none() {
        return Some("The search model (EmbeddingGemma 2) is not downloaded".into());
    }
    None
}

fn command(home: &Path) -> Result<PathBuf, ServerError> {
    program_dir(home).map(|d| d.join(SERVER)).ok_or_else(|| other("The search engine (llama.cpp) is not installed"))
}

fn run_engine(home: &Path, args: &[&str]) -> Option<String> {
    let out = hidden(Command::new(command(home).ok()?).args(args).stdin(Stdio::null())).output().ok()?;
    Some(format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[derive(Debug, Clone)]
pub struct Device {
    pub id: String,
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

/// The engine's devices (``llama-server --list-devices``); empty: no usable graphics driver.
pub fn devices(home: &Path) -> Vec<Device> {
    static LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*(\S+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)\s*$").unwrap());
    let Some(text) = run_engine(home, &["--list-devices"]) else { return vec![] };
    text.lines()
        .filter_map(|line| {
            let m = LINE.captures(line)?;
            Some(Device { id: m[1].to_string(), name: m[2].to_string(), total_mib: m[3].parse().ok()?, free_mib: m[4].parse().ok()? })
        })
        .collect()
}

/// The engine's build ('b12318'), asked once per process.
fn engine_build(home: &Path) -> String {
    static CACHE: LazyLock<Mutex<HashMap<PathBuf, String>>> = LazyLock::new(Default::default);
    let key = command(home).unwrap_or_default();
    if let Some(found) = CACHE.lock().unwrap().get(&key) {
        return found.clone();
    }
    static BUILD_LINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"build (\w+)").unwrap());
    let found = match run_engine(home, &["--version"]).and_then(|t| BUILD_LINE.captures(&t).map(|m| m[1].to_string())) {
        Some(b) if b.chars().all(|c| c.is_ascii_digit()) => format!("b{b}"),
        Some(b) => b,
        None => "unknown".into(),
    };
    CACHE.lock().unwrap().insert(key, found.clone());
    found
}

/// The display driver's version for a device name, from the registry; '' when unknown.
fn driver_version(name: &str) -> String {
    #[cfg(windows)]
    {
        use winreg::{enums::HKEY_LOCAL_MACHINE, RegKey};
        let root = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";
        let Ok(display) = RegKey::predef(HKEY_LOCAL_MACHINE).open_subkey(root) else { return String::new() };
        let lowered = name.to_lowercase();
        for sub in display.enum_keys().take(64).flatten() {
            let Ok(key) = display.open_subkey(&sub) else { continue };
            let Ok(desc) = key.get_value::<String, _>("DriverDesc") else { continue };
            let desc = desc.to_lowercase();
            if !desc.is_empty() && (lowered.contains(&desc) || desc.contains(&lowered)) {
                if let Ok(version) = key.get_value::<String, _>("DriverVersion") {
                    return version;
                }
            }
        }
    }
    let _ = name;
    String::new()
}

// ------------------------------------------------------------- windows bits

#[cfg(windows)]
mod win {
    use std::sync::Mutex;
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE};
    use windows_sys::Win32::System::JobObjects::*;
    use windows_sys::Win32::System::Threading::*;

    struct Job(HANDLE);
    unsafe impl Send for Job {}
    static JOB: Mutex<Option<Job>> = Mutex::new(None);

    /// Puts ``process`` in this process's job object, which ends it when this process ends (KILL_ON_JOB_CLOSE).
    pub fn tie_to_owner(process: HANDLE) -> Result<(), String> {
        let mut job = JOB.lock().unwrap();
        if job.is_none() {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = !handle.is_null()
                    && SetInformationJobObject(
                        handle,
                        JobObjectExtendedLimitInformation,
                        &info as *const _ as *const _,
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    ) != 0;
                if !ok {
                    return Err(format!("Could not create a job object (error {})", std::io::Error::last_os_error()));
                }
                *job = Some(Job(handle)); // never closed: Windows closes it, and ends the servers, when this process ends
            }
        }
        if unsafe { AssignProcessToJobObject(job.as_ref().unwrap().0, process) } == 0 {
            return Err(format!("Could not tie the server to Juno ({})", std::io::Error::last_os_error()));
        }
        Ok(())
    }

    /// Creation time of a running process (FILETIME as one number, as Python records it), or None.
    pub fn process_created(pid: u32) -> Option<u64> {
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return None;
            }
            let mut code = 0u32;
            let mut times: [FILETIME; 4] = std::mem::zeroed();
            let alive = GetExitCodeProcess(handle, &mut code) != 0 && code == 259; // STILL_ACTIVE
            let got = alive && GetProcessTimes(handle, &mut times[0], &mut times[1], &mut times[2], &mut times[3]) != 0;
            CloseHandle(handle);
            got.then(|| (times[0].dwHighDateTime as u64) << 32 | times[0].dwLowDateTime as u64)
        }
    }

    pub fn total_memory_mib() -> Option<u64> {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        unsafe {
            let mut status: MEMORYSTATUSEX = std::mem::zeroed();
            status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            (GlobalMemoryStatusEx(&mut status) != 0).then(|| status.ullTotalPhys >> 20)
        }
    }
}

#[cfg(windows)]
pub use win::process_created;

#[cfg(not(windows))]
pub fn process_created(pid: u32) -> Option<u64> {
    Path::new(&format!("/proc/{pid}")).exists().then_some(0)
}

/// One starter per role across processes: the lock file Python's msvcrt.locking also takes.
struct RoleLock(File);

impl RoleLock {
    fn take(home: &Path, role: &str) -> Result<RoleLock, ServerError> {
        let path = folder(home, "run").join(format!("{role}.lock"));
        let file = std::fs::OpenOptions::new().append(true).create(true).read(true).open(&path).map_err(|e| other(e.to_string()))?;
        let deadline = Instant::now() + START_WAIT + Duration::from_secs(30);
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(RoleLock(file)),
                Err(_) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(50)),
                Err(_) => return Err(other(format!("Timed out waiting for another process to start the {role} server"))),
            }
        }
    }
}

impl Drop for RoleLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

// ------------------------------------------------------------------ records

pub fn record_path(home: &Path, role: &str) -> PathBuf {
    folder(home, "run").join(format!("{role}.json"))
}

pub fn read_record(home: &Path, role: &str) -> Option<Map<String, Value>> {
    std::fs::read_to_string(record_path(home, role)).ok().and_then(|t| serde_json::from_str(&t).ok())
}

fn write_json(path: &Path, data: &Value) -> std::io::Result<()> {
    let temp = path.with_extension(format!("{}.{:?}.tmp", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
    std::fs::write(&temp, serde_json::to_string_pretty(data).unwrap())?;
    std::fs::rename(&temp, path)
}

fn remove_record(home: &Path, role: &str, pid: u32) {
    if read_record(home, role).is_some_and(|r| r.get("pid").and_then(Value::as_u64) == Some(pid as u64)) {
        let _ = std::fs::remove_file(record_path(home, role));
    }
}

// --------------------------------------------------------------------- http

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder().http_status_as_error(false).max_idle_connections_per_host(4).build().into()
}

/// JSON request to a local server, with the key. Http for an error status, Gone when it is not reachable.
fn request(agent: &ureq::Agent, port: u16, method: &str, path: &str, payload: Option<&Value>, key: Option<&str>, timeout: Duration) -> Result<Value, ServerError> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let auth = key.map(|k| format!("Bearer {k}"));
    let result = if method == "GET" {
        let mut call = agent.get(&url).config().timeout_global(Some(timeout)).build();
        if let Some(auth) = &auth {
            call = call.header("Authorization", auth);
        }
        call.call()
    } else {
        let mut call = agent.post(&url).config().timeout_global(Some(timeout)).build();
        if let Some(auth) = &auth {
            call = call.header("Authorization", auth);
        }
        call.send_json(payload.cloned().unwrap_or(Value::Null))
    };
    let mut response = match result {
        Ok(response) => response,
        Err(ureq::Error::Timeout(_)) => return Err(other(format!("The search engine did not answer within {} s", timeout.as_secs()))),
        Err(error) => return Err(ServerError::Gone(format!("The search engine is not reachable ({error})"))),
    };
    let status = response.status().as_u16();
    let body = response.body_mut().with_config().limit(256 << 20).read_to_string().map_err(|e| ServerError::Gone(e.to_string()))?;
    if status != 200 {
        return Err(ServerError::Http { status, detail: body });
    }
    serde_json::from_str(&body).map_err(|_| other("The search engine sent an unreadable answer"))
}

fn read_marker(agent: &ureq::Agent, port: u16, key: &str) -> Option<String> {
    request(agent, port, "GET", "/props", None, Some(key), Duration::from_secs(10)).ok()?.get("media_marker")?.as_str().map(String::from)
}

fn health(agent: &ureq::Agent, port: u16, timeout: Duration) -> bool {
    request(agent, port, "GET", "/health", None, None, timeout).is_ok_and(|v| v["status"] == "ok")
}

fn free_port() -> Result<u16, ServerError> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| other(e.to_string()))?;
    Ok(listener.local_addr().map_err(|e| other(e.to_string()))?.port())
}

fn new_key() -> String {
    let mut bytes = [0u8; 24];
    let _ = getrandom::fill(&mut bytes);
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"; // token_urlsafe
    bytes.chunks(3).flat_map(|c| {
        let n = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
        (0..4).rev().map(move |i| ALPHABET[(n >> (6 * i) & 63) as usize] as char)
    }).collect()
}

// ------------------------------------------------------------------- server

/// One llama-server process started by this process (it ends with this process).
struct Server {
    role: String,
    home: PathBuf,
    child: Option<Child>,
    record: Map<String, Value>,
}

impl Server {
    fn start(role: &str, home: &Path, args: Vec<String>, device: &str, mmproj: bool) -> Result<Server, ServerError> {
        let log_path = folder(home, "logs").join(format!("llama-{role}.log"));
        let mut last = String::new();
        let probe = agent();
        for _ in 0..3 {
            // a port taken between choosing and binding: another port
            let (port, key) = (free_port()?, new_key());
            let log = File::create(&log_path).map_err(|e| other(e.to_string()))?;
            let started = Instant::now();
            let mut command = Command::new(command(home)?);
            command
                .args(&args)
                .args(["--host", "127.0.0.1", "--port", &port.to_string()])
                .env("LLAMA_API_KEY", &key)
                .stdin(Stdio::null())
                .stdout(log.try_clone().map_err(|e| other(e.to_string()))?)
                .stderr(log);
            let mut child = hidden(&mut command).spawn().map_err(|e| other(format!("Could not start the search engine: {e}")))?;
            #[cfg(windows)]
            {
                use std::os::windows::io::AsRawHandle;
                if let Err(error) = win::tie_to_owner(child.as_raw_handle() as _) {
                    let _ = child.kill();
                    return Err(other(error));
                }
            }
            let mut alive = true;
            while started.elapsed() < START_WAIT {
                if child.try_wait().ok().flatten().is_some() {
                    alive = false;
                    break;
                }
                if health(&probe, port, Duration::from_secs(1)) {
                    let pid = child.id();
                    // the picture marker (random per start) goes in front of every picture
                    let marker = if mmproj { read_marker(&probe, port, &key) } else { None };
                    let record = json!({
                        "role": role, "pid": pid, "created": process_created(pid), "port": port, "key": key, "build": BUILD,
                        "model_hash": if role == "answer" { ANSWER.sha256 } else { EMBED_TEXT.sha256 }, "device": device, "mmproj": mmproj, "marker": marker,
                        "owner": std::process::id(), "started_at": now(),
                        "start_seconds": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                    });
                    let _ = write_json(&record_path(home, role), &record);
                    return Ok(Server { role: role.into(), home: home.into(), child: Some(child), record: record.as_object().unwrap().clone() });
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = child.kill();
            let _ = child.wait();
            last = std::fs::read_to_string(&log_path).unwrap_or_default();
            last = last.chars().rev().take(2000).collect::<Vec<_>>().into_iter().rev().collect();
            if alive {
                return Err(other(format!("The {role} server did not start within {} s", START_WAIT.as_secs())));
            }
            let lowered = last.to_lowercase();
            if !lowered.contains("bind") && !lowered.contains("address") {
                break;
            }
        }
        let tail: String = last.trim().chars().rev().take(300).collect::<Vec<_>>().into_iter().rev().collect();
        Err(other(format!("The {role} server stopped while starting: {}", if tail.is_empty() { "no output" } else { &tail })))
    }

    fn alive(&mut self) -> bool {
        self.child.as_mut().is_some_and(|c| c.try_wait().ok().flatten().is_none())
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let pid = child.id();
            let _ = child.kill(); // Python terminates (the same TerminateProcess on Windows)
            let _ = child.wait();
            remove_record(&self.home, &self.role, pid);
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}

// ------------------------------------------------------------------- client

/// A live server of one role: this process's own, or another process's found through its record.
pub struct Client {
    pub role: String,
    pub port: u16,
    key: String,
    pub pid: u32,
    pub device: String,
    /// whether the server has the picture projector
    pub mmproj: bool,
    marker: Mutex<Option<String>>,
    server: Mutex<Option<Server>>,
    fresh: std::sync::atomic::AtomicBool,
    agent: ureq::Agent,
}

impl Client {
    fn from_record(role: &str, record: &Map<String, Value>, server: Option<Server>) -> Client {
        Client {
            role: role.into(),
            port: record.get("port").and_then(Value::as_u64).unwrap_or(0) as u16,
            key: record.get("key").and_then(Value::as_str).unwrap_or("").into(),
            pid: record.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32,
            device: record.get("device").and_then(Value::as_str).unwrap_or("cpu").into(),
            mmproj: record.get("mmproj").and_then(Value::as_bool).unwrap_or(false),
            marker: Mutex::new(record.get("marker").and_then(Value::as_str).map(String::from)),
            server: Mutex::new(server),
            fresh: true.into(),
            agent: agent(),
        }
    }

    /// http://127.0.0.1:<port>
    pub fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// The server's key (sent as a bearer token).
    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn started_here(&self) -> bool {
        self.server.lock().unwrap().is_some()
    }

    /// The marker a picture request puts in front of each picture.
    pub fn marker(&self) -> Option<String> {
        self.marker.lock().unwrap().clone()
    }

    /// Reads the picture marker again (after an HTTP 400 for a picture request) and keeps it in this process's record.
    pub fn refresh_marker(&self) -> Option<String> {
        let marker = read_marker(&self.agent, self.port, &self.key);
        *self.marker.lock().unwrap() = marker.clone();
        if let Some(server) = self.server.lock().unwrap().as_mut() {
            server.record.insert("marker".into(), marker.clone().map(Value::String).unwrap_or(Value::Null));
            let _ = write_json(&record_path(&server.home, &server.role), &Value::Object(server.record.clone()));
        }
        marker
    }

    fn usable_for(&self, pictures: bool) -> bool {
        if pictures && !self.mmproj {
            return false;
        }
        self.usable()
    }

    fn usable(&self) -> bool {
        match self.server.lock().unwrap().as_mut() {
            Some(server) => server.alive(),
            None => true,
        }
    }

    pub fn post(&self, path: &str, payload: &Value, timeout: Duration) -> Result<Value, ServerError> {
        if !self.usable() {
            return Err(ServerError::Gone(format!("The {} server has stopped", self.role)));
        }
        use std::sync::atomic::Ordering;
        let timeout = if self.fresh.load(Ordering::Relaxed) { timeout.max(FIRST_TIMEOUT) } else { timeout };
        let result = request(&self.agent, self.port, "POST", path, Some(payload), Some(&self.key), timeout)?;
        self.fresh.store(false, Ordering::Relaxed);
        Ok(result)
    }

    fn stop(&self) {
        if let Some(mut server) = self.server.lock().unwrap().take() {
            server.stop();
        }
    }
}

/// The record of a live server of ``role`` (its process is the one recorded, and /health answers), or None.
fn live_record(home: &Path, role: &str) -> Option<Map<String, Value>> {
    let record = read_record(home, role)?;
    let port = record.get("port").and_then(Value::as_u64)? as u16;
    let pid = record.get("pid").and_then(Value::as_u64)? as u32;
    let created = process_created(pid)?;
    if record.get("created").and_then(Value::as_u64).is_some_and(|c| c != created) {
        return None; // the process id was reused
    }
    health(&agent(), port, Duration::from_secs(2)).then_some(record)
}

// ------------------------------------------------------------- the runtime

/// The servers of one data folder, as this process sees them.
pub struct Runtime {
    home: PathBuf,
    search_on_gpu: bool,
    embed_device: String,
    answer_device: String,
    answer_context: i64,
    keep_alive_seconds: u64,
    index_threads: usize,
    memory_limit_percent: Option<u64>,
    clients: Mutex<HashMap<String, Arc<Client>>>,
    failures: Mutex<HashMap<String, Vec<Instant>>>,
    forced_cpu: Mutex<Vec<String>>,
    linger: Mutex<HashMap<String, u64>>, // role → generation of the pending linger (a newer use cancels it)
    role_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    status: Mutex<Option<Box<dyn Fn(Option<&str>) + Send + Sync>>>,
}

impl Runtime {
    pub fn new(settings: &Settings) -> Arc<Runtime> {
        Arc::new(Runtime {
            home: settings.home.clone(),
            search_on_gpu: settings.search_on_gpu,
            embed_device: settings.embed_device.clone(),
            answer_device: settings.device.clone(),
            answer_context: settings.answer_context.clamp(2048, 131072),
            keep_alive_seconds: settings.keep_alive_minutes.clamp(5, 24 * 60) * 60,
            index_threads: settings.index_threads,
            memory_limit_percent: settings.memory_limit_percent,
            clients: Default::default(),
            failures: Default::default(),
            forced_cpu: Default::default(),
            linger: Default::default(),
            role_locks: Default::default(),
            status: Mutex::new(None),
        })
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    /// The app's status line: called with a short text while something slow runs, then with None.
    pub fn set_status_hook(&self, hook: impl Fn(Option<&str>) + Send + Sync + 'static) {
        *self.status.lock().unwrap() = Some(Box::new(hook));
    }

    fn report(&self, text: Option<&str>) {
        if let Some(hook) = self.status.lock().unwrap().as_ref() {
            hook(text);
        }
    }

    fn role_lock(&self, role: &str) -> Arc<Mutex<()>> {
        self.role_locks.lock().unwrap().entry(role.into()).or_default().clone()
    }

    pub fn small_job(&self) -> (usize, usize) {
        if self.search_on_gpu { SMALL_JOB_GPU } else { SMALL_JOB_CPU }
    }

    fn index_threads(&self) -> usize {
        if self.index_threads > 0 {
            self.index_threads
        } else {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).saturating_sub(2).max(1)
        }
    }

    /// The memory budget check (only when settings set memory_limit_percent, as off the Mac in Python).
    /// The keep-alive time (settings' keep_alive_minutes): how long a server idles before it sleeps or stops.
    pub fn keep_alive(&self) -> Duration {
        Duration::from_secs(self.keep_alive_seconds)
    }

    /// The answer model's context in tokens, shortened when the memory budget is tight.
    fn answer_tokens(&self) -> i64 {
        #[cfg(windows)]
        if let (Some(percent), Some(total)) = (self.memory_limit_percent, win::total_memory_mib()) {
            let room = (total * percent.clamp(5, 100) / 100).saturating_sub(APP_OVERHEAD_MIB);
            if room < ANSWER_NEED_MIB {
                return self.answer_context.min(if room >= 3300 { 4096 } else { 2048 });
            }
        }
        self.answer_context
    }

    /// Whether the memory budget leaves room for the picture projector.
    fn pictures_fit(&self) -> bool {
        #[cfg(windows)]
        if let (Some(percent), Some(total)) = (self.memory_limit_percent, win::total_memory_mib()) {
            return (total * percent.clamp(5, 100) / 100).saturating_sub(APP_OVERHEAD_MIB) >= NEED_PICTURES_MIB;
        }
        true
    }

    fn fit_budget(&self, role: &str) -> Result<(), ServerError> {
        #[cfg(windows)]
        if let (Some(percent), Some(total)) = (self.memory_limit_percent, win::total_memory_mib()) {
            let budget = total * percent.clamp(5, 100) / 100;
            if role == "answer" {
                if budget.saturating_sub(APP_OVERHEAD_MIB) < 2800 {
                    return Err(other(format!("The answer model needs about 3 GB, more than the memory limit allows ({budget} MiB)")));
                }
                return Ok(());
            }
            if budget.saturating_sub(APP_OVERHEAD_MIB) < NEED_MIB {
                return Err(other(format!("The search engine needs about {NEED_MIB} MiB, more than the memory limit allows ({budget} MiB)")));
            }
        }
        let _ = (APP_OVERHEAD_MIB, self.memory_limit_percent, role);
        Ok(())
    }

    /// Command-line arguments for a role (no host, port or key: Server adds those).
    fn args(&self, role: &str, device: &str, mmproj: bool) -> Result<Vec<String>, ServerError> {
        let gpu: Vec<String> = if device != "cpu" {
            vec!["--device".into(), device.into(), "-ngl".into(), "all".into()]
        } else {
            vec!["--device".into(), "none".into(), "-ngl".into(), "0".into()]
        };
        let common: Vec<String> = ["--no-webui", "--offline", "-b", "2048", "-ub", "2048", "--sleep-idle-seconds"]
            .map(String::from)
            .into_iter()
            .chain([self.keep_alive_seconds.to_string()])
            .collect();
        if role == "answer" {
            let model = find_answer_model(&self.home).ok_or_else(|| other("The answer model (gemma3:4b) is not downloaded"))?;
            let mut args: Vec<String> = vec!["-m".into(), model.to_string_lossy().into_owned(), "--no-mmproj".into()];
            args.extend(common);
            args.extend(["-c".into(), self.answer_tokens().to_string(), "-np".into(), "1".into()]);
            args.extend(gpu);
            return Ok(args);
        }
        let model = find_model(&self.home).ok_or_else(|| other("The search model (EmbeddingGemma 2) is not downloaded"))?;
        let mut args: Vec<String> = vec!["-m".into(), model.to_string_lossy().into_owned(), "--embedding".into()];
        args.extend(["--no-webui", "--offline", "-b", "2048", "-ub", "2048", "--sleep-idle-seconds"].map(String::from));
        args.push(self.keep_alive_seconds.to_string());
        if mmproj {
            let projector = find_picture_model(&self.home).ok_or_else(|| other("The picture part of the search model is not downloaded"))?;
            args.extend(["--mmproj".into(), projector.to_string_lossy().into_owned()]);
            if device == "cpu" {
                args.push("--no-mmproj-offload".into());
            }
        } else {
            args.push("--no-mmproj".into());
        }
        match role {
            "search" => {
                args.extend(["-c", "2048", "-np", "1"].map(String::from));
                args.extend(gpu);
                if device == "cpu" {
                    args.extend(["-t".into(), SEARCH_CPU_THREADS.to_string()]);
                }
            }
            "index" if device == "cpu" => {
                args.extend(["-c", "2048", "-np", "1"].map(String::from));
                args.extend(gpu);
                args.extend(["-t".into(), self.index_threads().to_string()]);
            }
            "index" => {
                args.extend(["-c", "8192", "-np", "4"].map(String::from)); // 4 slots of 2,048 tokens
                args.extend(gpu);
            }
            _ => return Err(other(format!("Unknown server role: {role}"))),
        }
        Ok(args)
    }

    fn wants_gpu(&self, role: &str) -> bool {
        if self.forced_cpu.lock().unwrap().iter().any(|r| r == role) {
            return false;
        }
        match role {
            "search" => self.search_on_gpu,
            "answer" => self.answer_device != "cpu",
            _ => self.embed_device != "cpu",
        }
    }

    fn gpu_key(&self, device: &Device) -> String {
        [engine_build(&self.home), device.name.clone(), driver_version(&device.name), EMBED_TEXT.sha256.into()].join("|")
    }

    fn gpu_checks(&self) -> Map<String, Value> {
        std::fs::read_to_string(self.home.join("run").join("gpu_check.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    /// The stored graphics check result for this build, device, driver and model (written by either app), or None.
    pub fn gpu_verdict(&self, device: &Device) -> Option<Value> {
        self.gpu_checks().get(&self.gpu_key(device)).cloned()
    }

    fn store_verdict(&self, key: String, verdict: Option<Value>) {
        let mut checks = self.gpu_checks();
        match verdict {
            Some(v) => checks.insert(key, v),
            None => checks.remove(&key),
        };
        let _ = write_json(&folder(&self.home, "run").join("gpu_check.json"), &Value::Object(checks));
    }

    pub fn clear_gpu_verdict(&self) {
        let _ = std::fs::remove_file(self.home.join("run").join("gpu_check.json"));
    }

    /// (device, reason): the device with the most memory, if it is usable and has room.
    fn best_gpu(&self, need: u64) -> (Option<Device>, String) {
        let found = devices(&self.home);
        let Some(best) = found.into_iter().max_by_key(|d| d.total_mib) else { return (None, "no usable graphics card".into()) };
        if best.total_mib < MIN_GPU_MIB {
            return (None, "the graphics card has less than 1 GB of memory".into());
        }
        if best.free_mib < need + GPU_MARGIN_MIB {
            return (None, format!("not enough free graphics memory ({} MiB free)", best.free_mib));
        }
        (Some(best), String::new())
    }

    /// Starts a server for ``role`` (the caller holds the role's lock). On the GPU only after the graphics check
    /// passed: the index role runs the check itself the first time; search never waits for it. ``pictures``: with the
    /// picture projector.
    fn start(&self, role: &str, pictures: bool) -> Result<Server, ServerError> {
        if self.wants_gpu(role) {
            let need = if role == "answer" { ANSWER_NEED_MIB } else if pictures { NEED_PICTURES_MIB } else { NEED_MIB };
            let (device, reason) = self.best_gpu(need);
            match device {
                Some(device) => match self.gpu_verdict(&device) {
                    None if role == "index" => {
                        if let Some(server) = self.check_and_start(&device, pictures)? {
                            return Ok(server);
                        }
                    }
                    None if role == "answer" => match Server::start(role, &self.home, self.args(role, &device.id, pictures)?, &device.id, pictures) {
                        Ok(server) => return Ok(server),
                        Err(error) => eprintln!("{role} server could not start on the graphics card ({error}); using the CPU"),
                    },
                    Some(v) if v["passed"].as_bool() == Some(true) => match Server::start(role, &self.home, self.args(role, &device.id, pictures)?, &device.id, pictures) {
                        Ok(server) => return Ok(server),
                        Err(error) => eprintln!("{role} server could not start on the graphics card ({error}); using the CPU"),
                    },
                    _ => {}
                },
                None => {
                    let _ = reason;
                }
            }
        }
        Server::start(role, &self.home, self.args(role, "cpu", pictures)?, "cpu", pictures)
    }

    /// The graphics card check (once per build, device, driver and model) on a GPU index server, kept when it passes.
    fn check_and_start(&self, device: &Device, pictures: bool) -> Result<Option<Server>, ServerError> {
        self.report(Some("Preparing the graphics card (once)…"));
        let result = (|| {
            let server = match Server::start("index", &self.home, self.args("index", &device.id, pictures)?, &device.id, pictures) {
                Ok(server) => server,
                Err(_) => return Ok(None), // could not start on the card: the CPU this time, the check next time
            };
            let client = Client::from_record("index", &server.record, None);
            let verdict = run_gpu_check(&client);
            let passed = verdict["passed"].as_bool() == Some(true);
            self.store_verdict(self.gpu_key(device), Some(verdict));
            Ok(passed.then_some(server)) // a failed check drops (stops) the server
        })();
        self.report(None);
        result
    }

    /// A live server for ``role``: the one this process already uses, another process's, or a new one. ``fresh``: the
    /// last one failed; find or start another.
    pub fn client(&self, role: &str, fresh: bool) -> Result<Arc<Client>, ServerError> {
        self.client_for(role, fresh, false)
    }

    /// As ``client``; ``pictures``: the server must have the picture projector (when the memory budget allows it:
    /// the caller checks the client's ``mmproj``).
    pub fn client_for(&self, role: &str, fresh: bool, pictures: bool) -> Result<Arc<Client>, ServerError> {
        if !matches!(role, "search" | "index" | "answer") {
            return Err(other(format!("Unknown server role: {role}")));
        }
        self.fit_budget(role)?;
        let pictures = pictures && role != "answer" && self.pictures_fit();
        let lock = self.role_lock(role);
        let _held = lock.lock().unwrap();
        self.linger.lock().unwrap().entry(role.into()).and_modify(|g| *g += 1); // cancels a pending linger
        let current = self.clients.lock().unwrap().get(role).cloned();
        if let Some(current) = &current {
            if !fresh && current.usable_for(pictures) {
                return Ok(current.clone());
            }
            if !fresh && current.started_here() && !current.usable() {
                self.failed(role, current); // our server ended by itself (a crash)
            }
            current.stop(); // ours, but stopped, failed, or without the projector now needed
        }
        self.clients.lock().unwrap().remove(role);
        let found = {
            let _file = RoleLock::take(&self.home, role)?;
            match live_record(&self.home, role) {
                Some(record)
                    if (!pictures || record.get("mmproj").and_then(Value::as_bool) == Some(true))
                        && current.as_ref().is_none_or(|c| record.get("pid").and_then(Value::as_u64) != Some(c.pid as u64)) =>
                {
                    Client::from_record(role, &record, None)
                }
                _ => {
                    let server = self.start(role, pictures)?;
                    let record = server.record.clone();
                    Client::from_record(role, &record, Some(server))
                }
            }
        };
        let found = Arc::new(found);
        self.clients.lock().unwrap().insert(role.into(), found.clone());
        Ok(found)
    }

    /// POST pictures to the index server (with the picture projector): ``payload`` is made from the server's picture
    /// marker. On HTTP 400 the marker is read again and the request sent once more; a server that is gone is started
    /// again once.
    pub fn call_pictures(&self, path: &str, payload: &dyn Fn(&str) -> Value, timeout: Duration) -> Result<Value, ServerError> {
        let mut current = self.client_for("index", false, true)?;
        if !current.mmproj {
            return Err(other("The memory limit leaves no room for the picture part of the search model"));
        }
        let mut refreshed = false;
        loop {
            let marker = if refreshed { current.refresh_marker() } else { current.marker() }.unwrap_or_default();
            match current.post(path, &payload(&marker), timeout) {
                Err(ServerError::Http { status: 400, .. }) if !refreshed => refreshed = true,
                Err(ServerError::Gone(error)) => {
                    eprintln!("llama.cpp index server failed ({error}); starting it again");
                    self.failed("index", &current);
                    current = self.client_for("index", true, true)?;
                    let marker = current.marker().unwrap_or_default();
                    return current.post(path, &payload(&marker), timeout);
                }
                other => return other,
            }
        }
    }

    /// POST to the role's server; if it is gone, start one again once and repeat the request.
    pub fn call(&self, role: &str, path: &str, payload: &Value, timeout: Duration) -> Result<Value, ServerError> {
        let current = self.client(role, false)?;
        match current.post(path, payload, timeout) {
            Err(ServerError::Gone(error)) => {
                eprintln!("llama.cpp {role} server failed ({error}); starting it again");
                self.failed(role, &current);
                self.client(role, true)?.post(path, payload, timeout)
            }
            other => other,
        }
    }

    fn failed(&self, role: &str, current: &Client) {
        let mut failures = self.failures.lock().unwrap();
        let times = failures.entry(role.into()).or_default();
        times.retain(|t| t.elapsed() < FAILURE_WINDOW);
        times.push(Instant::now());
        if times.len() >= 2 && current.device != "cpu" {
            eprintln!("llama.cpp {role} server failed twice on the GPU: moving it to the CPU for this session");
            self.forced_cpu.lock().unwrap().push(role.into());
            self.clear_gpu_verdict();
        }
    }

    /// Whether this process already has a live server of ``role`` that it started.
    pub fn running_here(&self, role: &str) -> bool {
        self.clients.lock().unwrap().get(role).is_some_and(|c| c.started_here() && c.usable())
    }

    /// 'search' for a small job (few passages), else 'index'. An index server this process already runs keeps the work.
    pub fn role_for_job(&self, passages: usize) -> &'static str {
        if self.running_here("index") || passages > self.small_job().0 { "index" } else { "search" }
    }

    /// The run's embedding work is done: stop this process's ``role`` server after ``after`` unless it is used again.
    pub fn release(self: &Arc<Self>, role: &str, after: Duration) {
        if !self.running_here(role) {
            return;
        }
        let generation = {
            let mut linger = self.linger.lock().unwrap();
            let g = linger.entry(role.into()).or_insert(0);
            *g += 1;
            *g
        };
        let (me, role) = (self.clone(), role.to_string());
        std::thread::spawn(move || {
            std::thread::sleep(after);
            let lock = me.role_lock(&role);
            let _held = lock.lock().unwrap();
            if me.linger.lock().unwrap().get(&role) == Some(&generation) {
                if let Some(client) = me.clients.lock().unwrap().remove(&role) {
                    client.stop();
                }
            }
        });
    }

    /// Makes sure the search server runs and is awake (a tiny request ends its idle sleep).
    pub fn wake(&self) -> Result<(), ServerError> {
        self.call("search", "/v1/embeddings", &json!({"input": ["task: search result | query: warm up"]}), FIRST_TIMEOUT).map(|_| ())
    }

    /// Stops this process's servers (another process's are left alone).
    pub fn stop_all(&self) {
        for (_, client) in self.clients.lock().unwrap().drain() {
            client.stop();
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.stop_all();
    }
}

/// Unit length (vectors are stored and compared at unit length).
pub fn unit(vector: &[f64]) -> Vec<f64> {
    let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    vector.iter().map(|x| x / norm).collect()
}

/// Embeds the reference passages on ``client`` and compares them with the shipped vectors.
fn run_gpu_check(client: &Client) -> Value {
    let checked_at = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
    let reference: Value = serde_json::from_str(REFERENCE).unwrap_or(Value::Null);
    if reference["model_sha256"].as_str() != Some(EMBED_TEXT.sha256) {
        return json!({"passed": false, "reason": "no reference vectors for this model", "checked_at": checked_at});
    }
    let started = Instant::now();
    let result = client.post("/v1/embeddings", &json!({"input": reference["prompts"]}), FIRST_TIMEOUT).and_then(|r| vectors_of(&r));
    let vectors = match result {
        Ok(v) => v,
        Err(error) => return json!({"passed": false, "reason": format!("the server failed: {error}"), "checked_at": checked_at}),
    };
    let theirs: Vec<Vec<f64>> =
        reference["vectors"].as_array().map(|a| a.iter().map(|v| unit(&v.as_array().unwrap().iter().filter_map(Value::as_f64).collect::<Vec<_>>())).collect()).unwrap_or_default();
    let cosines: Vec<f64> = vectors.iter().zip(&theirs).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum()).collect();
    let lowest = if cosines.len() == theirs.len() { cosines.iter().cloned().fold(f64::INFINITY, f64::min) } else { 0.0 };
    let passed = lowest >= GPU_CHECK_COSINE;
    json!({"passed": passed, "min_cosine": (lowest * 1e5).round() / 1e5, "seconds": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
           "reason": if passed { String::new() } else { format!("vectors differ from the reference (lowest cosine {lowest:.4})") },
           "checked_at": checked_at})
}

/// The unit vectors of an /v1/embeddings answer, in input order (the last 768 numbers of each).
pub fn vectors_of(result: &Value) -> Result<Vec<Vec<f64>>, ServerError> {
    let bad = || other("The search engine returned an unexpected embedding response");
    let mut data: Vec<&Value> = result["data"].as_array().ok_or_else(bad)?.iter().collect();
    data.sort_by_key(|d| d["index"].as_u64().unwrap_or(0));
    data.iter()
        .map(|d| {
            let numbers: Vec<f64> = d["embedding"].as_array().ok_or_else(bad)?.iter().map(|x| x.as_f64().ok_or_else(bad)).collect::<Result<_, _>>()?;
            Ok(unit(&numbers[numbers.len().saturating_sub(EMBED_DIM)..]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_look_like_token_urlsafe() {
        let key = new_key();
        assert_eq!(key.len(), 32);
        assert!(key.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
        assert_ne!(key, new_key());
    }

    #[test]
    fn reference_is_for_this_model() {
        let reference: Value = serde_json::from_str(REFERENCE).unwrap();
        assert_eq!(reference["model_sha256"], EMBED_TEXT.sha256);
        assert_eq!(reference["vectors"][0].as_array().unwrap().len(), EMBED_DIM);
    }
}
