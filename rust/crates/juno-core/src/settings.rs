//! The data folder and settings.json (see juno/config.py): ``Settings::load`` reads what the core needs, and
//! ``save_changes`` writes the file as Python's Settings.save does (the two apps share it).

use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use serde_json::{json, Map, Value};

/// Juno's data folder: JUNO_HOME, else %LOCALAPPDATA%\Juno (Windows), ~/Library/Application Support/Juno (macOS).
pub fn data_home() -> PathBuf {
    if let Some(base) = std::env::var_os("JUNO_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(base);
    }
    let root = match std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        Some(local) => PathBuf::from(local),
        None if cfg!(target_os = "macos") => home().join("Library").join("Application Support"),
        None => home(),
    };
    root.join("Juno")
}

fn home() -> PathBuf {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_default()
}

#[derive(Debug, Clone, Default)]
pub struct Settings {
    pub home: PathBuf,
    pub tracked_folders: Vec<PathBuf>,
    /// 'system' (Automatic) | 'dark' | 'light'
    pub theme: String,
    /// The shortcut that opens the panel, as Settings shows it ('Ctrl+Alt+L').
    pub hotkey: String,
    /// Read text in pictures, videos and scanned PDF pages (the OCR layer).
    pub ocr_enabled: bool,
    /// 'auto' (DirectML on a discrete GPU, else CPU) | 'gpu' | 'cpu'; OCR here runs on the CPU for now
    pub ocr_device: String,
    /// Seconds between the video frames OCR reads.
    pub video_interval: u64,
    /// AI-written passage contexts (contextual_chunks): the Rust indexer leaves an index with them to Python for now.
    pub contextual_chunks: bool,
    /// Folders tracked as "only new files from now on": folder → epoch seconds.
    pub folder_since: Vec<(String, f64)>,
    /// Search by meaning (the EmbeddingGemma vectors) is on.
    pub embed_enabled: bool,
    /// The indexing device: 'auto' (the GPU once its check passed) | 'cpu'.
    pub embed_device: String,
    /// Search runs on the CPU unless this is on.
    pub search_on_gpu: bool,
    pub embed_batch: usize,
    pub keep_alive_minutes: u64,
    /// CPU threads indexing may use; 0 = all but two.
    pub index_threads: usize,
    /// The share of memory Juno plans to stay within; None (the default off the Mac): no limit.
    pub memory_limit_percent: Option<u64>,
    pub picture_search: bool,
    /// Once a day, look for a newer Juno release (crate::updates) and say so once per version.
    pub check_updates: bool,
    /// Ask Juno: which provider writes answers (local | claude_code | codex | anthropic | openai | compatible) and its model.
    pub provider: String,
    pub model: String,
    pub compatible_base_url: String,
    /// The answer model's device: 'auto' (GPU when available) | 'cpu'.
    pub device: String,
    /// Thinking, for models that support it (Claude: low | medium | high).
    pub effort: String,
    pub temperature: f64,
    /// Tokens the answer model on this PC reads at once.
    pub answer_context: i64,
    /// The model may add general knowledge, clearly labelled, after what the files say.
    pub answer_beyond_files: bool,
    pub save_chat_history: bool,
    /// Empty: JUNO_HOME\Chats.
    pub chats_folder: String,
    /// Code in the tracked folders is indexed for the MCP server's search_code tool.
    pub code_search: bool,
    /// Watch the tracked folders and index new and changed files automatically.
    pub auto_index: bool,
    /// Automatic indexing past the text layer also runs on battery.
    pub index_on_battery: bool,
}

impl Settings {
    /// Reads settings.json in ``home``; a missing or unreadable file gives the defaults (as Python does).
    pub fn load(home: &Path) -> Settings {
        let raw: Value = std::fs::read_to_string(home.join("settings.json"))
            .map(|t| t.trim_start_matches('\u{feff}').to_string())
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        let tracked_folders = raw
            .get("tracked_folders")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_str).map(PathBuf::from).collect())
            .unwrap_or_default();
        let flag = |key: &str, default: bool| raw.get(key).and_then(Value::as_bool).unwrap_or(default);
        // int(value) in Python: a number, or a string of one
        let whole = |key: &str| -> Option<i64> {
            match raw.get(key)? {
                Value::Number(n) => n.as_f64().map(|f| f as i64),
                Value::String(s) => s.trim().parse().ok(),
                _ => None,
            }
        };
        let text = |key: &str, default: &str| raw.get(key).and_then(Value::as_str).unwrap_or(default).to_string();
        Settings {
            home: home.to_path_buf(),
            tracked_folders,
            theme: text("theme", "system"),
            hotkey: text("hotkey", if cfg!(target_os = "macos") { "Alt+Space" } else { "Ctrl+Alt+L" }),
            ocr_enabled: raw.get("ocr_enabled").and_then(Value::as_bool).unwrap_or(true),
            ocr_device: text("ocr_device", "auto"),
            video_interval: whole("video_interval").filter(|n| *n != 0).unwrap_or(10).max(1) as u64,
            contextual_chunks: raw.get("contextual_chunks").and_then(Value::as_bool).unwrap_or(false),
            folder_since: raw
                .get("folder_since")
                .and_then(Value::as_object)
                .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect())
                .unwrap_or_default(),
            embed_enabled: flag("embed_enabled", true),
            embed_device: text("embed_device", "auto"),
            search_on_gpu: flag("search_on_gpu", false),
            embed_batch: whole("embed_batch").filter(|n| *n > 0).unwrap_or(16) as usize,
            keep_alive_minutes: whole("keep_alive_minutes").unwrap_or(5) as u64,
            index_threads: whole("index_threads").unwrap_or(0).max(0) as usize,
            memory_limit_percent: whole("memory_limit_percent").filter(|n| *n > 0).map(|n| n as u64)
                .or(if cfg!(target_os = "macos") { Some(25) } else { None }),
            picture_search: flag("picture_search", true),
            check_updates: flag("check_updates", true),
            provider: text("provider", "local").replace("ollama", "local"),
            model: if raw.get("provider").and_then(Value::as_str) == Some("ollama") { String::new() } else { text("model", "") },
            compatible_base_url: text("compatible_base_url", ""),
            device: text("device", "auto"),
            effort: text("effort", "off"),
            temperature: raw.get("temperature").and_then(Value::as_f64).unwrap_or(0.2),
            answer_context: whole("answer_context").or_else(|| whole("ollama_context")).unwrap_or(10240),
            answer_beyond_files: flag("answer_beyond_files", false),
            save_chat_history: flag("save_chat_history", true),
            chats_folder: text("chats_folder", ""),
            code_search: flag("code_search", true),
            auto_index: flag("auto_index", true),
            index_on_battery: flag("index_on_battery", false),
        }
    }

    pub fn db_path(&self) -> PathBuf {
        self.home.join("index.sqlite")
    }

    pub fn code_db_path(&self) -> PathBuf {
        self.home.join("code.sqlite")
    }

    /// Where chats are saved (chats_folder, with %VARIABLES% expanded, else JUNO_HOME\Chats).
    pub fn chats_dir(&self) -> PathBuf {
        if self.chats_folder.trim().is_empty() {
            return self.home.join("Chats");
        }
        let expanded = regex::Regex::new(r"%([^%]+)%")
            .unwrap()
            .replace_all(&self.chats_folder, |m: &regex::Captures| std::env::var(&m[1]).unwrap_or_else(|_| m[0].to_string()))
            .into_owned();
        PathBuf::from(expanded)
    }
}

/// config.DEFAULTS, in its order: the keys settings.json keeps, and what a missing key means.
pub fn defaults() -> Map<String, Value> {
    let hotkey = if cfg!(target_os = "macos") { "Alt+Space" } else { "Ctrl+Alt+L" };
    let value = json!({
        "tracked_folders": [],
        "folder_since": {},
        "setup_done": false,
        "auto_index": true,
        "provider": "local",
        "model": "",
        "compatible_base_url": "",
        "cloud_ok": [],
        "device": "auto",
        "effort": "off",
        "temperature": 0.2,
        "top_k": 6,
        "keep_alive_minutes": 5,
        "answer_context": 10240,
        "answer_beyond_files": false,
        "rerank_enabled": false,
        "rerank_model": "bge-reranker-v2-m3",
        "contextual_chunks": false,
        "save_chat_history": true,
        "chats_folder": "",
        "embed_enabled": true,
        "embed_device": "auto",
        "search_on_gpu": false,
        "embed_batch": 16,
        "model_download_asked": false,
        "ocr_enabled": true,
        "ocr_device": "auto",
        "video_interval": 10,
        "picture_search": true,
        "code_search": true,
        "index_threads": 0,
        "index_on_battery": false,
        "reduce_motion": false,
        "theme": "system",
        "hotkey": hotkey,
        "sidebar_collapsed": false,
        "start_with_windows_configured": false,
        "check_updates": true,
    });
    value.as_object().cloned().unwrap_or_default()
}

static SAVING: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

/// The stored settings as Python's Settings holds them after loading: the defaults, the file's known keys over them,
/// and its old keys migrated (config.migrate).
pub fn stored(home: &Path) -> Map<String, Value> {
    let mut settings = defaults();
    let loaded: Option<Map<String, Value>> = std::fs::read_to_string(home.join("settings.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(t.trim_start_matches('\u{feff}')).ok())
        .and_then(|v| v.as_object().cloned());
    if let Some(loaded) = loaded {
        for (key, value) in &loaded {
            if settings.contains_key(key) {
                settings.insert(key.clone(), value.clone());
            }
        }
        if !loaded.contains_key("answer_context") {
            if let Some(n) = loaded.get("ollama_context").filter(|v| v.is_i64() || v.is_u64()) {
                settings.insert("answer_context".into(), n.clone());
            }
        }
        if loaded.get("provider").and_then(Value::as_str) == Some("ollama") {
            settings.insert("provider".into(), json!("local"));
            settings.insert("model".into(), json!(""));
        }
    }
    settings
}

/// Applies ``changes`` to settings.json and saves it as Python does: only the keys of ``defaults()``, in their order,
/// as json.dumps(indent=2), through a temporary file. Unknown keys in ``changes`` are dropped, as Python's save drops
/// them.
pub fn save_changes(home: &Path, changes: &Map<String, Value>) -> std::io::Result<()> {
    let _held = SAVING.lock().unwrap();
    let mut settings = stored(home);
    for (key, value) in changes {
        if settings.contains_key(key) {
            settings.insert(key.clone(), value.clone());
        }
    }
    std::fs::create_dir_all(home)?;
    let path = home.join("settings.json");
    let temp = home.join("settings.tmp");
    let text = crate::extract::python_json_pretty(&Value::Object(settings));
    // Python writes text files with the platform's line endings
    let text = if cfg!(windows) { text.replace('\n', "\r\n") } else { text };
    std::fs::write(&temp, text)?;
    std::fs::rename(&temp, &path)
}
