//! The data folder and the parts of settings.json the core needs (see juno/config.py).

use std::path::{Path, PathBuf};

use serde_json::Value;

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
    /// AI-written passage contexts (contextual_chunks): the Rust indexer leaves an index with them to Python for now.
    pub contextual_chunks: bool,
    /// Folders tracked as "only new files from now on": folder → epoch seconds.
    pub folder_since: Vec<(String, f64)>,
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
        let text = |key: &str, default: &str| raw.get(key).and_then(Value::as_str).unwrap_or(default).to_string();
        Settings {
            home: home.to_path_buf(),
            tracked_folders,
            theme: text("theme", "system"),
            hotkey: text("hotkey", if cfg!(target_os = "macos") { "Alt+Space" } else { "Ctrl+Alt+L" }),
            ocr_enabled: raw.get("ocr_enabled").and_then(Value::as_bool).unwrap_or(true),
            contextual_chunks: raw.get("contextual_chunks").and_then(Value::as_bool).unwrap_or(false),
            folder_since: raw
                .get("folder_since")
                .and_then(Value::as_object)
                .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_f64()?))).collect())
                .unwrap_or_default(),
        }
    }

    pub fn db_path(&self) -> PathBuf {
        self.home.join("index.sqlite")
    }
}
