//! Settings in the panel (SettingsView in juno/ui.py): fills the Prefs global from settings.json and the model files,
//! and saves each change at once through juno-core's settings::save_changes (the file Python's Juno shares).
//!
//! What a change does right away: the theme, the shortcut, start at sign-in, the folders (the watcher and an indexing
//! run), model downloads and removals. Indexing reads the settings again at each run, and meaning search at each
//! query, so those switches count from the next run or search.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use juno_core::models::{self, State};
use juno_core::runtime::Runtime;
use juno_core::settings::{save_changes, stored};
use juno_core::Settings;
use serde_json::{json, Map, Value};
use slint::{ComponentHandle, ModelRc, VecModel};

use crate::{FolderRow, ModelRow, Panel, Prefs, Theme};

/// The rows of Advanced → Model files, in order: key, title, what it is for (DOWNLOAD_ROWS in ui.py).
const FILES: [(&str, &str, &str); 4] = [
    ("embed-text", "Search model", "EmbeddingGemma 2: search by meaning"),
    ("embed-pictures", "Picture search model", "EmbeddingGemma 2: find pictures by what they show"),
    (models::ENGINE, "Engine", "Runs the models on this PC"),
    ("answer", "Answer model", "gemma3:4b: answers on this PC"),
];
/// What search by meaning needs (the Search page's Download button).
const MEANING_FILES: [&str; 2] = [models::ENGINE, "embed-text"];
/// Keep models loaded, in minutes (KEEP_LOADED), and the video interval's steps in seconds.
const KEEP_LOADED: [i64; 9] = [5, 10, 15, 30, 60, 120, 240, 480, 1440];
const VIDEO_STEPS: [i64; 10] = [2, 5, 10, 15, 20, 30, 45, 60, 90, 120];
pub const DEFAULT_HOTKEY: &str = if cfg!(target_os = "macos") { "Alt+Space" } else { "Ctrl+Alt+L" };

struct Download {
    cancel: Arc<AtomicBool>,
    done: u64,
    total: u64,
}

#[derive(Default)]
struct Page {
    home: PathBuf,
    runtime: Option<Arc<Runtime>>,
    downloads: HashMap<String, Download>,
    /// the model file whose download or removal is being asked about
    confirm: Option<String>,
    meaning_confirm: bool,
    /// the shortcut's note: why the last combination was not taken
    hotkey_problem: Option<String>,
    shown: Option<Instant>,
}

thread_local! {
    static PAGE: RefCell<Page> = RefCell::default();
}

/// What the app does for Settings that only main.rs can (it owns the shortcut, the watcher and indexing).
pub struct Hooks {
    /// Registers a new shortcut ('Ctrl+Alt+K'), keeping the old one when it fails.
    pub set_hotkey: Box<dyn Fn(&str) -> Result<(), String>>,
    /// The tracked folders or auto_index changed: watch the folders again and start an indexing run.
    pub folders_changed: Box<dyn Fn()>,
    /// A model file arrived or left: searches and indexing pick it up.
    pub models_changed: Box<dyn Fn()>,
    /// "Run setup again".
    pub run_setup: Box<dyn Fn()>,
}

thread_local! {
    static HOOKS: RefCell<Option<Hooks>> = const { RefCell::new(None) };
}

pub fn home() -> PathBuf {
    PAGE.with_borrow(|p| p.home.clone())
}

/// The tracked folders changed (setup): watch them again and index.
pub fn folders_changed() {
    HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.folders_changed)()));
}

fn mb(bytes: u64) -> String {
    models::mb(bytes)
}

fn notice(ui: &Panel, text: &str, bad: bool) {
    let prefs = ui.global::<Prefs>();
    prefs.set_notice(text.into());
    prefs.set_notice_bad(bad);
}

fn save(ui: &Panel, changes: Map<String, Value>) -> bool {
    match save_changes(&home(), &changes) {
        Ok(()) => true,
        Err(error) => {
            notice(ui, &format!("Couldn’t save settings: {error}"), true);
            false
        }
    }
}

fn save_one(ui: &Panel, key: &str, value: Value) -> bool {
    let mut changes = Map::new();
    changes.insert(key.into(), value);
    save(ui, changes)
}

/// Where Settings reads and saves (once, at start, before anything shows).
pub fn prepare(home: &Path, runtime: Arc<Runtime>) {
    PAGE.with_borrow_mut(|p| {
        p.home = home.to_path_buf();
        p.runtime = Some(runtime);
    });
}

pub fn runtime() -> Option<Arc<Runtime>> {
    PAGE.with_borrow(|p| p.runtime.clone())
}

/// Wires Prefs' callbacks to what they change (once, at start).
pub fn install(ui: &Panel, hooks: Hooks) {
    HOOKS.with_borrow_mut(|h| *h = Some(hooks));
    crate::tools_ui::install(ui);
    let prefs = ui.global::<Prefs>();
    let weak = ui.as_weak();
    prefs.on_set_bool({
        let weak = weak.clone();
        move |key, on| {
            if let Some(ui) = weak.upgrade() {
                set_bool(&ui, &key, on);
            }
        }
    });
    prefs.on_choose({
        let weak = weak.clone();
        move |key, i| {
            if let Some(ui) = weak.upgrade() {
                choose(&ui, &key, i);
            }
        }
    });
    prefs.on_step({
        let weak = weak.clone();
        move |key, d| {
            if let Some(ui) = weak.upgrade() {
                step(&ui, &key, d);
            }
        }
    });
    prefs.on_action({
        let weak = weak.clone();
        move |what| {
            if let Some(ui) = weak.upgrade() {
                action(&ui, &what);
            }
        }
    });
    prefs.on_hotkey_pressed({
        let weak = weak.clone();
        move |key, ctrl, alt, shift, win| {
            if let Some(ui) = weak.upgrade() {
                match spelling(&key, ctrl, alt, shift, win) {
                    Ok(text) => change_hotkey(&ui, &text),
                    Err(problem) => {
                        PAGE.with_borrow_mut(|p| p.hotkey_problem = Some(problem));
                        fill(&ui);
                    }
                }
            }
        }
    });
}

/// Fills every page from settings.json and the model files (when Settings opens, and after each change).
pub fn fill(ui: &Panel) {
    let home = home();
    let s = stored(&home);
    let flag = |key: &str| s.get(key).and_then(Value::as_bool).unwrap_or(false);
    let text = |key: &str| s.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    let number = |key: &str, default: i64| s.get(key).and_then(Value::as_f64).map(|f| f as i64).unwrap_or(default);
    let prefs = ui.global::<Prefs>();

    prefs.set_theme_index(match text("theme").as_str() {
        "dark" => 1,
        "light" => 2,
        _ => 0,
    });
    prefs.set_reduce_motion(flag("reduce_motion"));
    prefs.set_start_login(juno_core::startup::enabled(None));
    let hotkey = Some(text("hotkey")).filter(|h| !h.is_empty()).unwrap_or_else(|| DEFAULT_HOTKEY.into());
    prefs.set_hotkey(hotkey.into());
    let problem = PAGE.with_borrow(|p| p.hotkey_problem.clone());
    prefs.set_hotkey_note(problem.unwrap_or_else(|| "Shows and hides Juno from anywhere. Click the box and press a combination".into()).into());
    prefs.set_check_updates(flag("check_updates"));
    prefs.set_version(format!("Juno {}", juno_core::updates::current()).into());

    let folders: Vec<FolderRow> = s
        .get("tracked_folders")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(|path| {
                    let name = Path::new(path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| path.to_string());
                    let since = s.get("folder_since").and_then(Value::as_object).is_some_and(|m| {
                        m.keys().any(|k| juno_core::index::canonical(k) == juno_core::index::canonical(path))
                    });
                    let shown = if since { format!("{path} · only new files from when it was added") } else { path.to_string() };
                    FolderRow { name: name.into(), path: shown.into() }
                })
                .collect()
        })
        .unwrap_or_default();
    prefs.set_folders(ModelRc::new(VecModel::from(folders)));
    prefs.set_auto_index(flag("auto_index"));
    prefs.set_index_on_battery(flag("index_on_battery"));

    let states: HashMap<&str, Option<State>> = FILES.iter().map(|(key, ..)| (*key, models::state(&home, key))).collect();
    prefs.set_embed_enabled(flag("embed_enabled"));
    show_meaning(ui, &states);
    prefs.set_ocr_enabled(flag("ocr_enabled"));
    prefs.set_picture_search(flag("picture_search"));
    let pictures = states.get("embed-pictures").cloned().flatten();
    prefs.set_picture_caption(
        if !flag("embed_enabled") {
            "Turn on search by meaning first".to_string()
        } else if pictures.as_ref().is_some_and(|p| p.r#where == "missing") {
            format!("Needs the picture search model ({}) · Advanced → Model files", mb(pictures.map(|p| p.size).unwrap_or(0)))
        } else {
            "Find a photo by describing it, like “dog on a beach”".to_string()
        }
        .into(),
    );
    prefs.set_code_search(flag("code_search"));

    let model = text("model");
    prefs.set_answer_model(
        if model.is_empty() { "None chosen yet: choose one with the model button in Ask Juno".to_string() } else { format!("{model} · {}", text("provider")) }
            .into(),
    );
    prefs.set_beyond(flag("answer_beyond_files"));
    prefs.set_save_chats(flag("save_chat_history"));
    prefs.set_chats_place(Settings::load(&home).chats_dir().display().to_string().into());

    prefs.set_device_index(if text("device") == "cpu" { 1 } else { 0 });
    prefs.set_embed_device_index(if text("embed_device") == "cpu" { 1 } else { 0 });
    prefs.set_search_on_gpu(flag("search_on_gpu"));
    prefs.set_keep_label(duration_text(number("keep_alive_minutes", 5)).into());
    prefs.set_video_label(format!("{} s", number("video_interval", 10)).into());
    let rows: Vec<ModelRow> = FILES.iter().map(|(key, title, caption)| model_row(key, title, caption, states.get(key).cloned().flatten())).collect();
    prefs.set_models(ModelRc::new(VecModel::from(rows)));
    prefs.set_settings_path(format!("Settings in {}", home.join("settings.json").display()).into());
    crate::tools_ui::fill(ui);
}

fn duration_text(minutes: i64) -> String {
    if minutes < 60 || minutes % 60 != 0 {
        return format!("{minutes} minutes");
    }
    let hours = minutes / 60;
    format!("{hours} hour{}", if hours == 1 { "" } else { "s" })
}

fn show_meaning(ui: &Panel, states: &HashMap<&str, Option<State>>) {
    let prefs = ui.global::<Prefs>();
    let (running, done, total, confirm) = PAGE.with_borrow(|p| {
        let running: Vec<&Download> = MEANING_FILES.iter().filter_map(|k| p.downloads.get(*k)).collect();
        (!running.is_empty(), running.iter().map(|d| d.done).sum::<u64>(), running.iter().map(|d| d.total).sum::<u64>(), p.meaning_confirm)
    });
    prefs.set_meaning_confirm("".into());
    if running {
        prefs.set_meaning_caption(format!("Downloading the search model… {} of {}", mb(done), mb(total)).into());
        prefs.set_meaning_button("Cancel".into());
        return;
    }
    let missing: Vec<State> = MEANING_FILES.iter().filter_map(|k| states.get(k).cloned().flatten()).filter(|s| s.r#where == "missing").collect();
    if missing.is_empty() {
        prefs.set_meaning_caption("Finds files by what they are about · ready on this PC".into());
        prefs.set_meaning_button("".into());
        return;
    }
    let left: u64 = missing.iter().map(|s| s.size.saturating_sub(s.part)).sum();
    let offered = missing.iter().all(|s| s.downloadable);
    prefs.set_meaning_caption(
        if offered {
            format!("Needs the search model ({}, once) · not downloaded yet", mb(left))
        } else {
            "Needs the search model, which this copy of Juno cannot download".to_string()
        }
        .into(),
    );
    prefs.set_meaning_button(if offered { "Download…" } else { "" }.into());
    if offered && confirm {
        prefs.set_meaning_confirm(
            format!(
                "Download what search by meaning needs: {}, once. Free space on this drive: {:.1} GB. It comes from github.com and is checked against its SHA-256 before Juno uses it.",
                mb(left),
                models::free_bytes(&home()) as f64 / 1e9
            )
            .into(),
        );
    }
}

fn model_row(key: &str, title: &str, caption: &str, state: Option<State>) -> ModelRow {
    let (download, confirm) = PAGE.with_borrow(|p| (p.downloads.get(key).map(|d| (d.done, d.total)), p.confirm.as_deref() == Some(key)));
    let mut row = ModelRow { key: key.into(), title: title.into(), caption: caption.into(), ..ModelRow::default() };
    if let Some((done, total)) = download {
        row.status = format!("Downloading… {} of {}", mb(done), mb(total)).into();
        row.button = "Cancel".into();
        row.busy = true;
        row.progress = if total > 0 { done as f32 / total as f32 } else { 0.0 };
        return row;
    }
    let Some(state) = state else {
        row.status = "Unknown file".into();
        return row;
    };
    let size = mb(state.size);
    match state.r#where.as_str() {
        "juno" => {
            row.status = format!("Juno’s copy · {size}").into();
            row.button = "Remove…".into();
            if confirm {
                row.confirm = format!(
                    "Delete Juno’s copy of {} ({size}) from this PC? What needs it stops until you download it again.",
                    state.label
                )
                .into();
                row.confirm_label = "Remove".into();
            }
        }
        "ollama" => row.status = format!("Using Ollama’s copy · {size}").into(),
        "external" => {
            row.status = if key == models::ENGINE { "Using a copy set up outside Juno".to_string() } else { format!("Using a copy set up outside Juno · {size}") }.into()
        }
        "included" => row.status = "Came with Juno".into(),
        _ if !state.downloadable => row.status = "Not downloaded · no download offered".into(),
        _ => {
            let part = if state.part > 0 { format!(" · {} so far", mb(state.part)) } else { String::new() };
            row.status = format!("Not downloaded · {size}{part}").into();
            row.button = "Download…".into();
            if confirm {
                let so_far = if state.part > 0 { format!(" ({} already downloaded)", mb(state.part)) } else { String::new() };
                row.confirm = format!(
                    "Download {}: {size}{so_far}, {} to go. Free space on this drive: {:.1} GB. It comes from github.com and is checked against its SHA-256 before Juno uses it.",
                    state.label,
                    mb(state.size.saturating_sub(state.part)),
                    models::free_bytes(&home()) as f64 / 1e9
                )
                .into();
                row.confirm_label = "Download".into();
            }
        }
    }
    row
}

fn set_bool(ui: &Panel, key: &str, on: bool) {
    if key == "start-login" {
        save_one(ui, "start_with_windows_configured", json!(true));
        let weak = ui.as_weak();
        let _ = std::thread::Builder::new().name("sign-in shortcut".into()).spawn(move || {
            let result = if on { juno_core::startup::enable(None).map(|_| ()) } else { juno_core::startup::disable(None) };
            let _ = weak.upgrade_in_event_loop(move |ui| {
                match result {
                    Ok(()) => notice(&ui, if on { "Juno starts when you sign in" } else { "Juno no longer starts when you sign in" }, false),
                    Err(error) => notice(&ui, &format!("Couldn’t change starting at sign-in: {error}"), true),
                }
                fill(&ui);
            });
        });
        return;
    }
    if save_one(ui, key, json!(on)) {
        notice(ui, "", false);
        if key == "auto_index" {
            HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.folders_changed)()));
        }
    }
    fill(ui);
}

fn choose(ui: &Panel, key: &str, i: i32) {
    match key {
        "theme" => {
            let value = ["system", "dark", "light"][i.clamp(0, 2) as usize];
            ui.global::<Theme>().set_choice(value.into());
            save_one(ui, "theme", json!(value));
        }
        "device" | "embed_device" => {
            save_one(ui, key, json!(if i == 1 { "cpu" } else { "auto" }));
        }
        _ => {}
    }
    fill(ui);
}

/// The next value of ``steps`` from ``current`` in direction ``d`` (a value between steps goes to its neighbour).
fn next_step(steps: &[i64], current: i64, d: i32) -> i64 {
    if d > 0 {
        steps.iter().copied().find(|v| *v > current).unwrap_or(*steps.last().unwrap())
    } else {
        steps.iter().rev().copied().find(|v| *v < current).unwrap_or(steps[0])
    }
}

fn step(ui: &Panel, key: &str, d: i32) {
    let s = stored(&home());
    let number = |key: &str, default: i64| s.get(key).and_then(Value::as_f64).map(|f| f as i64).unwrap_or(default);
    match key {
        "keep" => {
            save_one(ui, "keep_alive_minutes", json!(next_step(&KEEP_LOADED, number("keep_alive_minutes", 5), d)));
        }
        "video" => {
            save_one(ui, "video_interval", json!(next_step(&VIDEO_STEPS, number("video_interval", 10), d)));
        }
        _ => {}
    }
    fill(ui);
}

/// 'Ctrl+Alt+K' from a key and its modifiers, or why it cannot be the shortcut.
pub fn spelling(key: &str, ctrl: bool, alt: bool, shift: bool, win: bool) -> Result<String, String> {
    let mut chars = key.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else { return Err("Use a letter, a number, Space or F1–F12 with Ctrl, Alt or Win".into()) };
    let name = match c {
        // Slint's function keys are private-use characters from U+F704 (F1)
        '\u{f704}'..='\u{f70f}' => format!("F{}", c as u32 - 0xf704 + 1),
        ' ' => "Space".into(),
        c if c.is_ascii_alphanumeric() => c.to_ascii_uppercase().to_string(),
        // with Ctrl held, a letter may arrive as its control character
        c if (c as u32) >= 1 && (c as u32) <= 26 => char::from(b'A' + (c as u8) - 1).to_string(),
        _ => return Err("Use a letter, a number, Space or F1–F12 with Ctrl, Alt or Win".into()),
    };
    let function = name.starts_with('F') && name.len() > 1;
    if !(ctrl || alt || win) && !function {
        return Err(format!("{name} alone would get in the way of typing: add Ctrl, Alt or Win"));
    }
    let mut parts = Vec::new();
    if ctrl {
        parts.push("Ctrl");
    }
    if alt {
        parts.push("Alt");
    }
    if shift {
        parts.push("Shift");
    }
    if win {
        parts.push("Win");
    }
    let mut text = parts.join("+");
    if !text.is_empty() {
        text.push('+');
    }
    text.push_str(&name);
    Ok(text)
}

fn change_hotkey(ui: &Panel, text: &str) {
    let result = HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.set_hotkey)(text))).unwrap_or(Ok(()));
    match result {
        Ok(()) => {
            save_one(ui, "hotkey", json!(text));
            PAGE.with_borrow_mut(|p| p.hotkey_problem = None);
            notice(ui, &format!("The shortcut is now {text}"), false);
        }
        Err(problem) => {
            PAGE.with_borrow_mut(|p| p.hotkey_problem = Some(problem.clone()));
            notice(ui, &problem, true);
        }
    }
    fill(ui);
    crate::setup_ui::hotkey_changed(ui);
}

fn tracked(home: &Path) -> Vec<String> {
    stored(home).get("tracked_folders").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect()).unwrap_or_default()
}

/// Adds ``folder`` to the tracked folders; ``since``: only its new files from now on. Why not, when it cannot be.
pub fn track(home: &Path, folder: &Path, since: Option<f64>) -> Result<(), String> {
    use juno_core::index::canonical;
    let path = folder.to_string_lossy().to_string();
    let key = canonical(&path);
    let folders = tracked(home);
    let name = |p: &str| Path::new(p).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.to_string());
    for other in &folders {
        let other_key = canonical(other);
        if other_key == key {
            return Err(format!("Juno already tracks {}", name(other)));
        }
        if key.starts_with(&format!("{}\\", other_key.trim_end_matches('\\'))) || key.starts_with(&format!("{}/", other_key.trim_end_matches('/'))) {
            return Err(format!("{} is inside {}, which Juno already tracks", name(&path), name(other)));
        }
        if other_key.starts_with(&format!("{}\\", key.trim_end_matches('\\'))) || other_key.starts_with(&format!("{}/", key.trim_end_matches('/'))) {
            return Err(format!("{} contains {}, which Juno already tracks: remove that one first", name(&path), name(other)));
        }
    }
    let mut changes = Map::new();
    let mut list: Vec<Value> = folders.into_iter().map(Value::from).collect();
    list.push(json!(path));
    changes.insert("tracked_folders".into(), Value::Array(list));
    if let Some(since) = since {
        let mut map = stored(home).get("folder_since").and_then(Value::as_object).cloned().unwrap_or_default();
        map.insert(path.clone(), json!(since));
        changes.insert("folder_since".into(), Value::Object(map));
    }
    save_changes(home, &changes).map_err(|e| e.to_string())
}

/// Stops tracking the ``i``th folder (and forgets its folder_since entry); its name.
fn untrack(home: &Path, i: usize) -> Result<String, String> {
    use juno_core::index::canonical;
    let mut folders = tracked(home);
    if i >= folders.len() {
        return Err("That folder is no longer tracked".into());
    }
    let gone = folders.remove(i);
    let mut since = stored(home).get("folder_since").and_then(Value::as_object).cloned().unwrap_or_default();
    since.retain(|k, _| canonical(k) != canonical(&gone));
    let mut changes = Map::new();
    changes.insert("tracked_folders".into(), Value::Array(folders.into_iter().map(Value::from).collect()));
    changes.insert("folder_since".into(), Value::Object(since));
    save_changes(home, &changes).map_err(|e| e.to_string())?;
    Ok(Path::new(&gone).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or(gone))
}

fn action(ui: &Panel, what: &str) {
    let home = home();
    let (verb, key) = what.split_once(':').unwrap_or((what, ""));
    match verb {
        "reset-hotkey" => change_hotkey(ui, DEFAULT_HOTKEY),
        "run-setup" => HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.run_setup)())).unwrap_or(()),
        "add-folder" => {
            crate::dialogs::pick_folder(ui, "Add a folder to Juno", move |ui, folder| {
                match track(&home, &folder, None) {
                    Ok(()) => {
                        let name = folder.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                        notice(ui, &format!("Added {name}: Juno is reading its files"), false);
                        HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.folders_changed)()));
                    }
                    Err(problem) => notice(ui, &problem, true),
                }
                fill(ui);
            });
        }
        "remove-folder" => {
            match key.parse::<usize>().map_err(|e| e.to_string()).and_then(|i| untrack(&home, i)) {
                Ok(name) => {
                    notice(ui, &format!("Stopped tracking {name}"), false);
                    HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.folders_changed)()));
                }
                Err(problem) => notice(ui, &problem, true),
            }
            fill(ui);
        }
        "open-chats" => {
            let folder = Settings::load(&home).chats_dir();
            let _ = std::fs::create_dir_all(&folder);
            crate::open_file(&folder.to_string_lossy());
        }
        "meaning" => {
            let running: Vec<String> = PAGE.with_borrow(|p| MEANING_FILES.iter().filter(|k| p.downloads.contains_key(**k)).map(|k| k.to_string()).collect());
            if running.is_empty() {
                PAGE.with_borrow_mut(|p| p.meaning_confirm = true);
            } else {
                for key in running {
                    cancel(&key);
                }
            }
            fill(ui);
        }
        "meaning-yes" => {
            PAGE.with_borrow_mut(|p| p.meaning_confirm = false);
            for key in MEANING_FILES {
                if models::state(&home, key).is_some_and(|s| s.r#where == "missing" && s.downloadable) {
                    start_download(ui, key);
                }
            }
            fill(ui);
        }
        "meaning-no" => {
            PAGE.with_borrow_mut(|p| p.meaning_confirm = false);
            fill(ui);
        }
        "file" => {
            if PAGE.with_borrow(|p| p.downloads.contains_key(key)) {
                cancel(key);
            } else {
                PAGE.with_borrow_mut(|p| p.confirm = Some(key.to_string()));
            }
            fill(ui);
        }
        "file-no" => {
            PAGE.with_borrow_mut(|p| p.confirm = None);
            fill(ui);
        }
        "file-yes" => {
            PAGE.with_borrow_mut(|p| p.confirm = None);
            match models::state(&home, key) {
                Some(state) if state.r#where == "juno" => remove_file(ui, key),
                Some(state) if state.r#where == "missing" && state.downloadable => start_download(ui, key),
                _ => {}
            }
            fill(ui);
        }
        _ => {
            crate::tools_ui::action(ui, verb, key);
        }
    }
}

fn cancel(key: &str) {
    PAGE.with_borrow(|p| {
        if let Some(download) = p.downloads.get(key) {
            download.cancel.store(true, Ordering::SeqCst);
        }
    });
}

/// Downloads ``key`` on a thread of its own; the rows follow its progress.
pub fn start_download(ui: &Panel, key: &str) {
    if PAGE.with_borrow(|p| p.downloads.contains_key(key)) {
        return;
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let total = models::size_of(key);
    PAGE.with_borrow_mut(|p| {
        p.downloads.insert(key.to_string(), Download { cancel: cancel.clone(), done: 0, total });
    });
    let (home, key, weak) = (home(), key.to_string(), ui.as_weak());
    let _ = std::thread::Builder::new().name(format!("download {key}")).spawn(move || {
        let mut last = Instant::now() - Duration::from_secs(1);
        let mut progress = |done: u64, total: u64| {
            if last.elapsed() >= Duration::from_millis(200) || done >= total {
                last = Instant::now();
                let key = key.clone();
                let _ = weak.upgrade_in_event_loop(move |ui| {
                    PAGE.with_borrow_mut(|p| {
                        if let Some(d) = p.downloads.get_mut(&key) {
                            d.done = done;
                            d.total = total.max(1);
                        }
                    });
                    if PAGE.with_borrow(|p| p.shown.is_some()) {
                        fill(&ui);
                    }
                    if let Some(line) = download_status().filter(|_| !crate::INDEXING.with(|i| i.get())) {
                        ui.set_status(format!("● {line}").into());
                    }
                });
            }
        };
        // a failure inside the download (even a panic) must reach the row, not leave it at "Downloading… 0 MB"
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if key == models::ENGINE {
                models::download_engine(&home, &mut progress, &cancel)
            } else {
                models::download(&home, &key, &mut progress, &cancel)
            }
        }))
        .unwrap_or_else(|_| Err(models::DownloadError::Failed("The download stopped unexpectedly. Try again.".into())));
        let _ = weak.upgrade_in_event_loop(move |ui| {
            PAGE.with_borrow_mut(|p| p.downloads.remove(&key));
            let title = FILES.iter().find(|f| f.0 == key).map(|f| f.1).unwrap_or("The file");
            match result {
                Ok(_) => {
                    notice(&ui, &format!("{title}: downloaded and checked"), false);
                    HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.models_changed)()));
                }
                Err(error) => notice(&ui, &format!("{title}: {error}"), !matches!(error, models::DownloadError::Cancelled)),
            }
            crate::refresh_status(&ui);
            fill(&ui);
        });
    });
}

fn remove_file(ui: &Panel, key: &str) {
    let (home, key, weak) = (home(), key.to_string(), ui.as_weak());
    let runtime = PAGE.with_borrow(|p| p.runtime.clone());
    let _ = std::thread::Builder::new().name("remove model".into()).spawn(move || {
        let result = if key == models::ENGINE {
            models::remove_engine(&home, runtime.as_deref())
        } else {
            models::remove(&home, &key, runtime.as_deref())
        };
        let _ = weak.upgrade_in_event_loop(move |ui| {
            let title = FILES.iter().find(|f| f.0 == key).map(|f| f.1).unwrap_or("The file");
            match result {
                Ok(_) => {
                    notice(&ui, &format!("{title}: removed"), false);
                    HOOKS.with_borrow(|h| h.as_ref().map(|h| (h.models_changed)()));
                }
                Err(error) => notice(&ui, &format!("{title}: {error}"), true),
            }
            fill(&ui);
        });
    });
}

/// Settings opens (or closes): the pages are filled when it opens.
pub fn shown(ui: &Panel, open: bool) {
    PAGE.with_borrow_mut(|p| {
        p.shown = open.then(Instant::now);
        if !open {
            p.confirm = None;
            p.meaning_confirm = false;
        }
    });
    if open {
        notice(ui, "", false);
        crate::tools_ui::refresh(ui);
        fill(ui);
    }
}

/// A line for the footer while files download (DOWNLOADS.status_text in ui.py), or None.
pub fn download_status() -> Option<String> {
    PAGE.with_borrow(|p| {
        if p.downloads.is_empty() {
            return None;
        }
        let done: u64 = p.downloads.values().map(|d| d.done).sum();
        let total: u64 = p.downloads.values().map(|d| d.total).sum();
        let what = if p.downloads.len() == 1 {
            let key = p.downloads.keys().next().unwrap();
            match key.as_str() {
                "embed-text" => "the search model".to_string(),
                "embed-pictures" => "the picture search model".to_string(),
                k if k == models::ENGINE => "the engine".to_string(),
                _ => "a model".to_string(),
            }
        } else {
            format!("{} files", p.downloads.len())
        };
        Some(format!("Downloading {what}… {} of {}", mb(done), mb(total)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcuts_spelled_as_settings_keeps_them() {
        assert_eq!(spelling("k", true, true, false, false).unwrap(), "Ctrl+Alt+K");
        assert_eq!(spelling("\u{b}", true, true, false, false).unwrap(), "Ctrl+Alt+K");
        assert_eq!(spelling(" ", false, true, false, false).unwrap(), "Alt+Space");
        assert_eq!(spelling("\u{f70b}", false, false, false, false).unwrap(), "F8");
        assert_eq!(spelling("7", true, false, true, true).unwrap(), "Ctrl+Shift+Win+7");
        assert!(spelling("k", false, false, true, false).is_err());
        assert!(spelling("\u{1b}", true, false, false, false).is_err());
    }

    #[test]
    fn steps_go_to_the_neighbouring_value() {
        assert_eq!(next_step(&KEEP_LOADED, 5, 1), 10);
        assert_eq!(next_step(&KEEP_LOADED, 5, -1), 5);
        assert_eq!(next_step(&KEEP_LOADED, 7, -1), 5);
        assert_eq!(next_step(&VIDEO_STEPS, 120, 1), 120);
        assert_eq!(next_step(&VIDEO_STEPS, 11, 1), 15);
        assert_eq!(duration_text(120), "2 hours");
        assert_eq!(duration_text(90), "90 minutes");
    }

    #[test]
    fn folders_inside_or_around_tracked_ones_are_refused() {
        let home = std::env::temp_dir().join(format!("juno-settings-ui-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        track(&home, Path::new("C:\\Data\\Docs"), None).unwrap();
        assert!(track(&home, Path::new("c:\\data\\docs"), None).unwrap_err().contains("already tracks"));
        assert!(track(&home, Path::new("C:\\Data\\Docs\\Old"), None).unwrap_err().contains("inside"));
        assert!(track(&home, Path::new("C:\\Data"), None).unwrap_err().contains("contains"));
        track(&home, Path::new("C:\\Data\\Docs2"), Some(1765800000.5)).unwrap();
        assert_eq!(tracked(&home), vec!["C:\\Data\\Docs", "C:\\Data\\Docs2"]);
        assert_eq!(untrack(&home, 1).unwrap(), "Docs2");
        assert_eq!(stored(&home)["folder_since"], json!({}));
        let _ = std::fs::remove_dir_all(&home);
    }
}
