//! The first-run setup (SetupView and JunoWindow's setup methods in juno/ui.py): which folders to search, the search
//! and picture models, and the shortcut with start at sign-in. It shows at the first run (setup not done and no
//! folder tracked) and from Settings → Run setup again; finishing or skipping marks setup_done in settings.json.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use juno_core::index::canonical;
use juno_core::models::{self, State};
use juno_core::settings::{save_changes, stored};
use serde_json::{json, Map, Value};
use slint::{ComponentHandle, ModelRc, SharedString, VecModel};

use crate::{settings_ui, Panel, Prefs, Setup, SetupFolder};

/// Step 1's rows, in this order, and those ticked at first (SETUP_FOLDERS, SETUP_TICKED).
const SETUP_FOLDERS: [&str; 4] = ["Documents", "Desktop", "Downloads", "Pictures"];
const SETUP_TICKED: [&str; 2] = ["Documents", "Desktop"];
const STEPS: [&str; 3] = ["What should Juno search?", "Search by meaning and pictures", "Open Juno from anywhere"];
const PICTURE_MODEL: &str = "embed-pictures";
/// A rough indexing rate for "About N minutes" (labelled "about"), shown above ESTIMATE_ABOVE files; above
/// LARGE_FOLDER, the chooser suggests starting with new files.
const FILES_PER_MINUTE: usize = 1250;
const ESTIMATE_ABOVE: usize = 2000;
const LARGE_FOLDER: usize = 20000;

struct Row {
    folder: PathBuf,
    name: String,
    ticked: bool,
    tracked: bool,
    count: Option<usize>,
}

#[derive(Default)]
struct State_ {
    showing: bool,
    step: usize,
    rows: Vec<Row>,
    /// counts from an earlier showing of setup are dropped
    generation: u64,
    only_new: bool,
    needs: Vec<&'static str>,
    pictures_state: Option<State>,
    download: bool,
    pictures: bool,
    start_login: bool,
    start_login_initial: bool,
    tried: bool,
}

thread_local! {
    static SETUP: RefCell<State_> = RefCell::default();
}

fn home() -> PathBuf {
    settings_ui::home()
}

pub fn showing() -> bool {
    SETUP.with_borrow(|s| s.showing)
}

/// Snapshots: put setup away between pictures, saving nothing.
pub fn put_away(ui: &Panel) {
    SETUP.with_borrow_mut(|s| s.showing = false);
    ui.set_in_setup(false);
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn tracked_folders(home: &Path) -> Vec<PathBuf> {
    stored(home).get("tracked_folders").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(PathBuf::from).collect()).unwrap_or_default()
}

/// ``inner`` is ``outer`` or inside it (paths.is_within).
fn within(inner: &Path, outer: &Path) -> bool {
    let (inner, outer) = (canonical(&inner.to_string_lossy()), canonical(&outer.to_string_lossy()));
    let outer = outer.trim_end_matches(['\\', '/']);
    inner == outer || inner.starts_with(&format!("{outer}\\")) || inner.starts_with(&format!("{outer}/"))
}

/// At start: a first run (setup not done, no folder tracked) opens in setup; a Juno that already tracks folders is
/// marked as set up, silently. True when setup shows.
pub fn start_if_needed(ui: &Panel) -> bool {
    let home = home();
    let s = stored(&home);
    if s.get("setup_done").and_then(Value::as_bool).unwrap_or(false) {
        return false;
    }
    if !tracked_folders(&home).is_empty() {
        let mut changes = Map::new();
        changes.insert("setup_done".into(), json!(true));
        let _ = save_changes(&home, &changes);
        choose_start_login(ui, true, true);
        return false;
    }
    start(ui);
    true
}

/// Shows setup from its first step (at the first run, or Settings → Run setup again).
pub fn start(ui: &Panel) {
    let home = home();
    let tracked = tracked_folders(&home);
    let found = juno_core::startup::suggested_folders();
    let mut rows = Vec::new();
    for name in SETUP_FOLDERS {
        if let Some((_, folder)) = found.iter().find(|(n, _)| *n == name) {
            let done = tracked.iter().any(|t| within(t, folder));
            rows.push(Row { folder: folder.clone(), name: name.into(), ticked: SETUP_TICKED.contains(&name) || done, tracked: done, count: None });
        }
    }
    for folder in &tracked {
        if !rows.iter().any(|r| canonical(&r.folder.to_string_lossy()) == canonical(&folder.to_string_lossy())) {
            let name = folder.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| folder.display().to_string());
            rows.push(Row { folder: folder.clone(), name, ticked: true, tracked: true, count: None });
        }
    }
    let s = stored(&home);
    let since = s.get("folder_since").and_then(Value::as_object).cloned().unwrap_or_default();
    let only_new = !tracked.is_empty()
        && tracked.iter().all(|t| since.keys().any(|k| canonical(k) == canonical(&t.to_string_lossy())));
    let configured = s.get("start_with_windows_configured").and_then(Value::as_bool).unwrap_or(false);
    let start_login = if configured { juno_core::startup::enabled(None) } else { true };
    let generation = SETUP.with_borrow_mut(|st| {
        st.generation += 1;
        *st = State_ {
            showing: true,
            step: 0,
            rows,
            generation: st.generation,
            only_new,
            needs: models::first_run_needs(&home),
            pictures_state: models::state(&home, PICTURE_MODEL),
            download: true,
            pictures: true,
            start_login,
            start_login_initial: start_login,
            tried: false,
        };
        st.generation
    });
    let untracked: Vec<(usize, PathBuf)> = SETUP.with_borrow(|st| st.rows.iter().enumerate().filter(|(_, r)| !r.tracked).map(|(i, r)| (i, r.folder.clone())).collect());
    for (i, folder) in untracked {
        count_later(ui, generation, i, folder);
    }
    crate::show_settings(ui, false);
    ui.set_in_setup(true);
    crate::expand(ui, true);
    render(ui);
}

/// Counts ``folder``'s files on a thread of its own, for row ``i`` of this showing of setup.
fn count_later(ui: &Panel, generation: u64, i: usize, folder: PathBuf) {
    let weak = ui.as_weak();
    let _ = std::thread::Builder::new().name("count files".into()).spawn(move || {
        let count = juno_core::indexer::count_files(&folder);
        let _ = weak.upgrade_in_event_loop(move |ui| {
            let fresh = SETUP.with_borrow_mut(|st| {
                if st.generation != generation || !st.showing {
                    return false;
                }
                if let Some(row) = st.rows.get_mut(i) {
                    row.count = Some(count);
                }
                true
            });
            if fresh {
                render(&ui);
            }
        });
    });
}

fn files_text(count: usize) -> String {
    let digits = count.to_string();
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(c);
    }
    format!("{grouped} file{}", if count == 1 { "" } else { "s" })
}

/// 'About 10 minutes' for indexing ``count`` files in full (estimate_text).
fn estimate_text(count: usize) -> String {
    let minutes = ((count as f64 / FILES_PER_MINUTE as f64).round() as usize).max(1);
    if minutes >= 90 {
        let hours = (minutes as f64 / 60.0).round() as usize;
        return format!("About {hours} hours");
    }
    format!("About {minutes} minute{}", if minutes == 1 { "" } else { "s" })
}

/// The "Everything in them" note for ``count`` files (None while counting) and whether to suggest new files only.
fn everything_note(count: Option<usize>) -> (String, bool) {
    let mut text = match count {
        None => "All files become searchable.".to_string(),
        Some(1) => "Its one file becomes searchable.".to_string(),
        Some(n) => format!("All {} become searchable.", files_text(n)),
    };
    if let Some(n) = count.filter(|n| *n > ESTIMATE_ABOVE) {
        text.push_str(&format!(" {}.", estimate_text(n)));
    }
    (text, count.is_some_and(|n| n > LARGE_FOLDER))
}

/// The keycaps of 'Ctrl+Alt+L'.
fn keys(hotkey: &str) -> Vec<SharedString> {
    hotkey.split('+').map(|k| SharedString::from(k.trim())).filter(|k| !k.is_empty()).collect()
}

/// Shows the current step from the state.
pub fn render(ui: &Panel) {
    if !showing() {
        return;
    }
    let home = home();
    let setup = ui.global::<Setup>();
    SETUP.with_borrow(|st| {
        setup.set_step(st.step as i32);
        ui.set_setup_title(STEPS[st.step].into());
        let folders: Vec<SetupFolder> = st
            .rows
            .iter()
            .map(|r| SetupFolder {
                name: r.name.clone().into(),
                path: r.folder.display().to_string().into(),
                count: if r.tracked { "Tracked".into() } else { r.count.map(files_text).unwrap_or_else(|| "counting…".into()).into() },
                ticked: r.ticked,
                tracked: r.tracked,
            })
            .collect();
        setup.set_folders(ModelRc::new(VecModel::from(folders)));
        let chosen: Vec<&Row> = st.rows.iter().filter(|r| r.ticked && !r.tracked).collect();
        let count = if chosen.iter().all(|r| r.count.is_some()) && !chosen.is_empty() { Some(chosen.iter().filter_map(|r| r.count).sum()) } else { None };
        let (note, large) = everything_note(count);
        setup.set_everything_note(note.into());
        setup.set_large_hint(large);
        setup.set_only_new(st.only_new);

        let size: u64 = st.needs.iter().map(|k| models::size_of(k)).sum();
        setup.set_meaning_ready(st.needs.is_empty());
        setup.set_download_title(format!("Download the search model ({}, once)", models::mb(size)).into());
        setup.set_download(st.download);
        let pictures_ready = st.pictures_state.as_ref().is_some_and(|p| p.r#where != "missing");
        setup.set_pictures_ready(pictures_ready);
        let picture_size = st.pictures_state.as_ref().map(|p| p.size).unwrap_or_else(|| models::size_of(PICTURE_MODEL));
        setup.set_pictures_title(format!("Download the picture search model ({}, once)", models::mb(picture_size)).into());
        setup.set_pictures(st.pictures);

        let hotkey = stored(&home).get("hotkey").and_then(Value::as_str).filter(|h| !h.is_empty()).map(String::from).unwrap_or_else(|| settings_ui::DEFAULT_HOTKEY.into());
        setup.set_keys(ModelRc::new(VecModel::from(keys(&hotkey))));
        ui.global::<Prefs>().set_hotkey(hotkey.into());
        setup.set_tried(st.tried);
        setup.set_start_login(st.start_login);

        setup.set_primary(
            match st.step {
                0 if chosen.is_empty() && !st.rows.iter().any(|r| r.tracked) => "Continue without folders",
                0 | 1 => "Continue",
                _ => "Start searching",
            }
            .into(),
        );
    });
    let hints = match SETUP.with_borrow(|st| st.step) {
        _ => vec![crate::hint("↵", true, "Continue"), crate::hint("Esc", false, "Finish later")],
    };
    ui.set_hints(ModelRc::new(VecModel::from(hints)));
}

/// Wires Setup's callbacks (once, at start).
pub fn install(ui: &Panel) {
    let setup = ui.global::<Setup>();
    let weak = ui.as_weak();
    let with = move |f: Box<dyn Fn(&Panel)>| {
        let weak = weak.clone();
        move || {
            if let Some(ui) = weak.upgrade() {
                f(&ui);
            }
        }
    };
    setup.on_forward(with(Box::new(forward)));
    setup.on_back(with(Box::new(|ui| {
        SETUP.with_borrow_mut(|st| st.step = st.step.saturating_sub(1));
        render(ui);
    })));
    setup.on_skip(with(Box::new(|ui| {
        choose_start_login(ui, true, true);
        finish_setup(ui);
    })));
    setup.on_add_folder(with(Box::new(add_folder)));
    let weak = ui.as_weak();
    setup.on_tick({
        let weak = weak.clone();
        move |i, on| {
            SETUP.with_borrow_mut(|st| {
                if let Some(row) = st.rows.get_mut(i as usize).filter(|r| !r.tracked) {
                    row.ticked = on;
                }
            });
            if let Some(ui) = weak.upgrade() {
                render(&ui);
            }
        }
    });
    setup.on_choose_only_new({
        let weak = weak.clone();
        move |on| {
            SETUP.with_borrow_mut(|st| st.only_new = on);
            if let Some(ui) = weak.upgrade() {
                render(&ui);
            }
        }
    });
    setup.on_set_download({
        let weak = weak.clone();
        move |on| {
            SETUP.with_borrow_mut(|st| {
                st.download = on;
                if !on {
                    st.pictures = false; // pictures need search by meaning
                }
            });
            if let Some(ui) = weak.upgrade() {
                render(&ui);
            }
        }
    });
    setup.on_set_pictures({
        let weak = weak.clone();
        move |on| {
            SETUP.with_borrow_mut(|st| {
                st.pictures = on;
                if on {
                    st.download = true;
                }
            });
            if let Some(ui) = weak.upgrade() {
                render(&ui);
            }
        }
    });
    setup.on_set_start_login({
        let weak = weak.clone();
        move |on| {
            SETUP.with_borrow_mut(|st| st.start_login = on);
            if let Some(ui) = weak.upgrade() {
                render(&ui);
            }
        }
    });
}

fn add_folder(ui: &Panel) {
    crate::dialogs::pick_folder(ui, "Choose a folder for Juno to search", |ui, folder| {
        let folder = dunce::canonicalize(&folder).unwrap_or(folder);
        let home = home();
        // the checks Settings makes when a folder is added
        for tracked in tracked_folders(&home) {
            if within(&folder, &tracked) || within(&tracked, &folder) {
                let name = tracked.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                ui.global::<Prefs>().set_notice(format!("Juno already tracks {name}, which overlaps this folder").into());
                return;
            }
        }
        let added = SETUP.with_borrow_mut(|st| {
            if let Some(row) = st.rows.iter_mut().find(|r| canonical(&r.folder.to_string_lossy()) == canonical(&folder.to_string_lossy())) {
                row.ticked = true;
                return None;
            }
            let name = folder.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| folder.display().to_string());
            st.rows.push(Row { folder: folder.clone(), name, ticked: true, tracked: false, count: None });
            Some((st.generation, st.rows.len() - 1))
        });
        if let Some((generation, i)) = added {
            count_later(ui, generation, i, folder);
        }
        render(ui);
    });
}

fn forward(ui: &Panel) {
    let step = SETUP.with_borrow(|st| st.step);
    match step {
        0 => {
            track_chosen(ui);
            SETUP.with_borrow_mut(|st| st.step = 1);
        }
        1 => {
            let home = home();
            let (download, pictures, needs, pictures_state) =
                SETUP.with_borrow(|st| (st.download, st.pictures, st.needs.clone(), st.pictures_state.clone()));
            let mut changes = Map::new();
            changes.insert("model_download_asked".into(), json!(true));
            if pictures {
                changes.insert("picture_search".into(), json!(true));
            }
            let _ = save_changes(&home, &changes);
            if download {
                for key in needs {
                    settings_ui::start_download(ui, key);
                }
            }
            if pictures && pictures_state.is_some_and(|p| p.r#where == "missing" && p.downloadable) {
                settings_ui::start_download(ui, PICTURE_MODEL);
            }
            SETUP.with_borrow_mut(|st| st.step = 2);
        }
        _ => {
            let (on, initial) = SETUP.with_borrow(|st| (st.start_login, st.start_login_initial));
            let configured = stored(&home()).get("start_with_windows_configured").and_then(Value::as_bool).unwrap_or(false);
            if !configured || on != initial {
                choose_start_login(ui, on, false);
            }
            finish_setup(ui);
            return;
        }
    }
    render(ui);
}

/// Step 1's Continue: tracks the ticked folders ("only new files" when chosen); one indexing run for them all.
fn track_chosen(ui: &Panel) {
    let home = home();
    let (chosen, only_new) = SETUP.with_borrow(|st| (st.rows.iter().filter(|r| r.ticked && !r.tracked).map(|r| r.folder.clone()).collect::<Vec<_>>(), st.only_new));
    let mut tracked = 0;
    for folder in chosen {
        match settings_ui::track(&home, &folder, only_new.then(now)) {
            Ok(()) => {
                tracked += 1;
                SETUP.with_borrow_mut(|st| {
                    if let Some(row) = st.rows.iter_mut().find(|r| r.folder == folder) {
                        row.tracked = true;
                    }
                });
            }
            Err(problem) => ui.global::<Prefs>().set_notice(problem.into()),
        }
    }
    if tracked > 0 {
        settings_ui::folders_changed();
    }
}

/// Start Juno at sign-in (on) or not; ``keep_existing``: only when it was never settled. Written off the UI thread.
fn choose_start_login(_ui: &Panel, on: bool, keep_existing: bool) {
    let home = home();
    if keep_existing && stored(&home).get("start_with_windows_configured").and_then(Value::as_bool).unwrap_or(false) {
        return;
    }
    let mut changes = Map::new();
    changes.insert("start_with_windows_configured".into(), json!(true));
    let _ = save_changes(&home, &changes);
    let _ = std::thread::Builder::new().name("sign-in shortcut".into()).spawn(move || {
        let result = if on { juno_core::startup::enable(None).map(|_| ()) } else { juno_core::startup::disable(None) };
        if let Err(error) = result {
            eprintln!("Could not change start with Windows: {error}");
        }
    });
}

/// Setup finished or skipped: never shown by itself again; search with the cursor in the box.
fn finish_setup(ui: &Panel) {
    let mut changes = Map::new();
    changes.insert("setup_done".into(), json!(true));
    let _ = save_changes(&home(), &changes);
    SETUP.with_borrow_mut(|st| {
        st.showing = false;
        st.generation += 1;
    });
    ui.set_in_setup(false);
    ui.set_hints(ModelRc::new(VecModel::from(crate::mode_hints(ui.get_asking()))));
    crate::expand(ui, ui.get_asking());
    ui.invoke_focus_search();
    crate::refresh_status(ui);
}

/// Shows ``step`` as it is (snapshots).
pub fn show_step(ui: &Panel, step: usize) {
    SETUP.with_borrow_mut(|st| st.step = step.min(2));
    render(ui);
}

/// The shortcut was pressed: while step 3 shows, it ticks the keycaps instead of hiding the panel (true).
pub fn shortcut_pressed(ui: &Panel) -> bool {
    let on_step_3 = SETUP.with_borrow(|st| st.showing && st.step == 2);
    if on_step_3 {
        SETUP.with_borrow_mut(|st| st.tried = true);
        render(ui);
    }
    on_step_3
}

/// The shortcut changed (Settings or step 3): it has not been tried yet.
pub fn hotkey_changed(ui: &Panel) {
    SETUP.with_borrow_mut(|st| st.tried = false);
    render(ui);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_estimates_read_as_python_writes_them() {
        assert_eq!(files_text(1), "1 file");
        assert_eq!(files_text(1234567), "1,234,567 files");
        assert_eq!(estimate_text(100), "About 1 minute");
        assert_eq!(estimate_text(12500), "About 10 minutes");
        assert_eq!(estimate_text(200000), "About 3 hours");
        assert_eq!(everything_note(None), ("All files become searchable.".into(), false));
        assert_eq!(everything_note(Some(1)), ("Its one file becomes searchable.".into(), false));
        assert_eq!(everything_note(Some(2500)), ("All 2,500 files become searchable. About 2 minutes.".into(), false));
        assert!(everything_note(Some(25000)).1);
        let caps: Vec<String> = keys("Ctrl+Alt+L").iter().map(|k| k.to_string()).collect();
        assert_eq!(caps, ["Ctrl", "Alt", "L"]);
    }
}
