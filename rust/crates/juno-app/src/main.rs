//! Juno's panel in Rust (milestone 2 of docs/RUST_REWRITE.md): the search bar, results grouped as the Python app
//! groups them, the preview, the shortcut and the tray icon. Searches run on a worker thread over juno-core:
//! keyword matches show at once, and meaning matches join them when the query's vector arrives from the llama.cpp
//! search server (a thread of its own asks for it, so typing never waits for a server).
//!
//!   juno [--home DIR] [--hidden]            run (the panel opens at once unless --hidden)
//!   juno --startup [--home DIR]             as Windows starts it at sign-in: hidden, and the index catches up after 15 s
//!   juno --snapshot DIR [--home DIR]        draw each state in both themes to PNG files, then quit
//!   juno --measure FILE [--home DIR]        write start-up timings to FILE, then quit after a few seconds
//!   juno --mcp [--home DIR]                 serve search_files, read_passage and search_code to other AI tools (stdio)
//!
//! Tab switches the panel between search and Ask Juno (ask.rs). The index catches up after start and whenever the
//! tracked folders change (indexing.rs, juno-core's watcher).
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

slint::include_modules!();

mod ask;
mod dialogs;
mod indexing;
mod settings_ui;
mod setup_ui;
mod tools_ui;
mod updates;

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use juno_core::embed::{Embedder, Ready};
use juno_core::runtime::Runtime;
use juno_core::{data_home, Excerpt, Index, SearchOptions, SearchResult, Settings};
use regex::Regex;
use slint::winit_030::{winit, WinitWindowAccessor, EventResult};
use slint::{Color, ComponentHandle, ModelRc, SharedString, Timer, TimerMode, VecModel};

const PANEL_W: f32 = 780.0;
const MARGIN: f32 = 46.0;
const HEADER_H: f32 = 28.0;
const ROW_H: f32 = 46.0;
const LIMIT: usize = 24; // as the Python panel asks
const EXCERPT_CHARS: usize = 2400;

enum Job {
    Search(u64, String),
    /// A query's vector (or why there is none), from the meaning thread.
    Meaning(u64, String, Result<Vec<f32>, String>),
    Excerpt(u64, String, i64),
    /// An indexing run finished: open the index if it was not there yet, and count its files again.
    Refresh,
}

#[derive(Default)]
struct State {
    generation: u64,
    query: String,
    found: Vec<SearchResult>,
    /// What the list shows, in order: the items keyboard selection moves through.
    shown: Vec<SearchResult>,
    places: Vec<(f32, f32)>,
    weak_open: bool,
    selected: i32,
    excerpt_generation: u64,
    /// The search whose results the list shows (a meaning update of that search keeps the selection).
    presented: u64,
    open: bool,
    jobs: Option<mpsc::Sender<Job>>,
    /// The data folder whose star.json decides on offer_star (none in snapshots and measurements).
    star_home: Option<PathBuf>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
    /// An indexing run is reporting in the footer (the file count waits until it is over).
    static INDEXING: Cell<bool> = const { Cell::new(false) };
}

fn send(job: Job) {
    STATE.with_borrow(|s| {
        if let Some(jobs) = &s.jobs {
            let _ = jobs.send(job);
        }
    });
}

// ------------------------------------------------------------------ the worker

/// Runs searches and reads excerpts off the UI thread. When the user types faster than search, only the newest
/// query is run. ``meaning``: where queries go for their vectors (None: meaning search is off or unavailable).
fn worker(settings: Settings, jobs: mpsc::Receiver<Job>, meaning: Option<mpsc::Sender<(u64, String)>>, ui: slint::Weak<Panel>) {
    let mut index = Index::open(&settings);
    let count = |index: &Result<Index, _>| match index {
        Ok(index) => {
            let n = index.file_count();
            format!("{n} file{}", if n == 1 { "" } else { "s" })
        }
        Err(_) => String::new(),
    };
    let status = count(&index);
    let _ = ui.upgrade_in_event_loop(move |ui| ui.set_status(status.into()));
    let options = SearchOptions { limit: LIMIT, include_weak: true, ..SearchOptions::default() };
    let mut latest = 0u64;
    while let Ok(first) = jobs.recv() {
        let (mut search, mut vector, mut excerpt, mut refresh) = (None, None, None, false);
        for job in std::iter::once(first).chain(jobs.try_iter()) {
            match job {
                Job::Refresh => refresh = true,
                Job::Search(..) => search = Some(job),
                Job::Meaning(..) => vector = Some(job),
                Job::Excerpt(..) => excerpt = Some(job),
            }
        }
        if refresh {
            if index.is_err() {
                index = Index::open(&settings);
            }
            let status = count(&index);
            let _ = ui.upgrade_in_event_loop(move |ui| {
                if !INDEXING.with(Cell::get) {
                    ui.set_status(status.into());
                }
            });
        }
        if let Some(Job::Search(generation, query)) = search {
            latest = generation;
            let found = match &index {
                Ok(index) => index.search(&query, &options, None).map_err(|e| e.to_string()),
                Err(error) => Err(error.to_string()),
            };
            match (&meaning, &found) {
                (Some(meaning), Ok(results)) => {
                    let _ = meaning.send((generation, query.clone()));
                    // Keyword matches show now; a list with no strong match waits for meaning (it would flash
                    // "No results" first for a question like "trouble sleeping").
                    if results.iter().any(|r| !r.weak) {
                        let _ = ui.upgrade_in_event_loop(move |ui| show_results(&ui, generation, query, found, false));
                    }
                }
                _ => {
                    let _ = ui.upgrade_in_event_loop(move |ui| show_results(&ui, generation, query, found, false));
                }
            }
        }
        if let Some(Job::Meaning(generation, query, vector)) = vector {
            if generation == latest {
                let ready = Ready { query: query.clone(), vector };
                let found = match &index {
                    Ok(index) => index.search(&query, &options, Some(&ready)).map_err(|e| e.to_string()),
                    Err(error) => Err(error.to_string()),
                };
                let _ = ui.upgrade_in_event_loop(move |ui| show_results(&ui, generation, query, found, true));
            }
        }
        if let Some(Job::Excerpt(generation, path, segment)) = excerpt {
            let text = match &index {
                Ok(index) => index.excerpt(&path, Some(segment), EXCERPT_CHARS),
                Err(error) => Err(error.to_string()),
            };
            let _ = ui.upgrade_in_event_loop(move |ui| show_excerpt(&ui, generation, text));
        }
    }
}

/// Asks the search server for each query's vector (only the newest of those waiting) and hands it to the worker.
/// Starts or finds the server first, so the first search after launch rarely waits for it. Settings are read at each
/// query: search by meaning turned off answers at once without a vector, and a search model downloaded while Juno
/// runs is used from the next search (missing, it is looked for again at most every few seconds).
fn meaning_thread(home: PathBuf, runtime: std::sync::Arc<Runtime>, queries: mpsc::Receiver<(u64, String)>, worker: mpsc::Sender<Job>) {
    let make = |settings: &Settings| Embedder::from_settings(settings, runtime.clone()).filter(|e| e.available().is_none());
    let mut embedder = make(&Settings::load(&home));
    if let Some(embedder) = &embedder {
        let _ = embedder.runtime.wake();
    }
    let mut looked = Instant::now();
    while let Ok(first) = queries.recv() {
        let (generation, query) = queries.try_iter().last().unwrap_or(first);
        let settings = Settings::load(&home);
        let vector = if !settings.embed_enabled {
            embedder = None;
            Err("search by meaning is off".to_string())
        } else {
            if embedder.is_none() && looked.elapsed() >= Duration::from_secs(5) {
                looked = Instant::now();
                embedder = make(&settings);
            }
            match &embedder {
                Some(e) => {
                    let found = e.embed_query(&query).map(|v| v.into_iter().map(|x| x as f32).collect());
                    if found.is_err() && e.available().is_some() {
                        embedder = None; // its model or engine went away
                    }
                    found
                }
                None => Err("the search model is not on this PC".to_string()),
            }
        };
        if worker.send(Job::Meaning(generation, query, vector)).is_err() {
            break;
        }
    }
}

// ------------------------------------------------------------------ results

static MARKUP: LazyLock<[Regex; 3]> = LazyLock::new(|| {
    [
        Regex::new(r"(^|\s)#{1,6}\s+").unwrap(),
        Regex::new(r"\*\*|__|`+").unwrap(),
        Regex::new(r"(?:\s*\|\s*)+").unwrap(),
    ]
});

/// A row's second line: where it sits, then the matching text, without Markdown marks (result_subtitle in Python).
fn subtitle(result: &SearchResult) -> String {
    let mut location = result.location.as_str();
    if ["line ", "lines ", "paragraph ", "paragraphs "].iter().any(|p| location.starts_with(p)) {
        location = "";
    }
    let [heading, marks, pipes] = &*MARKUP;
    let text = heading.replace_all(&result.snippet, "$1 ");
    let text = marks.replace_all(&text, " ");
    let text = pipes.replace_all(&text, " · ");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let text = text.trim_matches(|c| c == ' ' || c == '·');
    [location, text].iter().filter(|p| !p.is_empty()).copied().collect::<Vec<_>>().join(" — ")
}

const IMAGES: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"];
const VIDEOS: &[&str] = &["mp4", "mkv", "mov", "avi", "webm", "m4v", "wmv", "mpeg", "mpg"];
const GROUPS: [&str; 6] = ["Documents", "PDF Documents", "Presentations", "Spreadsheets", "Images", "Videos"];

fn group(file_type: &str) -> &'static str {
    match file_type {
        "pdf" => "PDF Documents",
        "pptx" => "Presentations",
        "xlsx" | "csv" => "Spreadsheets",
        t if IMAGES.contains(&t) => "Images",
        t if VIDEOS.contains(&t) => "Videos",
        _ => "Documents",
    }
}

/// A file type's badge: its extension and a colour.
fn badge(file_type: &str) -> (SharedString, Color) {
    let rgb = |r, g, b| Color::from_rgb_u8(r, g, b);
    let tint = match file_type {
        "pdf" => rgb(229, 72, 77),
        "doc" | "docx" | "rtf" | "odt" => rgb(59, 130, 246),
        "ppt" | "pptx" | "key" => rgb(234, 108, 40),
        "xls" | "xlsx" | "csv" | "ods" => rgb(34, 165, 89),
        "html" | "htm" | "xml" => rgb(232, 93, 58),
        "json" | "yaml" | "yml" | "toml" | "ini" => rgb(202, 150, 20),
        "py" | "rs" | "js" | "ts" | "java" | "c" | "cpp" | "h" | "cs" | "go" | "rb" | "php" | "sh" | "ps1" => rgb(99, 102, 241),
        t if IMAGES.contains(&t) => rgb(168, 85, 247),
        t if VIDEOS.contains(&t) => rgb(219, 39, 119),
        _ => rgb(128, 128, 142),
    };
    let label: String = if file_type.is_empty() { "FILE".into() } else { file_type.to_uppercase().chars().take(4).collect() };
    (label.into(), tint)
}

fn meta(result: &SearchResult) -> String {
    let size = result.size;
    let nice = if size >= 1024 { format!("{:.0} KB", size as f64 / 1024.0) } else { format!("{size} bytes") };
    let date: String = result.modified.chars().take(10).collect();
    [result.file_type.to_uppercase(), nice, result.location.clone(), date]
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join(" · ")
}

/// ``refined``: the same query again with meaning matches; the selected file stays selected if it is still there.
fn show_results(ui: &Panel, generation: u64, query: String, found: Result<Vec<SearchResult>, String>, refined: bool) {
    let current = STATE.with_borrow_mut(|s| {
        if generation != s.generation {
            return None;
        }
        if query != s.query {
            s.weak_open = false;
        }
        let update = refined && s.presented == generation;
        s.presented = generation;
        s.query = query;
        match found {
            Ok(found) => {
                s.found = found;
                ui.set_message("".into());
            }
            Err(error) => {
                s.found.clear();
                ui.set_message(error.into());
            }
        }
        Some(update)
    });
    if let Some(update) = current {
        present(ui, !update);
    }
}

/// Lays the found results out as the Python panel does: the top hit, then each kind of file under its heading, then
/// the weaker matches when asked for; one row per file.
fn present(ui: &Panel, fresh: bool) {
    let select = STATE.with_borrow_mut(|s| {
        let previous = (s.selected >= 0).then(|| s.shown.get(s.selected as usize).map(|r| r.path.clone())).flatten();
        let mut seen = std::collections::HashSet::new();
        let unique: Vec<&SearchResult> = s.found.iter().filter(|r| seen.insert(r.path.as_str())).collect();
        let strong: Vec<&SearchResult> = unique.iter().copied().filter(|r| !r.weak).collect();
        let weak: Vec<&SearchResult> = unique.iter().copied().filter(|r| r.weak).collect();
        if !ui.get_message().is_empty() && s.found.is_empty() {
            // an error message is showing
        } else if strong.is_empty() && !weak.is_empty() && !s.weak_open {
            let n = weak.len();
            ui.set_message(format!("No strong matches for “{}”", s.query).into());
            ui.set_message_action(format!("Show {n} weaker match{}", if n == 1 { "" } else { "es" }).into());
        } else if strong.is_empty() && weak.is_empty() {
            ui.set_message(format!("No results for “{}”", s.query).into());
            ui.set_message_action("".into());
        } else {
            ui.set_message("".into());
            ui.set_message_action("".into());
        }
        let mut sections: Vec<(&str, Vec<&SearchResult>)> = vec![];
        if let Some(first) = strong.first() {
            sections.push(("Top Hit", vec![*first]));
        }
        for name in GROUPS {
            let members: Vec<&SearchResult> = strong.iter().skip(1).copied().filter(|r| group(&r.file_type) == name).collect();
            if !members.is_empty() {
                sections.push((name, members));
            }
        }
        if s.weak_open && !weak.is_empty() {
            sections.push(("Weaker matches", weak.clone()));
        }
        let (mut rows, mut shown, mut places, mut top) = (vec![], vec![], vec![], 0.0f32);
        for (name, members) in sections {
            let height = if top == 0.0 { HEADER_H - 6.0 } else { HEADER_H };
            rows.push(Row {
                header: true,
                title: name.to_uppercase().into(),
                item: -1,
                top: top,
                height: height,
                ..Row::default()
            });
            top += height;
            for result in members {
                let (label, tint) = badge(&result.file_type);
                rows.push(Row {
                    header: false,
                    title: result.filename.clone().into(),
                    subtitle: subtitle(result).into(),
                    right: result.folder.split(" › ").skip(1).collect::<Vec<_>>().join(" › ").into(),
                    badge: label,
                    badge_color: tint,
                    weak: result.weak,
                    item: shown.len() as i32,
                    top: top,
                    height: ROW_H,
                });
                places.push((top, top + ROW_H));
                shown.push((*result).clone());
                top += ROW_H;
            }
        }
        s.shown = shown;
        s.places = places;
        ui.set_rows(ModelRc::new(VecModel::from(rows)));
        ui.set_rows_height(top);
        let before = previous.as_deref();
        let keep = if fresh {
            0
        } else {
            before.and_then(|p| s.shown.iter().position(|r| r.path == p)).map(|i| i as i32).unwrap_or(0)
        };
        s.selected = -1;
        (!s.shown.is_empty()).then_some(keep)
    });
    if fresh {
        ui.invoke_scroll_top();
    }
    let has_query = STATE.with_borrow(|s| !s.query.trim().is_empty());
    expand(ui, has_query);
    match select {
        Some(item) => choose(ui, item),
        None => {
            ui.set_selected(-1);
            ui.set_preview(Preview::default());
        }
    }
}

/// Selects shown item ``item``: highlights it, scrolls it into view and fills the preview.
fn choose(ui: &Panel, item: i32) {
    let picked = STATE.with_borrow_mut(|s| {
        if item < 0 || item as usize >= s.shown.len() || item == s.selected {
            return None;
        }
        s.selected = item;
        s.excerpt_generation += 1;
        let result = s.shown[item as usize].clone();
        Some((result, s.places[item as usize], s.excerpt_generation))
    });
    let Some((result, (top, bottom), generation)) = picked else { return };
    ui.set_selected(item);
    ui.invoke_show_row(top, bottom);
    let (label, tint) = badge(&result.file_type);
    ui.set_preview(Preview {
        shown: true,
        title: result.filename.clone().into(),
        meta: meta(&result).into(),
        text: ui.get_preview().text, // kept until the new text is read (a few ms): no flash of an empty card
        badge: label,
        badge_color: tint,
    });
    send(Job::Excerpt(generation, result.path.clone(), result.segment_id));
}

fn show_excerpt(ui: &Panel, generation: u64, text: Result<Excerpt, String>) {
    if STATE.with_borrow(|s| s.excerpt_generation) != generation {
        return;
    }
    let mut preview = ui.get_preview();
    preview.text = match text {
        Ok(excerpt) => {
            let mut text = excerpt.text.trim().to_string();
            if excerpt.truncated {
                text.push('…');
            }
            text.into()
        }
        Err(error) => error.into(),
    };
    ui.set_preview(preview);
}

fn edited(ui: &Panel, text: &str) {
    ui.set_star(false);
    if ui.get_asking() {
        return;
    }
    let generation = STATE.with_borrow_mut(|s| {
        s.generation += 1;
        s.generation
    });
    if text.trim().is_empty() {
        STATE.with_borrow_mut(|s| {
            s.query.clear();
            s.found.clear();
            s.shown.clear();
        });
        expand(ui, false);
        return;
    }
    send(Job::Search(generation, text.to_string()));
}

// ------------------------------------------------------------------ the window

/// Grows the panel to full height (results, a message) or back to the bar. The window grows at once and shrinks
/// after the panel's animation, so the panel never draws outside it.
fn expand(ui: &Panel, tall: bool) {
    if tall {
        ui.set_tall(true);
        ui.set_expanded(true);
    } else if ui.get_expanded() {
        ui.set_expanded(false);
        let weak = ui.as_weak();
        Timer::single_shot(Duration::from_millis(260), move || {
            if let Some(ui) = weak.upgrade() {
                if !ui.get_expanded() {
                    ui.set_tall(false);
                }
            }
        });
    }
}

fn hint(key: &str, symbol: bool, label: &str) -> Hint {
    Hint { key: key.into(), symbol, label: label.into() }
}

fn mode_hints(asking: bool) -> Vec<Hint> {
    if asking {
        vec![hint("↵", true, "Ask"), hint("⇥", true, "Search"), hint("Ctrl+N", false, "New chat"), hint("Ctrl+,", false, "Settings"), hint("Esc", false, "Close")]
    } else {
        vec![hint("↵", true, "Open"), hint("⇥", true, "Ask Juno"), hint("Ctrl+,", false, "Settings"), hint("Esc", false, "Close")]
    }
}

/// Search ⇄ Ask Juno. Each mode keeps what was typed in the bar.
fn switch_mode(ui: &Panel, asking: bool) {
    if ui.get_asking() == asking {
        return;
    }
    ui.set_star(false);
    let typed = ui.get_query().to_string();
    let restore = ask::ASK.with_borrow_mut(|a| a.as_mut().map(|a| std::mem::replace(&mut a.other_text, typed))).unwrap_or_default();
    ui.set_asking(asking);
    ui.set_query(restore.clone().into());
    ui.set_hints(ModelRc::new(VecModel::from(mode_hints(asking))));
    if asking {
        expand(ui, true);
    } else {
        edited(ui, &restore);
        if restore.trim().is_empty() {
            expand(ui, false);
        }
    }
    ui.invoke_focus_search();
}

fn with_window<T>(ui: &Panel, f: impl FnOnce(&winit::window::Window) -> T) -> Option<T> {
    ui.window().with_winit_window(f)
}

/// Puts the panel near the top of the screen the pointer is on, centred, as the Python app does (17 % down). Asked of
/// Windows directly: the native window may not exist yet when the panel is first shown.
fn place(ui: &Panel) {
    if let Some((left, top, width, height, scale)) = pointer_screen() {
        let x = left + ((width as f32 - (PANEL_W + 2.0 * MARGIN) * scale) / 2.0) as i32;
        let y = top + (height as f32 * 0.17 - MARGIN * scale) as i32;
        ui.window().set_position(slint::PhysicalPosition::new(x, y));
    }
}

/// The screen under the pointer: left, top, width and height in device pixels, and its scale.
#[cfg(windows)]
fn pointer_screen() -> Option<(i32, i32, i32, i32, f32)> {
    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct MonitorInfo {
        size: u32,
        monitor: Rect,
        work: Rect,
        flags: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: i32,
        y: i32,
    }
    #[link(name = "user32")]
    extern "system" {
        fn GetCursorPos(point: *mut Point) -> i32;
        fn MonitorFromPoint(point: Point, flags: u32) -> isize;
        fn GetMonitorInfoW(monitor: isize, info: *mut MonitorInfo) -> i32;
    }
    #[link(name = "shcore")]
    extern "system" {
        fn GetDpiForMonitor(monitor: isize, kind: u32, x: *mut u32, y: *mut u32) -> i32;
    }
    unsafe {
        let mut point = Point::default();
        GetCursorPos(&mut point);
        let monitor = MonitorFromPoint(point, 2); // the nearest screen
        let mut info = MonitorInfo { size: std::mem::size_of::<MonitorInfo>() as u32, ..Default::default() };
        if monitor == 0 || GetMonitorInfoW(monitor, &mut info) == 0 {
            return None;
        }
        let (mut dpi, mut _y) = (96u32, 96u32);
        GetDpiForMonitor(monitor, 0, &mut dpi, &mut _y);
        let r = info.monitor;
        Some((r.left, r.top, r.right - r.left, r.bottom - r.top, dpi as f32 / 96.0))
    }
}

#[cfg(not(windows))]
fn pointer_screen() -> Option<(i32, i32, i32, i32, f32)> {
    None
}

fn show_panel(ui: &Panel) {
    STATE.with_borrow_mut(|s| s.open = true);
    place(ui);
    let _ = ui.show();
    with_window(ui, |w| w.focus_window());
    ui.set_appear(true);
    ui.invoke_focus_search();
    offer_star(ui);
}

/// The line that asks for a star, when it is due (juno-core::star): a moment after the panel opens, and only while
/// nothing has been typed or opened since. It goes with the first key, a click, or the panel.
fn offer_star(ui: &Panel) {
    let Some(home) = STATE.with_borrow(|s| s.star_home.clone()) else { return };
    if !juno_core::star::due(&home) {
        return;
    }
    let (weak, before) = (ui.as_weak(), ui.get_query());
    Timer::single_shot(Duration::from_millis(900), move || {
        let Some(ui) = weak.upgrade() else { return };
        let quiet = STATE.with_borrow(|s| s.open) && ui.get_query() == before && !ui.get_asking() && !ui.get_in_settings() && !ui.get_in_setup();
        if quiet && !ui.get_star() && juno_core::star::due(&home) && juno_core::star::shown(&home) {
            ui.set_star(true);
        }
    });
}

/// A file was opened from Juno (counted for offer_star).
fn count_use() {
    if let Some(home) = STATE.with_borrow(|s| s.star_home.clone()) {
        juno_core::star::used(&home);
    }
}

fn hide_panel(ui: &Panel) {
    if !STATE.with_borrow(|s| s.open) {
        return;
    }
    STATE.with_borrow_mut(|s| s.open = false);
    ui.set_appear(false);
    ui.set_star(false);
    let weak = ui.as_weak();
    Timer::single_shot(Duration::from_millis(130), move || {
        if let Some(ui) = weak.upgrade() {
            if !STATE.with_borrow(|s| s.open) {
                let _ = ui.hide();
            }
        }
    });
}

fn toggle(ui: &Panel) {
    if STATE.with_borrow(|s| s.open) {
        hide_panel(ui);
    } else {
        show_panel(ui);
    }
}

fn item_path(item: i32) -> Option<String> {
    STATE.with_borrow(|s| s.shown.get(usize::try_from(item).ok()?).map(|r| r.path.clone()))
}

fn open_file(path: &str) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer.exe").arg(path).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("open").arg(path).spawn();
    }
}

fn reveal_file(path: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("explorer.exe").raw_arg(format!("/select,\"{path}\"")).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("open").args(["-R", path]).spawn();
    }
}

// ------------------------------------------------------------------ shortcut and tray

/// 'Ctrl+Alt+L' (as Settings shows it) in global-hotkey's spelling: 'control+alt+KeyL'.
fn hotkey_spelling(text: &str) -> String {
    text.split('+')
        .map(|part| {
            let part = part.trim();
            match part.to_lowercase().as_str() {
                "ctrl" | "control" => "control".to_string(),
                "alt" | "option" => "alt".to_string(),
                "shift" => "shift".to_string(),
                "win" | "meta" | "cmd" | "super" => "super".to_string(),
                _ if part.chars().count() == 1 && part.chars().all(|c| c.is_ascii_alphabetic()) => format!("Key{}", part.to_uppercase()),
                _ if part.chars().count() == 1 && part.chars().all(|c| c.is_ascii_digit()) => format!("Digit{part}"),
                _ => part.to_string(),
            }
        })
        .collect::<Vec<_>>()
        .join("+")
}

fn tray_icon_image() -> Option<tray_icon::Icon> {
    let image = image::load_from_memory(include_bytes!("../../../../juno/assets/juno.png")).ok()?;
    let small = image.resize(32, 32, image::imageops::FilterType::Lanczos3).to_rgba8();
    let (w, h) = small.dimensions();
    tray_icon::Icon::from_rgba(small.into_raw(), w, h).ok()
}

// ------------------------------------------------------------------ snapshots and timings

/// Draws each state in both themes and saves them (on white, as the Python screenshots are) in ``folder``.
fn snapshots(ui: &Panel, folder: PathBuf) {
    std::fs::create_dir_all(&folder).ok();
    let steps: Vec<(&str, &str, &str)> = vec![
        ("dark", "1_empty", ""),
        ("dark", "2_results", "inv"),
        ("dark", "3_words", "invoice total due"),
        ("dark", "4_none", "bankers algorithm"),
        ("light", "1_empty", ""),
        ("light", "2_results", "inv"),
        ("light", "3_words", "invoice total due"),
        ("light", "4_none", "bankers algorithm"),
    ];
    const SETUP_STEPS: [&str; 3] = ["12_setup_folders", "13_setup_models", "14_setup_shortcut"];
    const PAGES: [&str; 7] = ["7_settings_general", "8_settings_folders", "9_settings_search", "10_settings_ask", "15_settings_tools", "11_settings_advanced", "16_settings_keys"];
    let steps: Vec<(&str, &str, &str)> =
        steps.into_iter().flat_map(|step| match step.1 {
            "4_none" => {
                let mut more = vec![step, (step.0, "17_star_results", "inv"), (step.0, "18_star", ""), (step.0, "5_ask", ""), (step.0, "6_answer", "")];
                more.extend(PAGES.iter().map(|page| (step.0, *page, "")));
                more.extend(SETUP_STEPS.iter().map(|page| (step.0, *page, "")));
                more
            }
            _ => vec![step],
        }).collect();
    let steps_named: Vec<(String, String)> = steps.iter().map(|(t, n, _)| (t.to_string(), n.to_string())).collect();
    let at = Rc::new(Cell::new(0usize));
    let timer = Rc::new(Timer::default());
    let weak = ui.as_weak();
    let keep = timer.clone();
    let prepare = move |ui: &Panel, step: usize| {
        let (theme, name, query) = steps[step];
        ui.global::<Theme>().set_choice(theme.into());
        if let Some(step) = SETUP_STEPS.iter().position(|p| *p == name) {
            if step == 0 {
                setup_ui::start(ui);
            }
            setup_ui::show_step(ui, step); // without Continue: nothing is tracked or downloaded
            return;
        }
        setup_ui::put_away(ui);
        if let Some(page) = PAGES.iter().position(|p| *p == name) {
            show_settings(ui, true);
            ui.global::<Prefs>().set_to_keys(page == 6);
            ui.global::<Prefs>().set_page(page.min(5) as i32);
            return;
        }
        show_settings(ui, false);
        switch_mode(ui, name.contains("ask") || name.contains("answer"));
        // JUNO_SNAPSHOT_ASK (development): a real answer from the chat model in dark, the saved chat reopened in light
        let live = std::env::var("JUNO_SNAPSHOT_ASK").ok().filter(|q| !q.is_empty());
        match (name, &live) {
            ("6_answer", Some(question)) if theme == "dark" => ask::submit(ui, question),
            ("6_answer", Some(_)) => ask::open_saved(ui),
            ("6_answer", None) => ask::demo(ui),
            ("5_ask", Some(_)) => ask::new_chat(ui),
            _ => ask::clear_demo(ui),
        }
        if !ui.get_asking() {
            ui.set_query(query.into());
            edited(ui, query);
            ui.set_star(name.contains("star"));
        }
    };
    prepare(ui, 0);
    timer.start(TimerMode::Repeated, Duration::from_millis(600), move || {
        let _ = &keep;
        let Some(ui) = weak.upgrade() else { return };
        let step = at.get();
        if ui.get_busy() {
            return; // an answer is still on its way
        }
        if let Ok(shot) = ui.window().take_snapshot() {
            let (theme, name) = &steps_named[step];
            let (w, h) = (shot.width(), shot.height());
            let mut out = image::RgbaImage::new(w, h);
            for (pixel, source) in out.pixels_mut().zip(shot.as_slice()) {
                let a = source.a as u32;
                let over = |c: u8| ((c as u32 * a + 255 * (255 - a)) / 255) as u8; // straight alpha, over white
                *pixel = image::Rgba([over(source.r), over(source.g), over(source.b), 255]);
            }
            let _ = out.save(folder.join(format!("rust_{theme}_{name}.png")));
        }
        if step + 1 >= steps_named.len() {
            let _ = slint::quit_event_loop();
            return;
        }
        at.set(step + 1);
        prepare(&ui, step + 1);
    });
    std::mem::forget(timer);
}

/// Settings opens (true) or closes; closing goes back to search with what was typed before.
fn show_settings(ui: &Panel, open: bool) {
    if ui.get_in_settings() == open || (open && setup_ui::showing()) {
        return;
    }
    if open {
        ui.set_star(false);
        STATE.with_borrow_mut(|s| s.query = ui.get_query().to_string());
        ui.set_query("".into());
        ui.set_in_settings(true);
        settings_ui::shown(ui, true);
        expand(ui, true);
        ui.set_hints(ModelRc::new(VecModel::from(vec![hint("Esc", false, "Back")])));
    } else {
        ui.set_in_settings(false);
        settings_ui::shown(ui, false);
        let asking = ui.get_asking();
        ui.set_hints(ModelRc::new(VecModel::from(mode_hints(asking))));
        let typed = STATE.with_borrow(|s| s.query.clone());
        ui.set_query(typed.clone().into());
        if !asking {
            edited(ui, &typed);
            if typed.trim().is_empty() {
                expand(ui, false);
            }
        }
    }
    ui.invoke_focus_search();
}

/// The footer's file count again (after a download or an indexing run).
fn refresh_status(_ui: &Panel) {
    send(Job::Refresh);
}

thread_local! {
    /// The shortcut's manager and the combination registered with it.
    static HOTKEYS: RefCell<(Option<global_hotkey::GlobalHotKeyManager>, Option<global_hotkey::hotkey::HotKey>)> = const { RefCell::new((None, None)) };
}

/// Registers ``text`` ('Ctrl+Alt+L') as the shortcut in place of the current one, which stays when this fails.
fn set_hotkey(text: &str) -> Result<(), String> {
    let key: global_hotkey::hotkey::HotKey = hotkey_spelling(text).parse().map_err(|_| format!("{text} can’t be a shortcut"))?;
    HOTKEYS.with_borrow_mut(|(manager, current)| {
        let Some(manager) = manager else { return Err("Shortcuts are not available".to_string()) };
        if *current == Some(key) {
            return Ok(());
        }
        manager.register(key).map_err(|_| format!("{text} is in use by another app"))?;
        if let Some(old) = current.take() {
            let _ = manager.unregister(old);
        }
        *current = Some(key);
        Ok(())
    })
}

thread_local! {
    /// The tray menu, for "Get Juno X…" (UI thread only).
    static UPDATE_MENU: RefCell<Option<tray_icon::menu::Menu>> = const { RefCell::new(None) };
}
const GET_UPDATE: &str = "get-update";

fn main() {
    let started = Instant::now();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut value = |flag: &str| {
        let at = args.iter().position(|a| a == flag)?;
        args.remove(at);
        (at < args.len()).then(|| args.remove(at))
    };
    let chosen = value("--home").map(PathBuf::from);
    if let Some(folder) = &chosen {
        // SAFETY: set before any other thread starts. The AI tools' entry (connect::server_spec) passes it on, so
        // they search this data folder too.
        unsafe { std::env::set_var("JUNO_HOME", folder) };
    }
    let home = chosen.unwrap_or_else(data_home);
    if std::env::args().any(|a| a == "--mcp") {
        // the MCP server for other AI tools: stdin/stdout only, no window
        let _ = juno_core::mcp::serve(&home);
        return;
    }
    let snapshot = value("--snapshot").map(PathBuf::from);
    let measure = value("--measure").map(PathBuf::from);
    let at_sign_in = args.iter().any(|a| a == juno_core::startup::FLAG);
    let hidden = at_sign_in || args.iter().any(|a| a == "--hidden");
    let settings = Settings::load(&home);

    // Slint's own CPU renderer: it draws the panel's animations at 180+ frames a second in about 35 MB, where the
    // OpenGL renderer managed about 65 in 110 MB (a see-through window has to be composited by Windows either way).
    let _ = slint::BackendSelector::new()
        .backend_name("winit".into())
        .renderer_name("software".into())
        .with_winit_window_attributes_hook(|attributes| {
            #[cfg(windows)]
            let attributes = {
                use winit::platform::windows::WindowAttributesExtWindows;
                attributes.with_skip_taskbar(true)
            };
            attributes
        })
        .select();
    let ui = Panel::new().expect("the panel");
    ui.global::<Theme>().set_choice(settings.theme.clone().into());

    let (jobs, inbox) = mpsc::channel();
    STATE.with_borrow_mut(|s| s.jobs = Some(jobs.clone()));
    // Meaning search (meaning_thread: off, or without its engine or model, queries get no vector), except in a
    // snapshot or a measurement.
    let runtime = Runtime::new(&settings);
    settings_ui::prepare(&home, runtime.clone());
    let meaning = (snapshot.is_none() && measure.is_none()).then(|| {
        let (queries, waiting) = mpsc::channel();
        let (home, runtime) = (home.clone(), runtime.clone());
        std::thread::Builder::new().name("meaning".into()).spawn(move || meaning_thread(home, runtime, waiting, jobs)).expect("meaning thread");
        queries
    });
    {
        let settings = settings.clone();
        let weak = ui.as_weak();
        std::thread::Builder::new().name("search".into()).spawn(move || worker(settings, inbox, meaning, weak)).expect("search thread");
    }

    if snapshot.is_none() && measure.is_none() {
        STATE.with_borrow_mut(|s| s.star_home = Some(home.clone()));
    }
    ask::setup(&ui, &settings, runtime.clone());
    ui.on_switch_mode({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                switch_mode(&ui, !ui.get_asking());
            }
        }
    });
    ui.on_submit({
        let weak = ui.as_weak();
        move |question| {
            if let Some(ui) = weak.upgrade() {
                ask::submit(&ui, &question);
                ui.invoke_focus_search();
            }
        }
    });
    ui.on_stop(ask::stop);
    ui.on_new_chat({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                ask::new_chat(&ui);
                ui.invoke_focus_search();
            }
        }
    });
    ui.on_toggle_history({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                ask::toggle_history(&ui);
            }
        }
    });
    ui.on_open_chat({
        let weak = ui.as_weak();
        move |id| {
            if let Some(ui) = weak.upgrade() {
                ask::open_chat(&ui, &id);
                ui.invoke_focus_search();
            }
        }
    });
    ui.on_open_source(move |turn, source| {
        if let Some(path) = ask::source_path(turn, source) {
            open_file(&path);
            count_use();
        }
    });
    ui.on_star_clicked({
        let (weak, home) = (ui.as_weak(), home.clone());
        move |yes| {
            let Some(ui) = weak.upgrade() else { return };
            juno_core::star::done(&home);
            ui.set_star(false);
            if yes {
                updates::open_url(juno_core::star::PAGE);
            }
            ui.invoke_focus_search();
        }
    });
    ui.on_edited({
        let weak = ui.as_weak();
        move |text| {
            if let Some(ui) = weak.upgrade() {
                edited(&ui, &text);
            }
        }
    });
    ui.on_move({
        let weak = ui.as_weak();
        move |step| {
            let Some(ui) = weak.upgrade() else { return };
            let (selected, count) = STATE.with_borrow(|s| (s.selected, s.shown.len() as i32));
            if count > 0 {
                choose(&ui, (selected + step).clamp(0, count - 1));
            }
        }
    });
    ui.on_select({
        let weak = ui.as_weak();
        move |item| {
            if let Some(ui) = weak.upgrade() {
                choose(&ui, item);
                ui.invoke_focus_search();
            }
        }
    });
    ui.on_open({
        let weak = ui.as_weak();
        move |item| {
            if let (Some(ui), Some(path)) = (weak.upgrade(), item_path(item)) {
                open_file(&path);
                count_use();
                hide_panel(&ui);
            }
        }
    });
    ui.on_reveal({
        let weak = ui.as_weak();
        move |item| {
            if let (Some(ui), Some(path)) = (weak.upgrade(), item_path(item)) {
                reveal_file(&path);
                count_use();
                hide_panel(&ui);
            }
        }
    });
    ui.on_message_clicked({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                STATE.with_borrow_mut(|s| s.weak_open = true);
                present(&ui, true);
            }
        }
    });
    ui.on_escape({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                if ui.get_in_settings() {
                    show_settings(&ui, false); // Esc: back
                } else {
                    hide_panel(&ui);
                }
            }
        }
    });
    ui.on_toggle_settings({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                show_settings(&ui, !ui.get_in_settings());
            }
        }
    });
    ui.window().on_winit_window_event({
        let weak = ui.as_weak();
        move |_, event| {
            if let winit::event::WindowEvent::Focused(false) = event {
                if let Some(ui) = weak.upgrade() {
                    if !ui.get_pinned() {
                        hide_panel(&ui);
                    }
                }
            }
            EventResult::Propagate
        }
    });

    if let Some(folder) = snapshot {
        ui.set_pinned(true);
        show_panel(&ui);
        snapshots(&ui, folder);
        slint::run_event_loop_until_quit().expect("event loop");
        runtime.stop_all(); // the servers this process started
        return;
    }

    if let Some(file) = measure {
        ui.set_pinned(true);
        let first = Rc::new(Cell::new(None::<f64>));
        let seen = first.clone();
        let _ = ui.window().set_rendering_notifier(move |state, _| {
            if matches!(state, slint::RenderingState::AfterRendering) && seen.get().is_none() {
                seen.set(Some(started.elapsed().as_secs_f64() * 1000.0));
            }
        });
        show_panel(&ui);
        let looped = Rc::new(Cell::new(0.0f64));
        let mark = looped.clone();
        Timer::single_shot(Duration::ZERO, move || mark.set(started.elapsed().as_secs_f64() * 1000.0));
        let weak = ui.as_weak();
        Timer::single_shot(Duration::from_millis(1200), move || {
            if let Some(ui) = weak.upgrade() {
                ui.set_query("inv".into());
                edited(&ui, "inv");
            }
        });
        if std::env::var_os("JUNO_ANIMATE").is_some() {
            // grow and shrink the panel over and over (a frame-rate test with SLINT_DEBUG_PERFORMANCE)
            let weak = ui.as_weak();
            let flip = Timer::default();
            flip.start(TimerMode::Repeated, Duration::from_millis(300), move || {
                if let Some(ui) = weak.upgrade() {
                    ui.set_tall(true);
                    ui.set_expanded(!ui.get_expanded());
                }
            });
            std::mem::forget(flip);
        }
        let weak = ui.as_weak();
        let file = file.clone();
        Timer::single_shot(Duration::from_millis(4000), move || {
            // a whole frame drawn again, 20 times: what one animation frame can cost at most
            let mut frames = vec![];
            if let Some(ui) = weak.upgrade() {
                for _ in 0..20 {
                    let t = Instant::now();
                    let _ = ui.window().take_snapshot();
                    frames.push(t.elapsed().as_secs_f64() * 1000.0);
                }
            }
            frames.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let line = format!(
                "{{\"first_frame_ms\": {:.1}, \"first_loop_ms\": {:.1}, \"full_frame_ms\": {:.2}, \"pid\": {}}}\n",
                first.get().unwrap_or(-1.0),
                looped.get(),
                frames.get(frames.len() / 2).copied().unwrap_or(-1.0),
                std::process::id()
            );
            let _ = std::fs::write(&file, line);
            let _ = slint::quit_event_loop();
        });
        slint::run_event_loop_until_quit().expect("event loop");
        runtime.stop_all(); // the servers this process started
        return;
    }

    // The shortcut. If another app holds it (the Python Juno, while both are installed), the tray icon still works.
    HOTKEYS.with_borrow_mut(|h| h.0 = global_hotkey::GlobalHotKeyManager::new().ok());
    if let Err(problem) = set_hotkey(&settings.hotkey) {
        eprintln!("{problem}");
    }
    global_hotkey::GlobalHotKeyEvent::set_event_handler(Some({
        let weak = ui.as_weak();
        move |event: global_hotkey::GlobalHotKeyEvent| {
            if event.state == global_hotkey::HotKeyState::Pressed {
                let _ = weak.upgrade_in_event_loop(|ui| {
                    if !(STATE.with_borrow(|s| s.open) && setup_ui::shortcut_pressed(&ui)) {
                        toggle(&ui);
                    }
                });
            }
        }
    }));

    let menu = tray_icon::menu::Menu::new();
    let open_item = tray_icon::menu::MenuItem::new("Open Juno", true, None);
    let settings_item = tray_icon::menu::MenuItem::new("Settings", true, None);
    let quit_item = tray_icon::menu::MenuItem::new("Quit Juno", true, None);
    let _ = menu.append_items(&[&open_item, &settings_item, &quit_item]);
    let (open_id, settings_id, quit_id) = (open_item.id().clone(), settings_item.id().clone(), quit_item.id().clone());
    let mut tray = tray_icon::TrayIconBuilder::new().with_tooltip("Juno").with_menu(Box::new(menu.clone()));
    if let Some(icon) = tray_icon_image() {
        tray = tray.with_icon(icon);
    }
    let _tray = tray.build().ok();
    #[cfg(windows)]
    let tray_window = _tray.as_ref().map(|t| t.window_handle() as isize);
    #[cfg(windows)]
    if let Some(window) = tray_window {
        updates::tray::listen(window as _);
    }
    // A newer Juno: a notification from the tray icon, once per version, and "Get Juno X…" at the top of its menu.
    if snapshot.is_none() && measure.is_none() {
        let weak = ui.as_weak();
        updates::watch(home.clone(), move |release| {
            let _ = weak.upgrade_in_event_loop(move |_| {
                #[cfg_attr(not(windows), allow(unused_variables))]
                let (title, text) = updates::words(&release);
                #[cfg(windows)]
                if let Some(window) = tray_window {
                    if !updates::tray::notify(window as _, &title, &text) {
                        eprintln!("Windows did not show the notice: {title}");
                    }
                }
                UPDATE_MENU.with_borrow(|menu| {
                    if let Some(menu) = menu {
                        if let Some(old) = menu.items().into_iter().find(|i| i.id() == &tray_icon::menu::MenuId::new(GET_UPDATE)) {
                            if let Some(old) = old.as_menuitem() {
                                let _ = menu.remove(old);
                            }
                        }
                        let item = tray_icon::menu::MenuItem::with_id(GET_UPDATE, format!("Get Juno {}…", release.version), true, None);
                        let _ = menu.insert(&item, 0);
                    }
                });
            });
        });
    }
    UPDATE_MENU.with_borrow_mut(|m| *m = Some(menu));
    tray_icon::menu::MenuEvent::set_event_handler(Some(std::sync::Arc::new({
        let weak = ui.as_weak();
        move |event: tray_icon::menu::MenuEvent| {
            if event.id == quit_id {
                let _ = slint::invoke_from_event_loop(|| {
                    let _ = slint::quit_event_loop();
                });
            } else if event.id == tray_icon::menu::MenuId::new(GET_UPDATE) {
                updates::open_page();
            } else if event.id == settings_id {
                let _ = weak.upgrade_in_event_loop(|ui| {
                    show_panel(&ui);
                    show_settings(&ui, true);
                });
            } else if event.id == open_id {
                let _ = weak.upgrade_in_event_loop(|ui| show_panel(&ui));
            }
        }
    })));
    tray_icon::TrayIconEvent::set_event_handler(Some({
        let weak = ui.as_weak();
        move |event: tray_icon::TrayIconEvent| {
            if let tray_icon::TrayIconEvent::Click { button: tray_icon::MouseButton::Left, button_state: tray_icon::MouseButtonState::Up, .. } = event {
                let _ = weak.upgrade_in_event_loop(|ui| toggle(&ui));
            }
        }
    }));

    // Indexing: a catch-up after start (after a pause at sign-in), then whenever the tracked folders change.
    let indexing = indexing::Indexing::new(settings.clone(), runtime.clone(), {
        let weak = ui.as_weak();
        Box::new(move |line: Option<String>| {
            let done = line.is_none();
            let _ = weak.upgrade_in_event_loop(move |ui| {
                INDEXING.with(|i| i.set(!done));
                match line {
                    Some(line) => ui.set_status(format!("● {line}").into()),
                    None => send(Job::Refresh), // on the UI thread, which holds the worker's queue: the file count again
                }
            });
        })
    });
    // The folder watcher: while auto_index is on, over the tracked folders (again whenever Settings changes them).
    let watcher: Rc<RefCell<Option<juno_core::watcher::FolderWatcher>>> = Rc::default();
    let watch = {
        let (watcher, indexing, home) = (watcher.clone(), indexing.clone(), home.clone());
        move || {
            let settings = Settings::load(&home);
            let mut held = watcher.borrow_mut();
            if !settings.auto_index || settings.tracked_folders.is_empty() {
                *held = None;
                return;
            }
            let folders = held.get_or_insert_with(|| {
                let runs = indexing.clone();
                juno_core::watcher::FolderWatcher::new(juno_core::watcher::DEBOUNCE, &[settings.home.clone()], move || runs.start())
            });
            for problem in folders.set_roots(&settings.tracked_folders) {
                eprintln!("{problem}");
            }
        }
    };
    watch();
    settings_ui::install(&ui, settings_ui::Hooks {
        set_hotkey: Box::new(set_hotkey),
        folders_changed: Box::new({
            let indexing = indexing.clone();
            move || {
                watch();
                indexing.start();
            }
        }),
        models_changed: Box::new({
            let indexing = indexing.clone();
            move || indexing.start()
        }),
        run_setup: Box::new({
            let weak = ui.as_weak();
            move || {
                if let Some(ui) = weak.upgrade() {
                    setup_ui::start(&ui);
                }
            }
        }),
    });
    setup_ui::install(&ui);
    let first_run = setup_ui::start_if_needed(&ui);
    let catch_up = Timer::default();
    catch_up.start(TimerMode::SingleShot, if at_sign_in { juno_core::startup::TASK_DELAY } else { Duration::from_millis(700) }, {
        let runs = indexing.clone();
        move || runs.start()
    });
    if snapshot.is_none() {
        // an installed Juno keeps its Start menu shortcut, and at sign-in its sign-in shortcut, current (they may
        // point at the Python app or an older build)
        let _ = std::thread::Builder::new().name("shortcuts".into()).spawn(move || {
            let _ = juno_core::startup::start_menu_refresh();
            if at_sign_in {
                let _ = juno_core::startup::refresh(None);
            }
        });
    }

    if !hidden || first_run {
        show_panel(&ui);
    }
    slint::run_event_loop_until_quit().expect("event loop");
    indexing.stop();
    watcher.borrow_mut().take();
        runtime.stop_all(); // the servers this process started
}
