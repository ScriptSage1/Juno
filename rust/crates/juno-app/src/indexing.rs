//! Indexing in the app (JunoWindow.start_index, watch_folders and auto_index in juno/ui.py, startup.run_tasks):
//! a quiet catch-up after the panel starts (after startup::TASK_DELAY when started at sign-in), and a run whenever
//! the folder watcher sees the tracked folders settle after a change.
//!
//! Runs are automatic ones (Python's background runs): a quarter of the CPUs, and on battery only names and text,
//! with another try each minute until mains power is back. One run at a time: a change during a run brings
//! another run right after it. The footer says what the run is doing; each run's summary goes to logs\juno-app.log.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use juno_core::embed::Embedder;
use juno_core::indexer::on_battery;
use juno_core::runtime::Runtime;
use juno_core::Settings;

const BATTERY_RETRY: Duration = Duration::from_secs(60);

/// What the panel hears from a run: a footer line while it works (None: the run is over).
pub type Report = Box<dyn Fn(Option<String>) + Send + Sync>;

pub struct Indexing {
    /// the data folder: settings are read again at each run (Settings can change them while Juno runs)
    home: std::path::PathBuf,
    runtime: Arc<Runtime>,
    busy: AtomicBool,
    pending: AtomicBool,
    cancel: AtomicBool,
    retrying: AtomicBool,
    report: Report,
}

fn phase_label(phase: &str) -> &str {
    match phase {
        "scanning" => "Looking for changes",
        "names" => "Adding new files",
        "indexing" => "Reading files",
        "embedding" => "Learning meaning",
        "reading code" => "Reading code",
        "learning code" => "Learning code",
        "reading pictures" => "Reading pictures",
        "embedding pictures" => "Learning pictures",
        other => other,
    }
}

impl Indexing {
    pub fn new(settings: Settings, runtime: Arc<Runtime>, report: Report) -> Arc<Indexing> {
        Arc::new(Indexing {
            home: settings.home.clone(),
            runtime,
            busy: AtomicBool::new(false),
            pending: AtomicBool::new(false),
            cancel: AtomicBool::new(false),
            retrying: AtomicBool::new(false),
            report,
        })
    }

    /// Starts an automatic run, or asks for one right after the current run.
    pub fn start(self: &Arc<Self>) {
        // with no folder left, a run still empties the index of the last one removed
        let settings = Settings::load(&self.home);
        if (settings.tracked_folders.is_empty() && !settings.db_path().exists()) || self.cancel.load(Ordering::Relaxed) {
            return;
        }
        if self.busy.swap(true, Ordering::SeqCst) {
            self.pending.store(true, Ordering::SeqCst); // picked up right after the current run
            return;
        }
        let me = self.clone();
        let spawned = std::thread::Builder::new().name("indexing".into()).spawn(move || {
            me.run();
            me.busy.store(false, Ordering::SeqCst);
            if me.pending.swap(false, Ordering::SeqCst) {
                me.start();
            }
        });
        if spawned.is_err() {
            self.busy.store(false, Ordering::SeqCst);
        }
    }

    /// Stops a run at its next step (Juno is quitting).
    pub fn stop(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    fn run(self: &Arc<Self>) {
        // without the engine or the search model, keyword search still works; meaning catches up on a later run
        let settings = Settings::load(&self.home);
        let embedder = Embedder::from_settings(&settings, self.runtime.clone()).filter(|e| e.available().is_none());
        let mut shown = Instant::now() - Duration::from_secs(1);
        (self.report)(Some(phase_label("scanning").to_string() + "…"));
        let result = juno_core::update_with(
            &settings,
            embedder.as_ref(),
            &self.cancel,
            &mut |p| {
                if shown.elapsed() >= Duration::from_millis(250) {
                    shown = Instant::now();
                    let count = if p.total > 0 { format!(" {}/{}", p.done, p.total) } else { String::new() };
                    (self.report)(Some(format!("{}{count}", phase_label(p.phase))));
                }
            },
            true,
        );
        self.log(&match &result {
            Ok(summary) => format!("Indexed: {}", serde_json::to_string(summary).unwrap_or_default()),
            Err(error) => format!("Indexing failed: {error}"),
        });
        (self.report)(None);
        if result.is_ok_and(|summary| summary.paused.as_deref() == Some("battery")) {
            self.retry_on_mains();
        }
    }

    /// While paused on battery: look every minute, and run again once the PC is on mains power.
    fn retry_on_mains(self: &Arc<Self>) {
        if self.retrying.swap(true, Ordering::SeqCst) {
            return;
        }
        let me = self.clone();
        let _ = std::thread::Builder::new().name("battery wait".into()).spawn(move || {
            while !me.cancel.load(Ordering::Relaxed) {
                std::thread::sleep(BATTERY_RETRY);
                if !on_battery() {
                    me.retrying.store(false, Ordering::SeqCst);
                    me.start();
                    return;
                }
            }
        });
    }

    fn log(&self, line: &str) {
        let folder = self.home.join("logs");
        let _ = std::fs::create_dir_all(&folder);
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(folder.join("juno-app.log")) {
            let _ = writeln!(file, "{} {line}", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"));
        }
    }
}
