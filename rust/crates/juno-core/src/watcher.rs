//! Watches the tracked folders and asks for an incremental re-index when they change (juno/watcher.py).
//!
//! Python registers every subfolder with Qt's QFileSystemWatcher (up to 6,000 of them) and re-registers new ones as
//! they appear. Here each tracked folder is one recursive watch (ReadDirectoryChangesW on Windows, through the notify
//! crate), so there is no folder limit and new subfolders are covered at once. Changes are debounced: the callback
//! runs once the folders have been quiet for the debounce time, so a large copy finishes before indexing starts.
//!
//! Changes indexing would never see do not wake it: inside dot-folders and the other folders discovery skips
//! (node_modules, __pycache__, AppData...), to dot-files, Office's "~$" lock files and credential-looking files, and
//! inside the data folder (when it lies in a tracked folder, indexing would otherwise wake itself), and a folder's own
//! times (which change when indexing reads a file in it). Python's watcher
//! reacts to all of these (each one starts a run that finds nothing to do).

use std::path::{Component, Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};

use crate::indexer::{looks_secret, skip_dir};

pub const DEBOUNCE: Duration = Duration::from_millis(2000);

enum Signal {
    Change,
    Stop,
}

pub struct FolderWatcher {
    roots: Vec<PathBuf>,
    ignore: Vec<PathBuf>,
    watcher: Option<RecommendedWatcher>,
    signals: mpsc::Sender<Signal>,
}

/// Whether a change at ``path`` matters to indexing: under one of ``roots``, outside skipped folders and ``ignore``,
/// and not a file discovery leaves out.
pub fn matters(path: &Path, roots: &[PathBuf], ignore: &[PathBuf]) -> bool {
    if ignore.iter().any(|folder| path.starts_with(folder)) {
        return false;
    }
    let Some(inside) = roots.iter().find_map(|root| path.strip_prefix(root).ok()) else { return false };
    let parts: Vec<String> = inside.components().filter_map(|c| match c {
        Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
        _ => None,
    }).collect();
    let Some((name, folders)) = parts.split_last() else { return true }; // the tracked folder itself
    if folders.iter().any(|f| skip_dir(f)) {
        return false;
    }
    // the last part may be a folder or a file (a removed one cannot be asked which): skip what either rule skips
    !(name.starts_with('.') || name.starts_with("~$") || looks_secret(name) || skip_dir(name))
}

fn real(path: &Path) -> PathBuf {
    dunce::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

impl FolderWatcher {
    /// ``changed`` runs on the watcher's own thread once the folders have been quiet for ``debounce``.
    /// ``ignore``: folders whose changes never count (the data folder).
    pub fn new(debounce: Duration, ignore: &[PathBuf], changed: impl Fn() + Send + 'static) -> FolderWatcher {
        let (signals, inbox) = mpsc::channel::<Signal>();
        std::thread::Builder::new()
            .name("folder watcher".into())
            .spawn(move || {
                let mut due: Option<Instant> = None;
                loop {
                    let signal = match due {
                        None => inbox.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected),
                        Some(at) => inbox.recv_timeout(at.saturating_duration_since(Instant::now())),
                    };
                    match signal {
                        Ok(Signal::Change) => due = Some(Instant::now() + debounce), // restart: wait for the folder to settle
                        Ok(Signal::Stop) => due = None,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            due = None;
                            changed();
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })
            .expect("the folder watcher's thread");
        FolderWatcher { roots: vec![], ignore: ignore.iter().map(|p| real(p)).collect(), watcher: None, signals }
    }

    /// Whether folders are being watched.
    pub fn active(&self) -> bool {
        self.watcher.is_some() && !self.roots.is_empty()
    }

    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    /// Watch these folders and everything under them (replacing what was watched before). Folders that are missing
    /// are left out; a folder that cannot be watched is reported, and the others are still watched.
    pub fn set_roots(&mut self, roots: &[PathBuf]) -> Vec<String> {
        self.watcher = None;
        self.roots = roots.iter().filter(|r| r.is_dir()).map(|r| real(r)).collect();
        if self.roots.is_empty() {
            return vec![];
        }
        let (watched, ignore, signals) = (self.roots.clone(), self.ignore.clone(), self.signals.clone());
        let handler = move |event: notify::Result<notify::Event>| {
            let relevant = match &event {
                // an overflow or a lost watch: changes may have been missed, so look
                Err(_) => true,
                Ok(event) if matches!(event.kind, EventKind::Access(_)) => false,
                // a folder's own times change when a file in it is read (indexing would wake itself): what changed in
                // it comes as events on the files
                Ok(event) if matches!(event.kind, EventKind::Modify(_)) && event.paths.iter().all(|p| p.is_dir()) => false,
                Ok(event) => event.paths.is_empty() || event.paths.iter().any(|p| matters(p, &watched, &ignore)),
            };
            if relevant {
                let _ = signals.send(Signal::Change);
            }
        };
        let mut problems = vec![];
        match notify::recommended_watcher(handler) {
            Ok(mut watcher) => {
                for root in &self.roots {
                    if let Err(error) = watcher.watch(root, RecursiveMode::Recursive) {
                        problems.push(format!("{} is not watched: {error}", root.display()));
                    }
                }
                self.watcher = Some(watcher);
            }
            Err(error) => problems.push(format!("Folders are not watched: {error}")),
        }
        problems
    }

    pub fn stop(&mut self) {
        self.set_roots(&[]);
        let _ = self.signals.send(Signal::Stop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn what_matters() {
        let roots = [PathBuf::from(r"C:\docs")];
        let ignore = [PathBuf::from(r"C:\docs\juno-data")];
        assert!(matters(Path::new(r"C:\docs\report.docx"), &roots, &ignore));
        assert!(matters(Path::new(r"C:\docs\a\b\notes.md"), &roots, &ignore));
        assert!(matters(Path::new(r"C:\docs\new folder"), &roots, &ignore));
        assert!(!matters(Path::new(r"C:\docs\.git\index"), &roots, &ignore));
        assert!(!matters(Path::new(r"C:\docs\app\node_modules\x\y.js"), &roots, &ignore));
        assert!(!matters(Path::new(r"C:\docs\~$report.docx"), &roots, &ignore));
        assert!(!matters(Path::new(r"C:\docs\.env"), &roots, &ignore));
        assert!(!matters(Path::new(r"C:\docs\juno-data\index.sqlite-wal"), &roots, &ignore));
        assert!(!matters(Path::new(r"C:\elsewhere\file.txt"), &roots, &ignore));
    }

    /// Real changes on disk: one call per burst, after the folder is quiet; ignored changes give none.
    #[test]
    fn debounced_changes() {
        let folder = std::env::temp_dir().join(format!("juno-watch-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(folder.join("sub")).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let mut watcher = FolderWatcher::new(Duration::from_millis(300), &[], move || {
            counter.fetch_add(1, Ordering::SeqCst);
        });
        assert!(watcher.set_roots(&[folder.clone()]).is_empty());
        assert!(watcher.active());
        let settle = || std::thread::sleep(Duration::from_millis(900));
        settle();
        for i in 0..5 {
            std::fs::write(folder.join("sub").join(format!("note{i}.txt")), "hello").unwrap();
            std::thread::sleep(Duration::from_millis(50));
        }
        settle();
        assert_eq!(calls.load(Ordering::SeqCst), 1, "one call for a burst of five files");
        std::fs::create_dir_all(folder.join(".hidden")).unwrap();
        std::fs::write(folder.join(".hidden").join("x.txt"), "x").unwrap();
        std::fs::write(folder.join("~$lock.docx"), "x").unwrap();
        settle();
        assert_eq!(calls.load(Ordering::SeqCst), 1, "dot-folders and lock files do not count");
        std::fs::create_dir_all(folder.join("new").join("deeper")).unwrap();
        settle();
        std::fs::write(folder.join("new").join("deeper").join("late.md"), "x").unwrap();
        settle();
        assert_eq!(calls.load(Ordering::SeqCst), 3, "new subfolders are watched at once");
        watcher.stop();
        std::fs::write(folder.join("after.txt"), "x").unwrap();
        settle();
        assert_eq!(calls.load(Ordering::SeqCst), 3, "nothing after stop");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
