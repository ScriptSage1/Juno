//! Start Juno when the user signs in to Windows: Juno.lnk in the Startup folder (juno/startup.py).
//!
//! A shortcut (rather than a Run registry value) can set the working folder and needs no administrator rights. It
//! starts juno.exe with --startup: hidden in the tray, and after TASK_DELAY the index catches up with what changed
//! while Juno was not running. The Python app writes the same Juno.lnk (pointing at its own Python), so turning this
//! on replaces the Python app's sign-in shortcut and the other way round: one Juno starts at sign-in.
//!
//! An installed Juno (not a development build under target\) also keeps its Start menu shortcut (start_menu_refresh).
//!
//! Not ported yet: the macOS LaunchAgent, the notification app ID, the relaunch from a packaged app's redirected
//! AppData, and the Alfred.lnk migration.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::shortcut::{self, Link, SW_SHOWMINNOACTIVE};

pub const NAME: &str = "Juno.lnk";
/// Windows and the drivers get a moment after sign-in before the catch-up starts.
pub const TASK_DELAY: Duration = Duration::from_millis(15000);
pub const FLAG: &str = "--startup";
const DESCRIPTION: &str = "Juno (starts hidden in the tray)";

pub fn startup_folder() -> PathBuf {
    let base = std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| {
        std::env::var_os("USERPROFILE").map(PathBuf::from).unwrap_or_default()
    });
    base.join("Microsoft").join("Windows").join("Start Menu").join("Programs").join("Startup")
}

/// The program a shortcut starts: juno.exe (this program, or the one beside juno-rs.exe).
pub fn program() -> PathBuf {
    let me = std::env::current_exe().unwrap_or_default();
    let name = if cfg!(windows) { "juno.exe" } else { "juno" };
    if me.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(name)) {
        return me;
    }
    me.with_file_name(name)
}

/// The shortcut Juno writes: the program, --startup, its folder as the working folder, its icon, minimised.
pub fn wanted() -> Link {
    let program = program();
    let folder = program.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let target = program.to_string_lossy().into_owned();
    Link { target: target.clone(), arguments: FLAG.into(), workdir: folder, icon: target, icon_index: 0, show: SW_SHOWMINNOACTIVE, description: DESCRIPTION.into() }
}

fn link_path(folder: Option<&Path>) -> PathBuf {
    folder.map(Path::to_path_buf).unwrap_or_else(startup_folder).join(NAME)
}

/// Juno's Start menu shortcut.
pub fn start_menu_link() -> PathBuf {
    startup_folder().parent().map(Path::to_path_buf).unwrap_or_default().join(NAME)
}

/// A development build (target\release, target\debug) leaves the Start menu alone.
fn development_build(program: &Path) -> bool {
    let parts: Vec<String> = program.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect();
    parts.windows(2).any(|w| w[0] == "target" && (w[1] == "release" || w[1] == "debug"))
}

/// Writes the Start menu shortcut when it is missing or starts another program (the Python app's, an older copy):
/// an installed Juno is in the Start menu as the Python app was. True when it was written.
pub fn start_menu_refresh() -> Result<bool, String> {
    let program = program();
    if development_build(&program) || !program.is_file() {
        return Ok(false);
    }
    let link = start_menu_link();
    if link.is_file() && shortcut::read(&link).is_ok_and(|found| shortcut::same(&found.target, &program) && found.arguments.is_empty()) {
        return Ok(false);
    }
    let target = program.to_string_lossy().into_owned();
    let folder = program.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    shortcut::write(&link, &Link { target: target.clone(), arguments: String::new(), workdir: folder, icon: target, icon_index: 0, show: 1, description: "Juno".into() })?;
    Ok(true)
}

/// True when a shortcut starts this Juno (the Python app's test: the same program and working folder).
fn points_here(found: &Link) -> bool {
    let program = program();
    let folder = program.parent().map(Path::to_path_buf).unwrap_or_default();
    shortcut::same(&found.target, &program) && shortcut::same(if found.workdir.is_empty() { "." } else { &found.workdir }, &folder)
}

/// True when the Startup shortcut exists and starts this Juno.
pub fn enabled(folder: Option<&Path>) -> bool {
    let link = link_path(folder);
    link.is_file() && shortcut::read(&link).is_ok_and(|found| points_here(&found))
}

/// Turns start-at-sign-in on. Returns the shortcut's path.
pub fn enable(folder: Option<&Path>) -> Result<PathBuf, String> {
    let link = link_path(folder);
    if let Some(parent) = link.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    shortcut::write(&link, &wanted())?;
    if !link.is_file() {
        return Err(format!("Could not create the shortcut {NAME}"));
    }
    Ok(link)
}

/// Turns start-at-sign-in off (whichever Juno the shortcut starts).
pub fn disable(folder: Option<&Path>) -> Result<(), String> {
    let link = link_path(folder);
    if link.is_file() {
        std::fs::remove_file(&link).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Rewrites the shortcut only when it starts this Juno but is out of date (arguments or icon), so a normal start
/// writes nothing to the Startup folder. True when it was rewritten.
pub fn refresh(folder: Option<&Path>) -> Result<bool, String> {
    let link = link_path(folder);
    if !link.is_file() {
        return Ok(false);
    }
    let found = shortcut::read(&link)?;
    let wanted = wanted();
    if !points_here(&found) || (found.arguments == wanted.arguments && shortcut::same(&found.icon, Path::new(&wanted.icon))) {
        return Ok(false);
    }
    enable(folder)?;
    Ok(true)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn enable_refresh_disable() {
        let folder = std::env::temp_dir().join(format!("juno-startup-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let at = Some(folder.as_path());
        assert!(!enabled(at));
        enable(at).unwrap();
        assert!(enabled(at));
        assert!(!refresh(at).unwrap(), "an up-to-date shortcut is left alone");
        let mut old = shortcut::read(&folder.join(NAME)).unwrap();
        old.arguments = String::new();
        shortcut::write(&folder.join(NAME), &old).unwrap();
        assert!(refresh(at).unwrap(), "an out-of-date one is rewritten");
        assert_eq!(shortcut::read(&folder.join(NAME)).unwrap().arguments, FLAG);
        let elsewhere = Link { target: r"C:\Windows\notepad.exe".into(), workdir: r"C:\Windows".into(), ..Link::default() };
        shortcut::write(&folder.join(NAME), &elsewhere).unwrap();
        assert!(!enabled(at) && !refresh(at).unwrap(), "another program's shortcut is not ours");
        disable(at).unwrap();
        assert!(!folder.join(NAME).exists());
        let _ = std::fs::remove_dir_all(&folder);
    }
}

/// The usual folders that exist on this PC, as (name, path): Documents, Desktop, Downloads, Pictures and Videos where
/// Windows keeps them (OneDrive may have moved them), never the user folder itself (suggested_folders in ui.py).
pub fn suggested_folders() -> Vec<(&'static str, PathBuf)> {
    let mut found = Vec::new();
    #[cfg(windows)]
    {
        use windows::Win32::System::Com::CoTaskMemFree;
        use windows::Win32::UI::Shell::{
            FOLDERID_Desktop, FOLDERID_Documents, FOLDERID_Downloads, FOLDERID_Pictures, FOLDERID_Videos, SHGetKnownFolderPath, KF_FLAG_DEFAULT,
        };
        let home = std::env::var_os("USERPROFILE").map(PathBuf::from);
        for (name, id) in [
            ("Downloads", FOLDERID_Downloads),
            ("Pictures", FOLDERID_Pictures),
            ("Documents", FOLDERID_Documents),
            ("Desktop", FOLDERID_Desktop),
            ("Videos", FOLDERID_Videos),
        ] {
            let path = unsafe {
                match SHGetKnownFolderPath(&id, KF_FLAG_DEFAULT, None) {
                    Ok(text) => {
                        let path = text.to_string().ok().map(PathBuf::from);
                        CoTaskMemFree(Some(text.0 as *const _));
                        path
                    }
                    Err(_) => None,
                }
            };
            if let Some(path) = path.filter(|p| p.is_dir() && Some(p) != home.as_ref()) {
                found.push((name, dunce::canonicalize(&path).unwrap_or(path)));
            }
        }
    }
    found
}
