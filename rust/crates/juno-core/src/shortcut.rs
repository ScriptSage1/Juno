//! Windows shortcuts (.lnk files) through the shell's own IShellLinkW and IPersistFile interfaces (juno/shortcut.py).
//!
//! Inside Juno's own process: a program with no window that starts a hidden PowerShell to write into the Startup
//! folder is what malware does, and Microsoft Defender flagged the Python Juno.exe as a trojan for it.

use std::path::{Path, PathBuf};

use serde::Serialize;

pub const SW_SHOWNORMAL: i32 = 1;
pub const SW_SHOWMINNOACTIVE: i32 = 7;

/// What a shortcut starts, as shortcut.read returns it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Link {
    pub target: String,
    pub arguments: String,
    pub workdir: String,
    pub icon: String,
    pub icon_index: i32,
    pub show: i32,
    pub description: String,
}

#[cfg(windows)]
mod com {
    use super::*;
    use windows::core::{Interface, HSTRING};
    use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, IPersistFile, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, STGM_READ,
    };
    use windows::Win32::UI::Shell::{IShellLinkW, ShellLink};
    use windows::Win32::UI::WindowsAndMessaging::SHOW_WINDOW_CMD;

    const BUFFER: usize = 32768; // characters; the longest path Windows allows

    /// COM set up for one call on this thread (and released after, when it was set up here).
    struct Apartment(bool);

    impl Apartment {
        fn enter() -> Result<Apartment, String> {
            let started = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
            if started.is_err() && started != RPC_E_CHANGED_MODE {
                return Err(format!("CoInitializeEx failed ({started:?})"));
            }
            Ok(Apartment(started.is_ok()))
        }
    }

    impl Drop for Apartment {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    fn objects() -> Result<(IShellLinkW, IPersistFile), String> {
        let link: IShellLinkW = unsafe { CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER) }.map_err(|e| format!("CoCreateInstance failed: {e}"))?;
        let file: IPersistFile = link.cast().map_err(|e| format!("QueryInterface(IPersistFile) failed: {e}"))?;
        Ok((link, file))
    }

    fn text(buffer: &[u16]) -> String {
        let end = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
        String::from_utf16_lossy(&buffer[..end])
    }

    pub fn write(path: &Path, link: &Link) -> Result<(), String> {
        let _com = Apartment::enter()?;
        let (shell, file) = objects()?;
        let fail = |what: &'static str| move |e: windows::core::Error| format!("{what} failed: {e}");
        unsafe {
            shell.SetPath(&HSTRING::from(link.target.as_str())).map_err(fail("SetPath"))?;
            shell.SetArguments(&HSTRING::from(link.arguments.as_str())).map_err(fail("SetArguments"))?;
            shell.SetWorkingDirectory(&HSTRING::from(link.workdir.as_str())).map_err(fail("SetWorkingDirectory"))?;
            shell.SetIconLocation(&HSTRING::from(link.icon.as_str()), link.icon_index).map_err(fail("SetIconLocation"))?;
            shell.SetShowCmd(SHOW_WINDOW_CMD(link.show)).map_err(fail("SetShowCmd"))?;
            shell.SetDescription(&HSTRING::from(link.description.as_str())).map_err(fail("SetDescription"))?;
            file.Save(&HSTRING::from(path.as_os_str()), true).map_err(fail("IPersistFile.Save"))?;
        }
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Link, String> {
        let _com = Apartment::enter()?;
        let (shell, file) = objects()?;
        let fail = |what: &'static str| move |e: windows::core::Error| format!("{what} failed: {e}");
        let mut buffer = vec![0u16; BUFFER];
        let mut found = Link::default();
        unsafe {
            file.Load(&HSTRING::from(path.as_os_str()), STGM_READ).map_err(fail("IPersistFile.Load"))?;
            shell.GetPath(&mut buffer, std::ptr::null_mut(), 0).map_err(fail("GetPath"))?;
            found.target = text(&buffer);
            buffer.fill(0);
            shell.GetArguments(&mut buffer).map_err(fail("GetArguments"))?;
            found.arguments = text(&buffer);
            buffer.fill(0);
            shell.GetWorkingDirectory(&mut buffer).map_err(fail("GetWorkingDirectory"))?;
            found.workdir = text(&buffer);
            buffer.fill(0);
            shell.GetDescription(&mut buffer).map_err(fail("GetDescription"))?;
            found.description = text(&buffer);
            buffer.fill(0);
            shell.GetIconLocation(&mut buffer, &mut found.icon_index).map_err(fail("GetIconLocation"))?;
            found.icon = text(&buffer);
            found.show = shell.GetShowCmd().map_err(fail("GetShowCmd"))?.0;
        }
        Ok(found)
    }
}

/// Creates or replaces the shortcut ``path``.
pub fn write(path: &Path, link: &Link) -> Result<(), String> {
    #[cfg(windows)]
    return com::write(path, link);
    #[cfg(not(windows))]
    {
        let _ = (path, link);
        Err("Shortcuts are only made on Windows".into())
    }
}

/// What the shortcut ``path`` starts.
pub fn read(path: &Path) -> Result<Link, String> {
    #[cfg(windows)]
    return com::read(path);
    #[cfg(not(windows))]
    {
        let _ = path;
        Err("Shortcuts are only read on Windows".into())
    }
}

/// os.path.normcase(os.path.abspath(a)) == the same of b: how Python compares a shortcut's paths.
pub fn same(a: &str, b: &Path) -> bool {
    if a.is_empty() {
        return false;
    }
    let absolute = |p: &Path| -> String {
        let p: PathBuf = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        let text = p.to_string_lossy().into_owned();
        if cfg!(windows) { text.replace('/', "\\").to_lowercase() } else { text }
    };
    absolute(Path::new(a)) == absolute(b)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn write_then_read() {
        let folder = std::env::temp_dir().join(format!("juno-link-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("Test.lnk");
        let target = std::env::current_exe().unwrap();
        let link = Link {
            target: target.to_string_lossy().into_owned(),
            arguments: "--startup".into(),
            workdir: folder.to_string_lossy().into_owned(),
            icon: target.to_string_lossy().into_owned(),
            icon_index: 0,
            show: SW_SHOWMINNOACTIVE,
            description: "Juno (starts hidden in the tray)".into(),
        };
        write(&path, &link).unwrap();
        assert_eq!(read(&path).unwrap(), link);
        assert!(same(&link.target.to_uppercase(), &target));
        let _ = std::fs::remove_dir_all(&folder);
    }
}
