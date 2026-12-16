//! Windows' own folder chooser (IFileOpenDialog with FOS_PICKFOLDERS), owned by the panel so it shows above it.
//! It runs on a thread of its own (its modal loop would otherwise run inside Slint's); the panel stays open while
//! it shows (pinned) and gets the answer back on the UI thread.

use std::path::PathBuf;

use slint::ComponentHandle;

use crate::Panel;

/// Asks for a folder; ``done`` runs on the UI thread with the folder chosen (not when the chooser is cancelled).
pub fn pick_folder(ui: &Panel, title: &str, done: impl FnOnce(&Panel, PathBuf) + Send + 'static) {
    let owner = crate::with_window(ui, |w| {
        use slint::winit_030::winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
        match w.window_handle().map(|h| h.as_raw()) {
            Ok(RawWindowHandle::Win32(handle)) => handle.hwnd.get(),
            _ => 0,
        }
    })
    .unwrap_or(0);
    let was_pinned = ui.get_pinned();
    ui.set_pinned(true);
    let (weak, title) = (ui.as_weak(), title.to_string());
    let _ = std::thread::Builder::new().name("folder chooser".into()).spawn(move || {
        let chosen = choose(owner, &title);
        let _ = weak.upgrade_in_event_loop(move |ui| {
            ui.set_pinned(was_pinned);
            crate::show_panel(&ui);
            if let Some(folder) = chosen {
                done(&ui, folder);
            }
        });
    });
}

#[cfg(windows)]
fn choose(owner: isize, title: &str) -> Option<PathBuf> {
    use windows::core::HSTRING;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED};
    use windows::Win32::UI::Shell::{FileOpenDialog, IFileOpenDialog, FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, SIGDN_FILESYSPATH};
    unsafe {
        let initialized = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let result = (|| -> windows::core::Result<PathBuf> {
            let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            dialog.SetOptions(dialog.GetOptions()? | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)?;
            dialog.SetTitle(&HSTRING::from(title))?;
            dialog.Show(Some(HWND(owner as *mut _)))?;
            let item = dialog.GetResult()?;
            let name = item.GetDisplayName(SIGDN_FILESYSPATH)?;
            let path = name.to_string().map_err(|_| windows::core::Error::empty())?;
            CoTaskMemFree(Some(name.0 as *const _));
            Ok(PathBuf::from(path))
        })();
        if initialized {
            CoUninitialize();
        }
        result.ok()
    }
}

#[cfg(not(windows))]
fn choose(_owner: isize, _title: &str) -> Option<PathBuf> {
    None
}
