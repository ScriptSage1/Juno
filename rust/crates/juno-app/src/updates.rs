//! The notice that a newer Juno is released (juno-core::updates does the asking).
//!
//! A thread asks juno-core every hour whether there is a release to announce; juno-core goes to GitHub at most once a
//! day and announces each version once. When there is one, the tray icon shows a Windows notification ("Juno 0.2.0 is
//! available") and the tray menu gets "Get Juno 0.2.0…": both open the release page. Juno never installs anything.
//! Settings' check_updates (on by default) is read before every check, so turning it off stops the asking.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use juno_core::updates::{self, Release};

/// The release page of the version announced, opened by a click on the notification or the menu item.
static PAGE: Mutex<Option<String>> = Mutex::new(None);

pub fn page() -> Option<String> {
    PAGE.lock().unwrap().clone()
}

pub fn open_page() {
    if let Some(url) = page() {
        open_url(&url);
    }
}

/// Opens an https address in the default browser.
pub fn open_url(url: &str) {
    if url.starts_with("https://") {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // rundll32 opens the address in the default browser without a console window
            let _ = std::process::Command::new("rundll32.exe").args(["url.dll,FileProtocolHandler", url]).creation_flags(0x0800_0000).spawn();
        }
        #[cfg(not(windows))]
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
}

/// Starts the hourly check; ``found`` runs (on this thread) with each release to announce.
pub fn watch(home: PathBuf, found: impl Fn(Release) + Send + 'static) {
    let _ = std::thread::Builder::new().name("updates".into()).spawn(move || {
        std::thread::sleep(Duration::from_secs(60)); // not while Juno starts
        loop {
            if juno_core::settings::Settings::load(&home).check_updates {
                match updates::check(&home, &updates::releases_url(), false) {
                    Ok(Some(release)) => {
                        *PAGE.lock().unwrap() = Some(release.url.clone());
                        updates::mark_notified(&home, &release.version);
                        found(release);
                    }
                    Ok(None) => {}
                    Err(problem) => eprintln!("{problem}"),
                }
            }
            std::thread::sleep(Duration::from_secs(3600));
        }
    });
}

/// The notification's words.
pub fn words(release: &Release) -> (String, String) {
    (
        format!("Juno {} is available", release.version),
        format!("You have Juno {}. Click to open the download page.", updates::current()),
    )
}

#[cfg(windows)]
pub mod tray {
    //! A notification from the tray icon (Shell_NotifyIconW with NIF_INFO, shown by Windows 10 and 11 as a toast),
    //! and a click on it (NIN_BALLOONUSERCLICK, which tray-icon's window passes over: its window procedure is wrapped).

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::UI::Shell::{Shell_NotifyIconW, NIF_INFO, NIIF_USER, NIM_MODIFY, NOTIFYICONDATAW};
    use windows_sys::Win32::UI::WindowsAndMessaging::{CallWindowProcW, SetWindowLongPtrW, GWLP_WNDPROC, WM_USER, WNDPROC};

    /// tray-icon's callback message.
    const TRAY_MESSAGE: u32 = 6002;
    /// tray-icon numbers its icons from a counter it shares with its ids (Juno's one icon is 2 today): the notice goes
    /// to the first of these numbers that names an icon of the window (Juno has one).
    const ICON_IDS: std::ops::RangeInclusive<u32> = 1..=8;
    const NIN_BALLOONUSERCLICK: u32 = WM_USER + 5;

    static mut PREVIOUS: WNDPROC = None;

    unsafe extern "system" fn procedure(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if message == TRAY_MESSAGE && (lparam as u32 & 0xffff) == NIN_BALLOONUSERCLICK {
            super::open_page();
        }
        unsafe { CallWindowProcW(PREVIOUS, hwnd, message, wparam, lparam) }
    }

    /// Hears clicks on notifications from the tray icon whose window is ``hwnd`` (once, on the UI thread).
    pub fn listen(hwnd: HWND) {
        unsafe {
            let previous = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, procedure as *const () as usize as isize);
            PREVIOUS = std::mem::transmute::<isize, WNDPROC>(previous);
        }
    }

    fn wide<const N: usize>(text: &str) -> [u16; N] {
        let mut out = [0u16; N];
        for (slot, unit) in out.iter_mut().take(N - 1).zip(text.encode_utf16()) {
            *slot = unit;
        }
        out
    }

    /// Shows ``title`` and ``text`` from the tray icon whose window is ``hwnd``, with Juno's icon.
    pub fn notify(hwnd: HWND, title: &str, text: &str) -> bool {
        unsafe {
            let mut data: NOTIFYICONDATAW = std::mem::zeroed();
            data.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
            data.hWnd = hwnd;
            data.uFlags = NIF_INFO;
            data.szInfoTitle = wide(title);
            data.szInfo = wide(text);
            data.dwInfoFlags = NIIF_USER;
            ICON_IDS.into_iter().any(|id| {
                data.uID = id;
                Shell_NotifyIconW(NIM_MODIFY, &data) != 0
            })
        }
    }
}
