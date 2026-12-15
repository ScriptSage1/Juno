//! API keys in Windows Credential Manager, where the Python app's keyring keeps them (service 'Juno', the old
//! service 'Alfred' read as a fallback). Reading only: keys are added in Settings, which stays with Python for now.
//!
//! keyring's Windows backend stores a generic credential whose target is the service name when it holds the only
//! user, else '<user>@<service>'; the secret is UTF-16.

const SERVICE: &str = "Juno";
const OLD_SERVICE: &str = "Alfred";

#[cfg(windows)]
fn read(target: &str) -> Option<(String, String)> {
    use windows_sys::Win32::Security::Credentials::{CredFree, CredReadW, CREDENTIALW, CRED_TYPE_GENERIC};
    let wide: Vec<u16> = target.encode_utf16().chain(Some(0)).collect();
    let mut found: *mut CREDENTIALW = std::ptr::null_mut();
    // SAFETY: CredReadW fills ``found`` with a credential that CredFree releases; it is read before that.
    unsafe {
        if CredReadW(wide.as_ptr(), CRED_TYPE_GENERIC, 0, &mut found) == 0 || found.is_null() {
            return None;
        }
        let credential = &*found;
        let user = if credential.UserName.is_null() {
            String::new()
        } else {
            let mut n = 0;
            while *credential.UserName.add(n) != 0 {
                n += 1;
            }
            String::from_utf16_lossy(std::slice::from_raw_parts(credential.UserName, n))
        };
        let blob = std::slice::from_raw_parts(credential.CredentialBlob, credential.CredentialBlobSize as usize);
        let units: Vec<u16> = blob.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let secret = String::from_utf16_lossy(&units);
        CredFree(found as _);
        Some((user, secret))
    }
}

#[cfg(not(windows))]
fn read(_target: &str) -> Option<(String, String)> {
    None
}

fn get_from(service: &str, name: &str) -> Option<String> {
    match read(service) {
        Some((user, secret)) if user == name => Some(secret),
        _ => read(&format!("{name}@{service}")).map(|(_, secret)| secret),
    }
    .filter(|s| !s.is_empty())
}

/// The key saved under ``name`` ('anthropic', 'openai', 'compatible'), or ''.
pub fn get(name: &str) -> String {
    get_from(SERVICE, name).or_else(|| get_from(OLD_SERVICE, name)).unwrap_or_default()
}

pub fn has(name: &str) -> bool {
    !get(name).is_empty()
}
