//! Whether a newer Juno has been released (new in the Rust app; the Python app has none).
//!
//! Once a day (settings' check_updates, on by default) the app asks GitHub for Juno's releases and compares the newest
//! one with its own version. Only finished releases whose tag is a version count ("v0.2.0", "0.2.1"): drafts,
//! pre-releases, test tags ("v0.1.0-test2" is older than 0.1.0, as in semantic versioning) and other releases (the model
//! files) are left out. A version is announced once: ``mark_notified`` remembers it in JUNO_HOME\updates.json, with the
//! time of the last check. The request carries nothing about the user or their files. Juno never installs anything
//! itself: the notice opens the release page.

use std::cmp::Ordering;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

pub const RELEASES: &str = "https://api.github.com/repos/ScriptSage1/Juno/releases?per_page=30";

/// RELEASES, or JUNO_UPDATES_URL (for trying the notice against a local server; fetch takes only https or 127.0.0.1).
pub fn releases_url() -> String {
    std::env::var("JUNO_UPDATES_URL").ok().filter(|u| !u.is_empty()).unwrap_or_else(|| RELEASES.to_string())
}
/// How often GitHub is asked.
pub const EVERY: Duration = Duration::from_secs(24 * 3600);

/// This build's version (the workspace's, as Juno's releases are tagged).
pub fn current() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[derive(Debug, Clone, PartialEq)]
pub struct Release {
    /// '0.2.0'
    pub version: String,
    pub tag: String,
    pub name: String,
    /// the release page
    pub url: String,
}

/// (major, minor, patch, pre-release) of 'v1.2.3' or '1.2.3-beta'; None for any other tag.
fn parse(tag: &str) -> Option<(u64, u64, u64, Option<String>)> {
    let text = tag.trim().trim_start_matches(['v', 'V']);
    let (core, pre) = match text.split_once('-') {
        Some((core, pre)) => (core, Some(pre.to_string())),
        None => (text, None),
    };
    let mut parts = core.split('.');
    let numbers = (parts.next()?.parse().ok()?, parts.next()?.parse().ok()?, parts.next().unwrap_or("0").parse().ok()?);
    if parts.next().is_some() {
        return None;
    }
    Some((numbers.0, numbers.1, numbers.2, pre))
}

/// Semantic versioning's order: a pre-release comes before its release.
pub fn compare(a: &str, b: &str) -> Option<Ordering> {
    let (a, b) = (parse(a)?, parse(b)?);
    Some((a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)).then_with(|| match (&a.3, &b.3) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(x), Some(y)) => x.cmp(y),
    }))
}

/// The newest finished release in GitHub's list (a JSON array), or None.
pub fn newest(list: &Value) -> Option<Release> {
    list.as_array()?
        .iter()
        .filter(|r| !r["draft"].as_bool().unwrap_or(false) && !r["prerelease"].as_bool().unwrap_or(false))
        .filter_map(|r| {
            let tag = r["tag_name"].as_str()?;
            parse(tag)?;
            Some(Release {
                version: tag.trim().trim_start_matches(['v', 'V']).to_string(),
                tag: tag.to_string(),
                name: r["name"].as_str().unwrap_or(tag).to_string(),
                url: r["html_url"].as_str().unwrap_or_default().to_string(),
            })
        })
        .max_by(|a, b| compare(&a.version, &b.version).unwrap_or(Ordering::Equal))
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn state(home: &Path) -> Value {
    std::fs::read_to_string(home.join("updates.json")).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_else(|| json!({}))
}

fn write_state(home: &Path, state: &Value) {
    let _ = std::fs::create_dir_all(home);
    let temp = home.join("updates.tmp");
    if std::fs::write(&temp, serde_json::to_string_pretty(state).unwrap_or_default()).is_ok() {
        let _ = std::fs::rename(&temp, home.join("updates.json"));
    }
}

/// Asks ``url`` (RELEASES; https only, or a local test server) for the releases.
pub fn fetch(url: &str) -> Result<Value, String> {
    if !(url.starts_with("https://") || url.starts_with("http://127.0.0.1:")) {
        return Err(format!("{url} is not an https address"));
    }
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(20))).tls_config(crate::providers::tls()).build().into();
    let mut response = agent
        .get(url)
        .header("User-Agent", "Juno")
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| format!("Could not check for updates: {e}"))?;
    response.body_mut().read_json::<Value>().map_err(|e| format!("Could not check for updates: {e}"))
}

/// A newer release to announce, or None: asks ``url`` at most once per EVERY (``force``: now), and leaves out a version
/// already announced. The last answer is kept, so a check within the day still finds a release not yet announced.
pub fn check(home: &Path, url: &str, force: bool) -> Result<Option<Release>, String> {
    let mut known = state(home);
    let due = force || now() - known["checked"].as_f64().unwrap_or(0.0) >= EVERY.as_secs_f64();
    let release = if due {
        let found = newest(&fetch(url)?);
        known["checked"] = json!(now());
        known["latest"] = match &found {
            Some(r) => json!({"version": r.version, "tag": r.tag, "name": r.name, "url": r.url}),
            None => Value::Null,
        };
        write_state(home, &known);
        found
    } else {
        let latest = &known["latest"];
        latest["version"].as_str().map(|version| Release {
            version: version.into(),
            tag: latest["tag"].as_str().unwrap_or(version).into(),
            name: latest["name"].as_str().unwrap_or(version).into(),
            url: latest["url"].as_str().unwrap_or_default().into(),
        })
    };
    let notified: Vec<&str> = known["notified"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    Ok(release.filter(|r| compare(&r.version, current()) == Some(Ordering::Greater) && !notified.contains(&r.version.as_str())))
}

/// Remembers that ``version`` was announced (it is not announced again).
pub fn mark_notified(home: &Path, version: &str) {
    let mut known = state(home);
    let mut notified: Vec<Value> = known["notified"].as_array().cloned().unwrap_or_default();
    if !notified.iter().any(|v| v.as_str() == Some(version)) {
        notified.push(json!(version));
    }
    known["notified"] = Value::Array(notified);
    write_state(home, &known);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_in_order() {
        assert_eq!(compare("0.2.0", "0.1.0"), Some(Ordering::Greater));
        assert_eq!(compare("v0.1.0-test2", "0.1.0"), Some(Ordering::Less));
        assert_eq!(compare("0.10.0", "0.9.9"), Some(Ordering::Greater));
        assert_eq!(compare("1.0", "1.0.0"), Some(Ordering::Equal));
        assert_eq!(compare("models-embeddinggemma-2", "0.1.0"), None);
        assert_eq!(compare("0.2.0-beta", "0.2.0-alpha"), Some(Ordering::Greater));
    }

    fn release(tag: &str, draft: bool, pre: bool) -> Value {
        json!({"tag_name": tag, "name": format!("Juno {tag}"), "html_url": format!("https://github.com/x/releases/tag/{tag}"),
               "draft": draft, "prerelease": pre})
    }

    #[test]
    fn the_newest_finished_release_counts() {
        let list = json!([
            release("models-embeddinggemma-2", false, false),
            release("v0.3.0", true, false),
            release("v0.2.5", false, true),
            release("v0.2.0", false, false),
            release("v0.1.0-test2", false, false),
        ]);
        let found = newest(&list).unwrap();
        assert_eq!((found.version.as_str(), found.tag.as_str()), ("0.2.0", "v0.2.0"));
        assert_eq!(newest(&json!([release("models-embeddinggemma-2", false, false)])), None);
    }

    fn serve(body: String) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://127.0.0.1:{}/releases", listener.local_addr().unwrap().port());
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = hits.clone();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let mut buffer = [0u8; 4096];
                let _ = stream.read(&mut buffer);
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let head = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(body.as_bytes());
            }
        });
        (url, hits)
    }

    #[test]
    fn a_newer_release_is_announced_once_and_asked_once_a_day() {
        let home = std::env::temp_dir().join(format!("juno-updates-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let (url, hits) = serve(json!([release("v99.0.0", false, false), release("v0.0.1", false, false)]).to_string());
        let found = check(&home, &url, false).unwrap().unwrap();
        assert_eq!(found.version, "99.0.0");
        assert_eq!(check(&home, &url, false).unwrap().unwrap().version, "99.0.0"); // from the day's answer
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        mark_notified(&home, "99.0.0");
        assert_eq!(check(&home, &url, false).unwrap(), None);
        assert_eq!(check(&home, &url, true).unwrap(), None); // asked again, still announced already
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);
        let (older, _) = serve(json!([release("v0.0.1", false, false)]).to_string());
        assert_eq!(check(&home, &older, true).unwrap(), None);
        assert!(fetch("http://example.com/releases").is_err());
        let _ = std::fs::remove_dir_all(&home);
    }

    /// The real GitHub API over https (network; run with --ignored): Windows' TLS is set up for Juno's agents.
    #[test]
    #[ignore]
    fn github_answers_over_https() {
        let found = fetch(RELEASES);
        assert!(found.is_ok(), "{found:?}");
    }
}
