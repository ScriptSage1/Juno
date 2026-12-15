//! Chat history: one readable JSON file per chat, shared with the Python app. A port of juno/chats.py.
//!
//! Files are named "2026-10-23 16-52 Summarize decisions.json" and written atomically (temp file, then rename), so a
//! crash never leaves half a chat behind. A chat is kept as JSON, so fields this version doesn't know survive a save.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{Local, TimeZone};
use serde::Serialize;
use serde_json::{json, Map, Value};

const TITLE_CHARS: usize = 60;
static LOCK: Mutex<()> = Mutex::new(());

/// A short title from the first question: one line, trimmed at a word boundary.
pub fn title_from(question: &str) -> String {
    let text = question.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= TITLE_CHARS {
        return if text.is_empty() { "New chat".into() } else { text };
    }
    let head: String = text.chars().take(TITLE_CHARS).collect();
    let cut = head.rsplit_once(' ').map(|x| x.0).unwrap_or("");
    let cut = if cut.is_empty() { head.as_str() } else { cut };
    format!("{}…", cut.trim_end_matches([',', '.', ';', ':']))
}

/// Title as a Windows-safe file name part.
pub fn safe_name(title: &str) -> String {
    let name: String = title.chars().map(|c| if "<>:\"/\\|?*".contains(c) || (c as u32) < 0x20 { ' ' } else { c }).collect();
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    let name: String = name.trim_matches([' ', '.']).chars().take(TITLE_CHARS).collect();
    let name = if name.is_empty() { "Chat".to_string() } else { name };
    let upper = name.to_uppercase();
    let reserved = ["CON", "PRN", "AUX", "NUL"].contains(&upper.as_str())
        || (1..10).any(|i| upper == format!("COM{i}") || upper == format!("LPT{i}"));
    if reserved { format!("{name} chat") } else { name }
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn new_id() -> String {
    let mut bytes = [0u8; 6];
    let _ = getrandom::fill(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A chat as stored: its JSON, plus the file it was read from.
#[derive(Debug, Clone)]
pub struct Chat {
    pub data: Map<String, Value>,
    pub file: Option<PathBuf>,
}

impl Chat {
    pub fn new(question: &str, model: &str) -> Chat {
        let t = now();
        let data = json!({"id": new_id(), "title": title_from(question), "created": t, "updated": t, "model": model, "messages": []});
        Chat { data: data.as_object().unwrap().clone(), file: None }
    }

    pub fn id(&self) -> &str {
        self.data.get("id").and_then(Value::as_str).unwrap_or("")
    }

    pub fn title(&self) -> &str {
        self.data.get("title").and_then(Value::as_str).unwrap_or("Chat")
    }

    pub fn messages(&self) -> &[Value] {
        self.data.get("messages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
    }

    pub fn push(&mut self, message: Value) {
        if let Some(Value::Array(items)) = self.data.get_mut("messages") {
            items.push(message);
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub id: String,
    pub title: String,
    pub created: f64,
    pub updated: f64,
    pub model: String,
    pub count: usize,
}

/// [('Today', …), ('Yesterday', …), ('Previous 7 days', …), ('Older', …)], empty groups left out.
pub fn group(chats: &[Summary]) -> Vec<(&'static str, Vec<Summary>)> {
    let today = Local::now().date_naive().and_hms_opt(0, 0, 0).unwrap();
    let today = Local.from_local_datetime(&today).earliest().map(|t| t.timestamp() as f64).unwrap_or(0.0);
    let bounds = [("Today", today), ("Yesterday", today - 86400.0), ("Previous 7 days", today - 7.0 * 86400.0)];
    let mut groups: Vec<(&'static str, Vec<Summary>)> = bounds.iter().map(|(n, _)| (*n, vec![])).chain([("Older", vec![])]).collect();
    for chat in chats {
        let when = if chat.updated != 0.0 { chat.updated } else { chat.created };
        let i = bounds.iter().position(|(_, start)| when >= *start).unwrap_or(3);
        groups[i].1.push(chat.clone());
    }
    groups.retain(|(_, items)| !items.is_empty());
    groups
}

pub struct ChatStore {
    pub folder: PathBuf,
}

fn normcase(path: &Path) -> String {
    let text = path.to_string_lossy().into_owned();
    if cfg!(windows) { text.replace('/', "\\").to_lowercase() } else { text }
}

impl ChatStore {
    pub fn new(folder: PathBuf) -> ChatStore {
        ChatStore { folder }
    }

    fn files(&self) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.folder)
            .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json") && p.is_file()).collect())
            .unwrap_or_default();
        files.sort();
        files
    }

    fn read(file: &Path) -> Option<Chat> {
        let text = std::fs::read_to_string(file).ok()?;
        let data: Map<String, Value> = serde_json::from_str::<Value>(&text).ok()?.as_object()?.clone();
        let id_ok = data.get("id").is_some_and(|v| v.as_str().is_some_and(|s| !s.is_empty()));
        if !id_ok || !data.get("messages").is_some_and(Value::is_array) {
            return None;
        }
        Some(Chat { data, file: Some(file.to_path_buf()) })
    }

    fn path_of(&self, id: &str) -> Option<PathBuf> {
        self.files().into_iter().find(|f| Self::read(f).is_some_and(|c| c.id() == id))
    }

    /// Chats newest first, as summaries; ``query`` filters by title and message text.
    pub fn list(&self, query: &str) -> Vec<Summary> {
        let query = crate::text::casefold(query.trim());
        let mut chats = vec![];
        for file in self.files() {
            let Some(chat) = Self::read(&file) else { continue };
            if !query.is_empty()
                && !crate::text::casefold(chat.title()).contains(&query)
                && !chat.messages().iter().any(|m| crate::text::casefold(m["content"].as_str().unwrap_or("")).contains(&query))
            {
                continue;
            }
            let number = |k: &str| chat.data.get(k).and_then(Value::as_f64).unwrap_or(0.0);
            chats.push(Summary {
                id: chat.id().into(),
                title: chat.data.get("title").and_then(Value::as_str).filter(|t| !t.is_empty()).unwrap_or("Chat").into(),
                created: number("created"),
                updated: number("updated"),
                model: chat.data.get("model").and_then(Value::as_str).unwrap_or("").into(),
                count: chat.messages().iter().filter(|m| m["role"] == "user").count(),
            });
        }
        chats.sort_by(|a, b| b.updated.partial_cmp(&a.updated).unwrap_or(std::cmp::Ordering::Equal));
        chats
    }

    pub fn load(&self, id: &str) -> Option<Chat> {
        self.path_of(id).and_then(|f| Self::read(&f))
    }

    /// Writes the chat (creating the folder if needed); returns its file. ``touch`` marks it as just used.
    pub fn save(&self, chat: &mut Chat, touch: bool) -> std::io::Result<PathBuf> {
        let updated = chat.data.get("updated").and_then(Value::as_f64).unwrap_or(0.0);
        if touch || updated == 0.0 {
            chat.data.insert("updated".into(), json!(now()));
        }
        let created = chat.data.get("created").and_then(Value::as_f64).filter(|c| *c != 0.0);
        let when = created.unwrap_or_else(|| chat.data["updated"].as_f64().unwrap_or(0.0));
        let stamp = Local.timestamp_opt(when as i64, 0).single().map(|t| t.format("%Y-%m-%d %H-%M").to_string()).unwrap_or_default();
        let _held = LOCK.lock().unwrap();
        std::fs::create_dir_all(&self.folder)?;
        let old = chat.file.clone().or_else(|| self.path_of(chat.id()));
        let name = safe_name(chat.title());
        let mut target = self.folder.join(format!("{stamp} {name}.json"));
        if target.exists() && old.as_ref().is_none_or(|o| normcase(&target) != normcase(o)) {
            target = self.folder.join(format!("{stamp} {name} {}.json", chat.id().chars().take(4).collect::<String>()));
        }
        let temp = target.with_extension("tmp");
        std::fs::write(&temp, serde_json::to_string_pretty(&Value::Object(chat.data.clone())).unwrap())?;
        std::fs::rename(&temp, &target)?;
        if let Some(old) = old.filter(|o| o.exists() && normcase(o) != normcase(&target)) {
            let _ = std::fs::remove_file(old); // the title changed, so the file name did too
        }
        chat.file = Some(target.clone());
        Ok(target)
    }

    pub fn rename(&self, id: &str, title: &str) -> Option<Chat> {
        let mut chat = self.load(id)?;
        let title: String = title.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(120).collect();
        if !title.is_empty() {
            chat.data.insert("title".into(), json!(title));
        }
        self.save(&mut chat, false).ok()?;
        Some(chat)
    }

    pub fn delete(&self, id: &str) -> Option<Chat> {
        let file = self.path_of(id)?;
        let chat = Self::read(&file);
        std::fs::remove_file(&file).ok()?;
        chat
    }

    pub fn delete_all(&self) -> usize {
        self.files().into_iter().filter(|f| Self::read(f).is_some() && std::fs::remove_file(f).is_ok()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_and_names() {
        assert_eq!(title_from("  what   is\nthe plan "), "what is the plan");
        assert_eq!(title_from(""), "New chat");
        let long = "word ".repeat(30);
        assert!(title_from(&long).ends_with('…') && title_from(&long).chars().count() <= 61);
        assert_eq!(safe_name("a/b: c?"), "a b c");
        assert_eq!(safe_name("con"), "con chat");
        assert_eq!(safe_name("..."), "Chat");
    }
}
