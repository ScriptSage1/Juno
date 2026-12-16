//! Settings → AI tools, and the chat-model accounts (show_other_tools, connect_tool, show_accounts and account_action
//! in juno/ui.py).
//!
//! AI tools: one row per tool found on this PC, connected or removed on a thread (the CLIs take seconds, and connecting
//! starts the server once to check it), the entry for any other tool, the tools that asked (Allowed / Remove) and the
//! latest requests from the data folder. Accounts: the Claude and ChatGPT plans (their CLIs are asked on a thread) and
//! the API keys, which go to Windows Credential Manager (juno_core::keys) and are never shown again.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use juno_core::connect::{self, TOOLS};
use juno_core::runtime::Runtime;
use juno_core::{keys, mcp, providers, Settings};
use serde_json::{json, Map, Value};
use slint::{ComponentHandle, ModelRc, VecModel};

use crate::{AccountRow, ClientRow, Panel, Prefs, ToolRow};

const CALLS_SHOWN: usize = 6;
const CALLS_MAX: usize = 50;
/// The plans (Ask Juno page) and the API keys (Advanced): kind, title, what it is, its first action.
const PLANS: [(&str, &str, &str, &str); 2] =
    [("claude_code", "Claude", "Your Pro or Max plan", "Sign in…"), ("codex", "ChatGPT", "Your Plus or Pro plan", "Sign in…")];
const API_KEYS: [(&str, &str, &str, &str); 3] = [
    ("anthropic", "Claude API", "Pay as you go with an API key", "Add key…"),
    ("openai", "OpenAI API", "Pay as you go with an API key", "Add key…"),
    ("compatible", "Custom server", "Any OpenAI-compatible server: OpenRouter, Groq, LM Studio…", "Key…"),
];

#[derive(Default)]
struct State {
    /// tools being connected or removed
    busy: HashSet<String>,
    /// what each tool found says (asking takes a moment: filled on a thread)
    tools: Vec<(String, String, String)>,
    calls_limit: usize,
    /// each account's (state, detail), from its provider
    accounts: HashMap<String, (String, String)>,
    /// the account whose key is being typed
    key_kind: String,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State { calls_limit: CALLS_SHOWN, ..Default::default() });
}

fn notice(ui: &Panel, text: &str, bad: bool) {
    let prefs = ui.global::<Prefs>();
    prefs.set_notice(text.into());
    prefs.set_notice_bad(bad);
}

fn runtime() -> Option<Arc<Runtime>> {
    crate::settings_ui::runtime()
}

/// Wires the callbacks only this page has.
pub fn install(ui: &Panel) {
    let prefs = ui.global::<Prefs>();
    let weak = ui.as_weak();
    prefs.on_set_client({
        let weak = weak.clone();
        move |name, on| {
            if let Some(ui) = weak.upgrade() {
                let home = crate::settings_ui::home();
                if let Err(error) = mcp::set_allowed(&home, &name, on) {
                    notice(&ui, &format!("Couldn’t save that: {error}"), true);
                }
                fill(&ui);
            }
        }
    });
    prefs.on_save_key({
        let weak = weak.clone();
        move |kind, value| {
            if let Some(ui) = weak.upgrade() {
                save_key(&ui, &kind, &value);
            }
        }
    });
    prefs.on_set_text({
        let weak = weak.clone();
        move |key, value| {
            if let Some(ui) = weak.upgrade() {
                if key == "compatible_base_url" {
                    let value = value.trim().to_string();
                    let before = juno_core::settings::stored(&crate::settings_ui::home()).get(key.as_str()).and_then(Value::as_str).unwrap_or("").to_string();
                    if value != before {
                        let mut changes = Map::new();
                        changes.insert(key.to_string(), json!(value));
                        match juno_core::settings::save_changes(&crate::settings_ui::home(), &changes) {
                            Ok(()) => notice(&ui, if value.is_empty() { "Server address removed" } else { "Server address saved" }, false),
                            Err(error) => notice(&ui, &format!("Couldn’t save settings: {error}"), true),
                        }
                        refresh(&ui);
                    }
                }
            }
        }
    });
}

/// Settings opened: ask the tools and the accounts again (on threads), and fill what is known now.
pub fn refresh(ui: &Panel) {
    let weak = ui.as_weak();
    let _ = std::thread::Builder::new().name("ai tools".into()).spawn(move || {
        let tools: Vec<(String, String, String)> = TOOLS
            .iter()
            .filter(|t| t.found())
            .map(|t| {
                let status = t.status();
                (t.id().to_string(), status.state.to_string(), status.detail)
            })
            .collect();
        let _ = weak.upgrade_in_event_loop(move |ui| {
            STATE.with_borrow_mut(|s| s.tools = tools);
            fill(&ui);
        });
    });
    let Some(runtime) = runtime() else { return };
    let weak = ui.as_weak();
    let home = crate::settings_ui::home();
    let _ = std::thread::Builder::new().name("accounts".into()).spawn(move || {
        let settings = Settings::load(&home);
        let accounts: HashMap<String, (String, String)> = PLANS
            .iter()
            .chain(API_KEYS.iter())
            .map(|(kind, ..)| {
                let status = providers::for_settings(&settings, runtime.clone(), Some(kind), Some("")).status();
                (kind.to_string(), (status.state, status.detail))
            })
            .collect();
        let _ = weak.upgrade_in_event_loop(move |ui| {
            STATE.with_borrow_mut(|s| s.accounts = accounts);
            fill(&ui);
        });
    });
    fill(ui);
}

/// Fills the AI tools page and the account rows from what is known.
pub fn fill(ui: &Panel) {
    let home = crate::settings_ui::home();
    let prefs = ui.global::<Prefs>();
    let (busy, tools, limit, accounts, key_kind) =
        STATE.with_borrow(|s| (s.busy.clone(), s.tools.clone(), s.calls_limit, s.accounts.clone(), s.key_kind.clone()));

    let rows: Vec<ToolRow> = tools
        .iter()
        .filter_map(|(id, state, detail)| {
            let tool = connect::tool(id)?;
            let working = busy.contains(id);
            Some(ToolRow {
                id: id.into(),
                name: tool.name().into(),
                caption: if working { "Working…".into() } else { detail.into() },
                button: match state.as_str() {
                    "connected" => "Remove",
                    "outdated" => "Update",
                    _ => "Connect",
                }
                .into(),
                busy: working,
            })
        })
        .collect();
    prefs.set_tools(ModelRc::new(VecModel::from(rows)));
    prefs.set_tool_command(connect::command_line().into());
    let clients: Vec<ClientRow> = mcp::list_clients(&home)
        .into_iter()
        .map(|(name, info)| ClientRow { name: name.into(), allowed: info.get("allowed").and_then(Value::as_bool) == Some(true) })
        .collect();
    prefs.set_clients(ModelRc::new(VecModel::from(clients)));
    let lines: Vec<String> = mcp::recent_calls(&home, CALLS_MAX).iter().map(mcp::call_text).collect();
    prefs.set_calls(if lines.is_empty() { "No requests yet.".into() } else { lines.iter().take(limit).cloned().collect::<Vec<_>>().join("\n").into() });
    prefs.set_calls_more(
        if lines.len() <= CALLS_SHOWN {
            String::new()
        } else if limit > CALLS_SHOWN {
            "Show fewer".into()
        } else {
            format!("Show more ({})", lines.len() - CALLS_SHOWN)
        }
        .into(),
    );

    let account = |&(kind, title, plan, first): &(&str, &str, &str, &str)| {
        let (state, detail) = accounts.get(kind).cloned().unwrap_or_else(|| ("checking".into(), String::new()));
        let mut caption = match state.as_str() {
            "checking" => format!("{plan} · checking…"),
            "no_key" => format!("{plan} · {}", if kind == "compatible" { "no address yet" } else { "no key yet" }),
            "missing" => format!("{plan} · not installed"),
            _ if detail.is_empty() => plan.to_string(),
            _ => detail.clone(),
        };
        let mut button = first.to_string();
        match kind {
            "claude_code" | "codex" => {
                caption = match state.as_str() {
                    "ready" => "Signed in".into(),
                    "signed_out" => "Not signed in".into(),
                    "missing" => "Its command-line tool is not installed".into(),
                    _ => caption,
                };
                button = match state.as_str() {
                    "ready" => "Re-check",
                    "missing" => "How to install",
                    _ => "Sign in…",
                }
                .into();
            }
            "anthropic" | "openai" if state == "ready" => button = "Remove key".into(),
            "compatible" if keys::has("compatible") => button = "Remove key".into(),
            _ => {}
        }
        AccountRow {
            kind: kind.into(),
            title: title.into(),
            caption: caption.into(),
            button: button.into(),
            dot: match state.as_str() {
                "ready" => 1,
                "signed_out" => 2,
                "unreachable" => 3,
                _ => 0,
            },
            experimental: matches!(kind, "claude_code" | "codex"),
        }
    };
    prefs.set_plans(ModelRc::new(VecModel::from(PLANS.iter().map(account).collect::<Vec<_>>())));
    prefs.set_api_keys(ModelRc::new(VecModel::from(API_KEYS.iter().map(account).collect::<Vec<_>>())));
    let stored = juno_core::settings::stored(&home);
    prefs.set_server_url(stored.get("compatible_base_url").and_then(Value::as_str).unwrap_or("").into());
    prefs.set_key_kind(key_kind.as_str().into());
    prefs.set_key_prompt(
        match key_kind.as_str() {
            "anthropic" => "Paste your Anthropic API key (from console.anthropic.com). It’s stored in Windows Credential Manager.",
            "openai" => "Paste your OpenAI API key (from platform.openai.com). It’s stored in Windows Credential Manager.",
            "compatible" => "Paste the API key for your custom server (leave empty if it needs none). It’s stored in Windows Credential Manager.",
            _ => "",
        }
        .into(),
    );
}

/// A button of this page; false when ``verb`` is not one of them.
pub fn action(ui: &Panel, verb: &str, key: &str) -> bool {
    match verb {
        "connect" => connect_tool(ui, key),
        "copy-tool" => match copy_text(&connect::other_tool_json()) {
            Ok(()) => notice(ui, "Copied the server entry for your AI tool’s MCP settings", false),
            Err(error) => notice(ui, &format!("Couldn’t copy: {error}"), true),
        },
        "client-remove" => {
            let home = crate::settings_ui::home();
            if let Some((name, _)) = key.parse::<usize>().ok().and_then(|i| mcp::list_clients(&home).into_iter().nth(i)) {
                match mcp::remove_client(&home, &name) {
                    Ok(()) => notice(ui, &format!("Forgot {name}: it is asked again next time"), false),
                    Err(error) => notice(ui, &format!("Couldn’t save that: {error}"), true),
                }
            }
            fill(ui);
        }
        "more-calls" => {
            STATE.with_borrow_mut(|s| s.calls_limit = if s.calls_limit > CALLS_SHOWN { CALLS_SHOWN } else { CALLS_MAX });
            fill(ui);
        }
        "account" => account_action(ui, key),
        "key-cancel" => {
            STATE.with_borrow_mut(|s| s.key_kind.clear());
            fill(ui);
        }
        _ => return false,
    }
    true
}

/// Connects (or updates, or removes) Juno in one AI tool on a thread.
fn connect_tool(ui: &Panel, id: &str) {
    let Some(tool) = connect::tool(id) else { return };
    let remove = STATE.with_borrow(|s| s.tools.iter().any(|(t, state, _)| t == id && state == "connected"));
    if !STATE.with_borrow_mut(|s| s.busy.insert(id.to_string())) {
        return;
    }
    fill(ui);
    let weak = ui.as_weak();
    let _ = std::thread::Builder::new().name(format!("connect {id}")).spawn(move || {
        let result = if remove { tool.disconnect(connect::NAME) } else { tool.connect() };
        let open_now = !remove && result.is_ok() && !connect::open_tools(&[tool]).is_empty();
        let _ = weak.upgrade_in_event_loop(move |ui| {
            STATE.with_borrow_mut(|s| s.busy.remove(tool.id()));
            let name = tool.name();
            match result {
                Err(error) => notice(&ui, &format!("{name}: {error}"), true),
                Ok(()) if remove => notice(&ui, &format!("Removed Juno from {name}"), false),
                Ok(()) if open_now => {
                    notice(&ui, &format!("Connected to {name}. Quit it from its tray icon and reopen it: while it is open it can undo this"), true)
                }
                Ok(()) => notice(&ui, &format!("Connected to {name} and checked that it can start Juno. If it is open, restart it"), false),
            }
            refresh(&ui);
        });
    });
}

fn account_action(ui: &Panel, kind: &str) {
    let state = STATE.with_borrow(|s| s.accounts.get(kind).map(|a| a.0.clone()).unwrap_or_default());
    match kind {
        "claude_code" | "codex" => match state.as_str() {
            "missing" => notice(
                ui,
                if kind == "claude_code" {
                    "Claude Code wasn’t found. Install the Claude desktop app, or run: npm i -g @anthropic-ai/claude-code"
                } else {
                    "Codex wasn’t found. Install the Codex app, or run: npm i -g @openai/codex"
                },
                true,
            ),
            "ready" => {
                notice(ui, "Checking…", false);
                refresh(ui);
            }
            _ => match sign_in(kind) {
                Ok(()) => notice(ui, "Finish signing in in the window that opened, then press Re-check", false),
                Err(error) => notice(ui, &error, true),
            },
        },
        _ => {
            let has = keys::has(kind);
            if has && (kind == "compatible" || state == "ready") {
                keys::delete(kind);
                notice(ui, "Key removed from Windows Credential Manager", false);
                refresh(ui);
            } else {
                STATE.with_borrow_mut(|s| s.key_kind = kind.to_string());
                fill(ui);
            }
        }
    }
}

fn save_key(ui: &Panel, kind: &str, value: &str) {
    STATE.with_borrow_mut(|s| s.key_kind.clear());
    if value.trim().is_empty() {
        fill(ui);
        return;
    }
    if let Err(error) = keys::put(kind, value) {
        notice(ui, &error, true);
        fill(ui);
        return;
    }
    notice(ui, "Key saved · checking it…", false);
    refresh(ui);
    let Some(runtime) = runtime() else { return };
    let (weak, home, kind) = (ui.as_weak(), crate::settings_ui::home(), kind.to_string());
    let _ = std::thread::Builder::new().name("check key".into()).spawn(move || {
        let count = providers::for_settings(&Settings::load(&home), runtime, Some(&kind), Some("")).models().len();
        let _ = weak.upgrade_in_event_loop(move |ui| {
            if count > 0 {
                notice(&ui, &format!("Key saved · {count} models available"), false);
            } else {
                notice(&ui, "Key saved, but no models came back — check the key", true);
            }
        });
    });
}

/// Opens a console running the CLI's own sign-in; the user finishes it there.
fn sign_in(kind: &str) -> Result<(), String> {
    let (exe, args): (Option<std::path::PathBuf>, &[&str]) =
        if kind == "claude_code" { (providers::find_claude(), &["auth", "login"]) } else { (providers::find_codex(), &["login"]) };
    let exe = exe.ok_or("Its command-line tool is not installed")?;
    let folder = crate::settings_ui::home().join("cli-runs");
    let _ = std::fs::create_dir_all(&folder);
    let mut command = std::process::Command::new("cmd");
    command.args(["/c", "start", "Sign in for Juno", "/wait", "cmd", "/k"]).arg(&exe).args(args).current_dir(&folder);
    if kind == "claude_code" {
        command.env_remove("ANTHROPIC_API_KEY").env_remove("ANTHROPIC_AUTH_TOKEN"); // the plan, not a key
    }
    command.spawn().map(|_| ()).map_err(|e| format!("Couldn’t open the sign-in window: {e}"))
}

/// Puts ``text`` on the clipboard.
fn copy_text(text: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::DataExchange::{CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData};
        use windows_sys::Win32::Foundation::GlobalFree;
        use windows_sys::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
        const CF_UNICODETEXT: u32 = 13;
        let wide: Vec<u16> = text.encode_utf16().chain(Some(0)).collect();
        // SAFETY: the memory is sized for the text; once SetClipboardData takes it, the clipboard owns it.
        unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return Err("the clipboard is busy".into());
            }
            EmptyClipboard();
            let memory = GlobalAlloc(GMEM_MOVEABLE, wide.len() * 2);
            if memory.is_null() {
                CloseClipboard();
                return Err("out of memory".into());
            }
            let target = GlobalLock(memory) as *mut u16;
            std::ptr::copy_nonoverlapping(wide.as_ptr(), target, wide.len());
            GlobalUnlock(memory);
            if SetClipboardData(CF_UNICODETEXT, memory as _).is_null() {
                GlobalFree(memory);
                CloseClipboard();
                return Err("the clipboard refused it".into());
            }
            CloseClipboard();
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = text;
        Err("no clipboard here".into())
    }
}
