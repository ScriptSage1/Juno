//! Adds Juno's MCP server to the AI tools on this PC (Settings → AI tools), as juno/connect.py does.
//!
//! Every tool runs the same server (``server_spec``: this program with --mcp). Claude Code and Codex are changed
//! through their own `mcp add` command, given as an argument list; editors and desktop apps keep their servers in a
//! JSON file, where Juno changes only its own `juno` entry, keeps the original once (`<file>.before-juno`) and
//! refuses a file it cannot parse (JSON with comments) rather than rewrite it. Any other tool gets the same entry to
//! paste (``other_tool_json``). After connecting, ``check_server`` starts the server exactly as the tool will and
//! runs the MCP handshake, so "Connected" means the tool can really start it.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::extract::python_json_pretty;
use crate::providers::{find_claude, find_codex};

pub const NAME: &str = "juno";
/// The entry's name before Juno was renamed (November 2026).
pub const OLD_NAME: &str = "alfred";
const CLI_TIMEOUT: Duration = Duration::from_secs(60);
const CHECK_TIMEOUT: Duration = Duration::from_secs(45);
/// The tools' server uses this Juno's data and models.
const PASSED_ENV: [&str; 3] = ["JUNO_HOME", "JUNO_MODELS_DIR", "JUNO_LLAMA_DIR"];

/// What every AI tool runs: {command, args, env}.
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

impl Spec {
    fn env_object(&self) -> Map<String, Value> {
        self.env.iter().map(|(k, v)| (k.clone(), json!(v))).collect()
    }

    fn to_json(&self) -> Map<String, Value> {
        let mut entry = Map::new();
        entry.insert("command".into(), json!(self.command));
        entry.insert("args".into(), json!(self.args));
        entry.insert("env".into(), Value::Object(self.env_object()));
        entry
    }
}

/// This program with --mcp, and the data and model folders it was started with.
pub fn server_spec() -> Spec {
    let command = std::env::current_exe().map(|p| dunce::simplified(&p).display().to_string()).unwrap_or_default();
    let env = PASSED_ENV.iter().filter_map(|name| std::env::var(name).ok().filter(|v| !v.is_empty()).map(|v| (name.to_string(), v))).collect();
    Spec { command, args: vec!["--mcp".into()], env }
}

/// The entry for any MCP client that takes the common {"mcpServers": {...}} format.
pub fn other_tool_json() -> String {
    let mut servers = Map::new();
    servers.insert(NAME.into(), Value::Object(server_spec().to_json()));
    let mut outer = Map::new();
    outer.insert("mcpServers".into(), Value::Object(servers));
    python_json_pretty(&Value::Object(outer))
}

/// The one-line form Settings shows: environment, program and arguments.
pub fn command_line() -> String {
    let spec = server_spec();
    let env: String = spec.env.iter().map(|(k, v)| format!("{k}={v}  ·  ")).collect();
    format!("{env}\"{}\" {}", spec.command, spec.args.join(" "))
}

fn same(entry: &Value, spec: &Spec) -> bool {
    let Some(entry) = entry.as_object() else { return false };
    let args: Vec<String> = entry.get("args").and_then(Value::as_array).map(|a| a.iter().map(text).collect()).unwrap_or_default();
    let mut env: Vec<(String, String)> =
        entry.get("env").and_then(Value::as_object).map(|m| m.iter().map(|(k, v)| (k.clone(), text(v))).collect()).unwrap_or_default();
    let mut wanted = spec.env.clone();
    env.sort();
    wanted.sort();
    entry.get("command").and_then(Value::as_str) == Some(spec.command.as_str()) && args == spec.args && env == wanted
}

fn text(value: &Value) -> String {
    value.as_str().map(String::from).unwrap_or_else(|| value.to_string())
}

#[cfg(windows)]
fn hide(command: &mut Command) {
    use std::os::windows::process::CommandExt;
    command.creation_flags(0x0800_0000);
}

#[cfg(not(windows))]
fn hide(_command: &mut Command) {}

/// Runs a tool's CLI (``cwd``: its folder, for per-folder entries). (exit code, what it said)
fn run(args: &[String], cwd: Option<&Path>) -> Result<(i32, String), String> {
    let name = Path::new(&args[0]).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    // a .cmd (npm's shims) runs through cmd
    let mut command = if args[0].to_lowercase().ends_with(".cmd") || args[0].to_lowercase().ends_with(".bat") {
        let mut c = Command::new("cmd");
        c.arg("/c").args(args);
        c
    } else {
        let mut c = Command::new(&args[0]);
        c.args(&args[1..]);
        c
    };
    if let Some(cwd) = cwd {
        command.current_dir(cwd);
    }
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    hide(&mut command);
    let mut child = command.spawn().map_err(|e| format!("{name} did not run: {e}"))?;
    let started = Instant::now();
    loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            let mut out = String::new();
            let mut err = String::new();
            if let Some(mut s) = child.stdout.take() {
                let _ = s.read_to_string(&mut out);
            }
            if let Some(mut s) = child.stderr.take() {
                let _ = s.read_to_string(&mut err);
            }
            let said = if err.trim().is_empty() { out } else { err };
            return Ok((status.code().unwrap_or(-1), said.trim().to_string()));
        }
        if started.elapsed() > CLI_TIMEOUT {
            let _ = child.kill();
            return Err(format!("{name} did not run: it took longer than {} s", CLI_TIMEOUT.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Starts the server as an AI tool would (``entry``: command, args, env), from an unrelated folder, and runs the MCP
/// handshake. Why not, when it does not answer as Juno.
pub fn check_server(entry: &Value, timeout: Duration) -> Result<(), String> {
    let command = entry.get("command").and_then(Value::as_str).unwrap_or("");
    if command.is_empty() || !Path::new(command).is_file() {
        return Err(format!("The program it runs is missing: {command}"));
    }
    let args: Vec<String> = entry.get("args").and_then(Value::as_array).map(|a| a.iter().map(text).collect()).unwrap_or_default();
    let folder = std::env::temp_dir().join(format!("juno-check-{}-{}", std::process::id(), Instant::now().elapsed().as_nanos()));
    let _ = std::fs::create_dir_all(&folder);
    let mut process = Command::new(command);
    process.args(&args).current_dir(&folder).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(env) = entry.get("env").and_then(Value::as_object) {
        for (k, v) in env {
            process.env(k, text(v));
        }
    }
    hide(&mut process);
    let mut child = process.spawn().map_err(|e| format!("The server did not start: {e}"))?;
    let hello = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "juno-setup-check", "version": "1"}}});
    let listing = json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"});
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(format!("{hello}\n{listing}\n").as_bytes());
    } // closed: the server ends after answering
    let (mut out, mut err) = (child.stdout.take(), child.stderr.take());
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(out) = out.as_mut() {
            let _ = out.read_to_string(&mut text);
        }
        text
    });
    let errors = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(err) = err.as_mut() {
            let _ = err.read_to_string(&mut text);
        }
        text
    });
    let started = Instant::now();
    let code = loop {
        if let Ok(Some(status)) = child.try_wait() {
            break status.code();
        }
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_dir_all(&folder);
            return Err(format!("The server did not answer within {} s", timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let _ = std::fs::remove_dir_all(&folder);
    let out = reader.join().unwrap_or_default();
    let err = errors.join().unwrap_or_default();
    let mut replies = Map::new();
    for line in out.lines() {
        if let Ok(message) = serde_json::from_str::<Value>(line) {
            if let Some(id) = message.get("id") {
                replies.insert(id.to_string(), message.clone());
            }
        }
    }
    let name = replies.get("1").and_then(|r| r.pointer("/result/serverInfo/name")).and_then(Value::as_str);
    let tools: Vec<&str> =
        replies.get("2").and_then(|r| r.pointer("/result/tools")).and_then(Value::as_array).map(|t| t.iter().filter_map(|t| t["name"].as_str()).collect()).unwrap_or_default();
    if name != Some(NAME) || !tools.contains(&"search_files") {
        let reason = err.lines().filter(|l| !l.trim().is_empty()).last().map(String::from).unwrap_or_else(|| format!("exit code {}", code.unwrap_or(-1)));
        return Err(format!("The server did not start: {reason}"));
    }
    Ok(())
}

/// A tool's connection: 'not_added', 'connected' or 'outdated', and the words for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Status {
    pub state: &'static str,
    pub detail: String,
}

fn status_of(entry: Option<Value>) -> Status {
    match entry {
        None => Status { state: "not_added", detail: "Not connected".into() },
        Some(entry) if same(&entry, &server_spec()) => Status { state: "connected", detail: "Connected".into() },
        Some(_) => Status { state: "outdated", detail: "Needs an update".into() },
    }
}

fn user_home() -> PathBuf {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_default()
}

fn appdata() -> PathBuf {
    std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(|| user_home().join("AppData").join("Roaming"))
}

fn localappdata() -> PathBuf {
    std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|| user_home().join("AppData").join("Local"))
}

/// The AI tools Juno knows, in the order Settings lists them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tool {
    ClaudeCode,
    Codex,
    ClaudeDesktop,
    Cursor,
    VSCode,
    VSCodeInsiders,
    Windsurf,
    Gemini,
}

pub const TOOLS: [Tool; 8] =
    [Tool::ClaudeCode, Tool::Codex, Tool::ClaudeDesktop, Tool::Cursor, Tool::VSCode, Tool::VSCodeInsiders, Tool::Windsurf, Tool::Gemini];

pub fn tool(id: &str) -> Option<Tool> {
    TOOLS.into_iter().find(|t| t.id() == id)
}

impl Tool {
    pub fn id(self) -> &'static str {
        match self {
            Tool::ClaudeCode => "claude_code",
            Tool::Codex => "codex",
            Tool::ClaudeDesktop => "claude_desktop",
            Tool::Cursor => "cursor",
            Tool::VSCode => "vscode",
            Tool::VSCodeInsiders => "vscode_insiders",
            Tool::Windsurf => "windsurf",
            Tool::Gemini => "gemini",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Tool::ClaudeCode => "Claude Code",
            Tool::Codex => "Codex",
            Tool::ClaudeDesktop => "Claude Desktop",
            Tool::Cursor => "Cursor",
            Tool::VSCode => "VS Code (Copilot)",
            Tool::VSCodeInsiders => "VS Code Insiders",
            Tool::Windsurf => "Windsurf",
            Tool::Gemini => "Gemini CLI",
        }
    }

    fn json_key(self) -> &'static str {
        if matches!(self, Tool::VSCode | Tool::VSCodeInsiders) { "servers" } else { "mcpServers" }
    }

    /// The JSON file a JSON tool keeps its servers in.
    pub fn path(self) -> Option<PathBuf> {
        Some(match self {
            Tool::ClaudeCode | Tool::Codex => return None,
            Tool::ClaudeDesktop => claude_desktop_path(),
            Tool::Cursor => user_home().join(".cursor").join("mcp.json"),
            Tool::VSCode => appdata().join("Code").join("User").join("mcp.json"),
            Tool::VSCodeInsiders => appdata().join("Code - Insiders").join("User").join("mcp.json"),
            Tool::Windsurf => user_home().join(".codeium").join("windsurf").join("mcp_config.json"),
            Tool::Gemini => user_home().join(".gemini").join("settings.json"),
        })
    }

    pub fn found(self) -> bool {
        match self {
            Tool::ClaudeCode => find_claude().is_some(),
            Tool::Codex => find_codex().is_some(),
            Tool::ClaudeDesktop => !claude_desktop_folders().is_empty(),
            Tool::Gemini => {
                self.path().is_some_and(|p| p.is_file())
                    || crate::providers::which("gemini").is_some()
                    || appdata().join("npm").join("gemini.cmd").is_file()
            }
            _ => self.path().and_then(|p| p.parent().map(Path::is_dir)).unwrap_or(false),
        }
    }

    /// Juno's entry in this tool ({command, args, env}), or None. ``name``: OLD_NAME for Alfred's.
    pub fn entry(self, name: &str) -> Option<Value> {
        match self {
            Tool::ClaudeCode => {
                let config = claude_config();
                if name == OLD_NAME && !claude_folder_entries(&config, name).is_empty() {
                    return Some(json!({})); // only per-folder entries left: still something to move over
                }
                config.get("mcpServers").and_then(|s| s.get(name)).cloned()
            }
            Tool::Codex => {
                let text = std::fs::read_to_string(codex_config()).ok()?;
                let table: toml::Table = text.parse().ok()?;
                let entry = table.get("mcp_servers")?.get(name)?;
                serde_json::to_value(entry).ok()
            }
            _ => match self.load() {
                Ok(data) => data.get(self.json_key()).and_then(|s| s.get(name)).cloned(),
                Err(_) => None,
            },
        }
    }

    pub fn status(self) -> Status {
        let status = status_of(self.entry(NAME));
        if self == Tool::ClaudeCode && status.state == "connected" {
            let stale = claude_folder_entries(&claude_config(), NAME).len();
            if stale > 0 {
                return Status {
                    state: "outdated",
                    detail: format!("Connected, but {stale} folder{} still use an older entry: update it", if stale > 1 { "s" } else { "" }),
                };
            }
        }
        status
    }

    fn load(self) -> Result<Map<String, Value>, String> {
        let path = self.path().ok_or("not a JSON tool")?;
        let file = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let text = if path.is_file() { std::fs::read_to_string(&path).map_err(|e| format!("Couldn’t read {file}: {e}"))? } else { String::new() };
        let text = text.trim_start_matches('\u{feff}');
        if text.trim().is_empty() {
            return Ok(Map::new());
        }
        match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(_) => Err(format!("{file} isn’t a JSON object; add the entry by hand")),
            Err(_) => Err(format!("{file} isn’t plain JSON (comments?), so Juno leaves it alone. Add the entry by hand: Copy, under Any other tool.")),
        }
    }

    fn save(self, data: &Map<String, Value>) -> Result<(), String> {
        let path = self.path().ok_or("not a JSON tool")?;
        let file = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let result = (|| -> std::io::Result<()> {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if path.is_file() {
                let backup = path.with_file_name(format!("{file}.before-juno"));
                if !backup.exists() {
                    std::fs::copy(&path, &backup)?;
                }
            }
            let temp = path.with_file_name(format!("{file}.juno-tmp"));
            let text = python_json_pretty(&Value::Object(data.clone())) + "\n";
            // Python writes text files with the platform's line endings
            let text = if cfg!(windows) { text.replace('\n', "\r\n") } else { text };
            std::fs::write(&temp, text)?;
            std::fs::rename(&temp, &path)
        })();
        result.map_err(|e| format!("Couldn’t write {file}: {e}"))
    }

    /// Adds (or replaces) Juno's entry.
    pub fn add(self) -> Result<(), String> {
        let spec = server_spec();
        match self {
            Tool::ClaudeCode => {
                let exe = find_claude().ok_or("Claude Code wasn’t found")?.display().to_string();
                claude_remove_everywhere(&exe, NAME);
                let mut args = vec![exe, "mcp".into(), "add".into(), NAME.into(), "-s".into(), "user".into()];
                for (k, v) in &spec.env {
                    args.extend(["-e".into(), format!("{k}={v}")]);
                }
                args.push("--".into());
                args.push(spec.command.clone());
                args.extend(spec.args.clone());
                let (code, said) = run(&args, None)?;
                if code != 0 {
                    return Err(if said.is_empty() { format!("claude mcp add failed ({code})") } else { said });
                }
                Ok(())
            }
            Tool::Codex => {
                let exe = find_codex().ok_or("Codex wasn’t found")?.display().to_string();
                if self.entry(NAME).is_some() {
                    run(&[exe.clone(), "mcp".into(), "remove".into(), NAME.into()], None)?;
                }
                let mut args = vec![exe, "mcp".into(), "add".into(), NAME.into()];
                for (k, v) in &spec.env {
                    args.extend(["--env".into(), format!("{k}={v}")]);
                }
                args.push("--".into());
                args.push(spec.command.clone());
                args.extend(spec.args.clone());
                let (code, said) = run(&args, None)?;
                if code != 0 {
                    return Err(if said.is_empty() { format!("codex mcp add failed ({code})") } else { said });
                }
                Ok(())
            }
            _ => {
                let mut data = self.load()?;
                let key = self.json_key();
                if !data.get(key).is_some_and(Value::is_object) {
                    data.insert(key.into(), json!({}));
                }
                let mut entry = Map::new();
                if matches!(self, Tool::VSCode | Tool::VSCodeInsiders) {
                    entry.insert("type".into(), json!("stdio"));
                }
                entry.extend(spec.to_json());
                data.get_mut(key).and_then(Value::as_object_mut).unwrap().insert(NAME.into(), Value::Object(entry));
                self.save(&data)
            }
        }
    }

    /// Adds Juno's entry, then checks that the tool can start the server as it is now configured.
    pub fn connect(self) -> Result<(), String> {
        self.add()?;
        let entry = self.entry(NAME).ok_or_else(|| format!("{} did not keep the entry", self.name()))?;
        check_server(&entry, CHECK_TIMEOUT)
    }

    pub fn disconnect(self, name: &str) -> Result<(), String> {
        match self {
            Tool::ClaudeCode => {
                if let Some(exe) = find_claude() {
                    claude_remove_everywhere(&exe.display().to_string(), name);
                }
                Ok(())
            }
            Tool::Codex => {
                if let Some(exe) = find_codex() {
                    if self.entry(name).is_some() {
                        run(&[exe.display().to_string(), "mcp".into(), "remove".into(), name.into()], None)?;
                    }
                }
                Ok(())
            }
            _ => {
                let mut data = self.load()?;
                let key = self.json_key();
                if data.get(key).and_then(|s| s.get(name)).is_some() {
                    data.get_mut(key).and_then(Value::as_object_mut).unwrap().remove(name);
                    self.save(&data)?;
                }
                Ok(())
            }
        }
    }

    /// True when the tool is open and could write back its own copy of its settings over Juno's change (Claude
    /// Desktop keeps them in memory and saves them back whole).
    pub fn running(self, programs: &[String]) -> bool {
        self == Tool::ClaudeDesktop
            && programs.iter().any(|p| p.ends_with("\\claude.exe") && (p.contains("\\windowsapps\\claude_") || p.contains("\\anthropicclaude\\")))
    }
}

fn claude_config_path() -> PathBuf {
    match std::env::var_os("CLAUDE_CONFIG_DIR").filter(|v| !v.is_empty()) {
        Some(folder) => PathBuf::from(folder).join(".claude.json"),
        None => user_home().join(".claude.json"),
    }
}

fn claude_config() -> Map<String, Value> {
    std::fs::read_to_string(claude_config_path()).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).and_then(|v| v.as_object().cloned()).unwrap_or_default()
}

/// Folders with their own (local scope) entry ``name``: there it shadows the one for every folder.
fn claude_folder_entries(config: &Map<String, Value>, name: &str) -> Vec<String> {
    config
        .get("projects")
        .and_then(Value::as_object)
        .map(|projects| projects.iter().filter(|(_, info)| info.get("mcpServers").and_then(|s| s.get(name)).is_some()).map(|(f, _)| f.clone()).collect())
        .unwrap_or_default()
}

fn claude_remove_everywhere(exe: &str, name: &str) {
    let _ = run(&[exe.into(), "mcp".into(), "remove".into(), name.into(), "-s".into(), "user".into()], None);
    for folder in claude_folder_entries(&claude_config(), name) {
        if Path::new(&folder).is_dir() {
            let _ = run(&[exe.into(), "mcp".into(), "remove".into(), name.into(), "-s".into(), "local".into()], Some(Path::new(&folder)));
        }
    }
}

fn codex_config() -> PathBuf {
    match std::env::var_os("CODEX_HOME").filter(|v| !v.is_empty()) {
        Some(folder) => PathBuf::from(folder).join("config.toml"),
        None => user_home().join(".codex").join("config.toml"),
    }
}

const CLAUDE_DESKTOP_FILE: &str = "claude_desktop_config.json";

/// Claude Desktop's candidate data folders, most likely first; folders the app has moved out of are left out.
fn claude_desktop_folders() -> Vec<PathBuf> {
    let modified = |p: &Path| std::fs::metadata(p.join(CLAUDE_DESKTOP_FILE)).and_then(|m| m.modified()).ok();
    let mut moved: Vec<PathBuf> = std::fs::read_dir(localappdata().join("Claude-Data"))
        .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default();
    moved.sort_by_key(|p| std::cmp::Reverse(modified(p)));
    let mut older: Vec<PathBuf> = std::fs::read_dir(localappdata().join("Packages"))
        .map(|d| {
            d.flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("Claude_"))
                .map(|e| e.path().join("LocalCache").join("Roaming").join("Claude"))
                .collect()
        })
        .unwrap_or_default();
    older.push(appdata().join("Claude"));
    let left = |folder: &Path| {
        std::fs::read_dir(folder).map(|d| d.flatten().any(|e| e.file_name().to_string_lossy().starts_with(".user-data-left"))).unwrap_or(false)
    };
    moved.extend(older.into_iter().filter(|f| f.is_dir() && !left(f)));
    moved
}

fn claude_desktop_path() -> PathBuf {
    let folders = claude_desktop_folders();
    if let Some(folder) = folders.iter().find(|f| f.join(CLAUDE_DESKTOP_FILE).is_file()) {
        return folder.join(CLAUDE_DESKTOP_FILE);
    }
    folders.first().cloned().unwrap_or_else(|| appdata().join("Claude")).join(CLAUDE_DESKTOP_FILE)
}

/// Full paths (lower case) of the programs running that this user can see; empty when they cannot be read.
pub fn running_programs() -> Vec<String> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::ProcessStatus::EnumProcesses;
        use windows_sys::Win32::System::Threading::{OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION};
        let mut ids = vec![0u32; 4096];
        let mut used = 0u32;
        // SAFETY: buffers sized as passed; handles closed after use.
        unsafe {
            if EnumProcesses(ids.as_mut_ptr(), (ids.len() * 4) as u32, &mut used) == 0 {
                return vec![];
            }
            let mut paths = Vec::new();
            for &pid in &ids[..used as usize / 4] {
                let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
                if handle.is_null() {
                    continue;
                }
                let mut buffer = [0u16; 1024];
                let mut size = buffer.len() as u32;
                if QueryFullProcessImageNameW(handle, 0, buffer.as_mut_ptr(), &mut size) != 0 {
                    paths.push(String::from_utf16_lossy(&buffer[..size as usize]).to_lowercase());
                }
                CloseHandle(handle);
            }
            paths
        }
    }
    #[cfg(not(windows))]
    {
        vec![]
    }
}

/// Of the tools named, those open right now that must be quit and reopened to keep Juno's change.
pub fn open_tools(tools: &[Tool]) -> Vec<&'static str> {
    let programs = running_programs();
    tools.iter().filter(|t| t.running(&programs)).map(|t| t.name()).collect()
}

/// Every AI tool that still has Alfred's entry gets Juno's in its place (move_from_alfred). The tools moved over.
pub fn move_from_alfred() -> Vec<&'static str> {
    let mut moved = Vec::new();
    for tool in TOOLS {
        if tool.entry(OLD_NAME).is_none() || !tool.found() {
            continue;
        }
        if tool.add().is_ok() && tool.disconnect(OLD_NAME).is_ok() {
            moved.push(tool.name());
        }
    }
    moved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_matches_the_spec_whatever_its_env_order() {
        let spec = Spec { command: "C:\\Juno\\juno.exe".into(), args: vec!["--mcp".into()], env: vec![("JUNO_HOME".into(), "D:\\j".into())] };
        assert!(same(&json!({"command": "C:\\Juno\\juno.exe", "args": ["--mcp"], "env": {"JUNO_HOME": "D:\\j"}}), &spec));
        assert!(!same(&json!({"command": "C:\\Juno\\juno.exe", "args": ["--mcp"]}), &spec));
        assert!(!same(&json!({"command": "python.exe", "args": ["-m", "juno", "--mcp"], "env": {"JUNO_HOME": "D:\\j"}}), &spec));
        assert!(!same(&json!("text"), &spec));
    }

    #[test]
    fn claude_desktop_is_told_apart_from_claude_code() {
        let desktop = "c:\\program files\\windowsapps\\claude_1.0_x64__abc\\app\\claude.exe".to_string();
        let code = "c:\\users\\me\\.local\\bin\\claude.exe".to_string();
        assert!(Tool::ClaudeDesktop.running(&[desktop]));
        assert!(!Tool::ClaudeDesktop.running(&[code.clone()]));
        assert!(!Tool::Cursor.running(&[code]));
    }
}
