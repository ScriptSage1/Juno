//! Chat providers: where Ask Juno's answers come from. A port of juno/providers.py:
//!
//! * local        gemma3:4b on this PC, on the answer server of juno-core::runtime (nothing leaves the PC)
//! * claude_code  Claude through the user's Claude plan, via the Claude Code CLI
//! * codex        ChatGPT models through the user's ChatGPT plan, via the Codex CLI
//! * anthropic    the Claude API with the user's API key
//! * openai       the OpenAI API with the user's API key
//! * compatible   any OpenAI-compatible server
//!
//! The two CLIs are coding agents, so Juno runs them locked down: print mode, every tool off, no MCP servers or
//! project settings, an empty working folder, and the question on stdin. Cloud providers only ever receive the
//! conversation and the passages retrieved for each question.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::keys;
use crate::runtime::{self, Runtime};
use crate::settings::Settings;

const CLI_TIMEOUT: Duration = Duration::from_secs(300);
pub const ORDER: [&str; 6] = ["local", "claude_code", "codex", "anthropic", "openai", "compatible"];
const ANTHROPIC_URL: &str = "https://api.anthropic.com";
const OPENAI_URL: &str = "https://api.openai.com/v1";
pub const CLAUDE_PLAN_MODELS: [(&str, &str); 3] = [("sonnet", "Claude Sonnet"), ("opus", "Claude Opus"), ("haiku", "Claude Haiku")];
const CLAUDE_EFFORTS: [&str; 3] = ["low", "medium", "high"];
const LOCAL_MODEL: &str = "gemma3:4b";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        Message { role: role.into(), content: content.into() }
    }
}

#[derive(Debug, Clone)]
pub enum AskError {
    /// Something to set up first (a model to choose, a key to add, a CLI to sign in to).
    NotConfigured(String),
    Provider(String),
}

impl std::fmt::Display for AskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AskError::NotConfigured(m) | AskError::Provider(m) => f.write_str(m),
        }
    }
}

fn group(kind: &str) -> &'static str {
    match kind {
        "local" => "On this PC",
        "claude_code" => "Claude · your plan",
        "codex" => "ChatGPT · your plan",
        "anthropic" => "Claude API",
        "openai" => "OpenAI API",
        _ => "Custom server",
    }
}

/// {'state': 'ready'|'signed_out'|'missing'|'no_key'|'unreachable', 'detail'}
#[derive(Debug, Clone, Serialize)]
pub struct Status {
    pub state: String,
    pub detail: String,
}

fn status(state: &str, detail: &str) -> Status {
    Status { state: state.into(), detail: detail.into() }
}

pub trait Provider: Send + Sync {
    fn kind(&self) -> &'static str;
    fn model(&self) -> String;
    fn cloud(&self) -> bool {
        true
    }
    fn configured(&self) -> bool {
        !self.model().is_empty()
    }
    fn describe(&self) -> Value {
        if !self.configured() {
            return json!({"configured": false, "provider": self.kind(), "model": "", "summary": "No chat model chosen"});
        }
        let model = self.model();
        let label = group(self.kind());
        let place = if self.cloud() { label } else { "on this PC" };
        json!({"configured": true, "provider": self.kind(), "model": model, "name": model, "cloud": self.cloud(),
               "location": if self.cloud() { "remote" } else { "local" }, "group": label, "summary": format!("{model} · {place}")})
    }
    fn require(&self) -> Result<(), AskError> {
        if self.configured() {
            Ok(())
        } else {
            Err(AskError::NotConfigured("Choose a chat model first (the model button at the top of Ask Juno).".into()))
        }
    }
    fn status(&self) -> Status {
        status("ready", "")
    }
    /// [(model id, label)] this provider offers.
    fn models(&self) -> Vec<(String, String)> {
        vec![]
    }
    /// Streams the reply to ``messages``; returns all of it.
    fn stream(
        &self,
        messages: &[Message],
        on_token: &mut dyn FnMut(&str),
        cancel: &dyn Fn() -> bool,
        on_status: &mut dyn FnMut(&str),
    ) -> Result<String, AskError>;
    /// One short answer without streaming (query rewrites): only the answer model on this PC offers it.
    fn complete(&self, _messages: &[Message], _max_tokens: u32, _temperature: f64) -> Option<Result<String, AskError>> {
        None
    }
}

// ------------------------------------------------------------------- HTTP

/// Windows' own TLS with the system's certificates: ureq is built without its default TLS, so every agent that may
/// reach an https address must say so, or the request fails.
pub(crate) fn tls() -> ureq::tls::TlsConfig {
    use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
    TlsConfig::builder().provider(TlsProvider::NativeTls).root_certs(RootCerts::PlatformVerifier).build()
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(300)))
        .tls_config(tls())
        .build()
        .into()
}

fn host_of(url: &str) -> String {
    url.split("//").nth(1).unwrap_or(url).split('/').next().unwrap_or("").to_string()
}

fn http_message(code: u16, body: &str) -> String {
    let detail = serde_json::from_str::<Value>(body)
        .ok()
        .map(|v| match &v["error"] {
            Value::Object(e) => e.get("message").and_then(Value::as_str).unwrap_or("").to_string(),
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        })
        .unwrap_or_else(|| body.chars().take(200).collect());
    match code {
        401 | 403 => format!("The key was rejected ({code}). Check it in Settings → Advanced → API keys."),
        429 => format!("Rate or usage limit reached — try again shortly. {detail}").trim().to_string(),
        _ => format!("HTTP {code}: {}", if detail.is_empty() { "request failed" } else { &detail }),
    }
}

/// POSTs ``payload`` and calls ``event`` with each server-sent event's JSON until [DONE], the end, or ``cancel``.
fn post_stream(
    url: &str,
    payload: &Value,
    headers: &[(String, String)],
    cancel: &dyn Fn() -> bool,
    event: &mut dyn FnMut(Value) -> Result<(), AskError>,
) -> Result<(), AskError> {
    let mut request = agent().post(url).header("Content-Type", "application/json");
    for (name, value) in headers {
        request = request.header(name, value);
    }
    let response = request
        .send_json(payload)
        .map_err(|e| AskError::Provider(format!("Cannot reach {}: {e}", host_of(url))))?;
    let code = response.status().as_u16();
    let mut body = response.into_body();
    if code >= 400 {
        let text = body.read_to_string().unwrap_or_default();
        return Err(AskError::Provider(http_message(code, &text)));
    }
    let reader = BufReader::new(body.into_reader());
    for line in reader.split(b'\n') {
        if cancel() {
            return Ok(());
        }
        let line = line.map_err(|e| AskError::Provider(format!("Cannot reach {}: {e}", host_of(url))))?;
        let line = String::from_utf8_lossy(&line);
        let line = line.trim();
        let Some(data) = line.strip_prefix("data:") else { continue };
        let data = data.trim();
        if data == "[DONE]" {
            return Ok(());
        }
        if let Ok(value) = serde_json::from_str::<Value>(data) {
            event(value)?;
        }
    }
    Ok(())
}

fn get_json(url: &str, headers: &[(String, String)]) -> Result<Value, AskError> {
    let mut request = agent().get(url);
    for (name, value) in headers {
        request = request.header(name, value);
    }
    let response = request.call().map_err(|e| AskError::Provider(format!("Cannot reach {}: {e}", host_of(url))))?;
    let code = response.status().as_u16();
    let text = response.into_body().read_to_string().unwrap_or_default();
    if code >= 400 {
        return Err(AskError::Provider(http_message(code, &text)));
    }
    serde_json::from_str(&text).map_err(|e| AskError::Provider(e.to_string()))
}

fn is_local_url(url: &str) -> bool {
    let host = host_of(if url.contains("//") { url } else { url }).to_lowercase();
    let host = host.rsplit_once('@').map(|x| x.1.to_string()).unwrap_or(host);
    let name = if host.starts_with('[') { host.split(']').next().unwrap_or("").trim_start_matches('[').to_string() } else { host.split(':').next().unwrap_or("").to_string() };
    ["127.0.0.1", "localhost", "::1"].contains(&name.as_str())
}

/// The OpenAI chat-completions stream, which most providers and local servers speak.
fn chat_stream(
    base: &str,
    model: &str,
    messages: &[Message],
    headers: &[(String, String)],
    options: &Map<String, Value>,
    on_token: &mut dyn FnMut(&str),
    cancel: &dyn Fn() -> bool,
) -> Result<String, AskError> {
    let mut payload = options.clone();
    payload.insert("model".into(), json!(model));
    payload.insert("messages".into(), json!(messages));
    payload.insert("stream".into(), json!(true));
    let mut parts = String::new();
    post_stream(&format!("{base}/chat/completions"), &Value::Object(payload), headers, cancel, &mut |event| {
        if let Some(error) = event.get("error").filter(|e| !e.is_null()) {
            let message = error.get("message").and_then(Value::as_str).map(String::from).unwrap_or_else(|| error.to_string());
            return Err(AskError::Provider(message));
        }
        for choice in event["choices"].as_array().into_iter().flatten() {
            if let Some(text) = choice["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
                parts.push_str(text);
                on_token(text);
            }
        }
        Ok(())
    })?;
    Ok(parts)
}

fn bearer(key: &str) -> Vec<(String, String)> {
    if key.is_empty() { vec![] } else { vec![("Authorization".into(), format!("Bearer {key}"))] }
}

// ------------------------------------------------------------ the providers

/// Any OpenAI-compatible server (settings' compatible_base_url), or the OpenAI API.
pub struct Compatible {
    kind: &'static str,
    base: String,
    model: String,
    key_name: &'static str,
}

impl Provider for Compatible {
    fn kind(&self) -> &'static str {
        self.kind
    }
    fn model(&self) -> String {
        self.model.clone()
    }
    fn cloud(&self) -> bool {
        self.kind == "openai" || !is_local_url(&self.base)
    }
    fn status(&self) -> Status {
        if self.kind == "openai" {
            return if keys::has("openai") { status("ready", "Key saved") } else { status("no_key", "Add an API key") };
        }
        if self.base.is_empty() { status("no_key", "Add the server address") } else { status("ready", &self.base) }
    }
    fn models(&self) -> Vec<(String, String)> {
        if self.status().state != "ready" {
            return vec![];
        }
        let Ok(data) = get_json(&format!("{}/models", self.base), &bearer(&keys::get(self.key_name))) else { return vec![] };
        let ids: Vec<String> = data["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(String::from)).collect();
        if self.kind == "openai" {
            let skip = ["audio", "realtime", "transcribe", "tts", "image", "embedding", "search", "moderation"];
            let mut chat: Vec<String> = ids.into_iter().filter(|m| (m.starts_with("gpt-") || m.starts_with('o')) && !skip.iter().any(|w| m.contains(w))).collect();
            chat.sort_by(|a, b| b.cmp(a));
            return chat.into_iter().map(|m| (m.clone(), m)).collect();
        }
        let mut ids: Vec<(String, String)> = ids.into_iter().map(|m| (m.clone(), m)).collect();
        ids.sort();
        ids
    }
    fn stream(&self, messages: &[Message], on_token: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool, _: &mut dyn FnMut(&str)) -> Result<String, AskError> {
        self.require()?;
        if self.status().state != "ready" {
            return Err(AskError::NotConfigured(format!("{} isn’t set up — add it in Settings → Advanced → API keys.", group(self.kind))));
        }
        chat_stream(&self.base, &self.model, messages, &bearer(&keys::get(self.key_name)), &Map::new(), on_token, cancel)
    }
}

/// gemma3:4b on this PC: the answer server of the runtime, started on the first question and stopped
/// keep_alive_minutes after the last answer.
pub struct Local {
    runtime: Arc<Runtime>,
    model: String,
    temperature: f64,
}

impl Local {
    fn done(&self) {
        let after = self.runtime.keep_alive();
        self.runtime.release("answer", after);
    }
}

impl Provider for Local {
    fn kind(&self) -> &'static str {
        "local"
    }
    fn model(&self) -> String {
        self.model.clone()
    }
    fn cloud(&self) -> bool {
        false
    }
    fn status(&self) -> Status {
        match runtime::missing_answer(self.runtime.home()) {
            Some(reason) => status("missing", &reason),
            None => status("ready", "Starts when needed"),
        }
    }
    fn models(&self) -> Vec<(String, String)> {
        if self.status().state == "ready" { vec![(LOCAL_MODEL.into(), "Gemma 3 4B".into())] } else { vec![] }
    }
    fn stream(&self, messages: &[Message], on_token: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool, _: &mut dyn FnMut(&str)) -> Result<String, AskError> {
        self.require()?;
        let state = self.status();
        if state.state != "ready" {
            return Err(AskError::NotConfigured(state.detail));
        }
        let options: Map<String, Value> = [("temperature".to_string(), json!(self.temperature))].into_iter().collect();
        let attempt = |fresh: bool, on_token: &mut dyn FnMut(&str)| -> Result<String, AskError> {
            let client = self.runtime.client("answer", fresh).map_err(|e| AskError::Provider(e.to_string()))?;
            chat_stream(&format!("{}/v1", client.base()), &self.model, messages, &bearer(client.key()), &options, on_token, cancel)
        };
        let result = match attempt(false, on_token) {
            Err(AskError::Provider(m)) if m.starts_with("Cannot reach") => attempt(true, on_token), // the server went away: once more
            other => other,
        };
        self.done();
        result
    }
    fn complete(&self, messages: &[Message], max_tokens: u32, temperature: f64) -> Option<Result<String, AskError>> {
        let model = if self.model.is_empty() { LOCAL_MODEL } else { &self.model };
        let payload = json!({"temperature": temperature, "model": model, "messages": messages, "stream": false, "max_tokens": max_tokens});
        let result = self
            .runtime
            .call("answer", "/v1/chat/completions", &payload, runtime::BATCH_TIMEOUT)
            .map(|r| r["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string())
            .map_err(|e| AskError::Provider(e.to_string()));
        self.done();
        Some(result)
    }
}

/// The Claude API with the user's key.
pub struct Anthropic {
    model: String,
}

impl Anthropic {
    fn headers() -> Vec<(String, String)> {
        vec![("x-api-key".into(), keys::get("anthropic")), ("anthropic-version".into(), "2023-06-01".into())]
    }
}

impl Provider for Anthropic {
    fn kind(&self) -> &'static str {
        "anthropic"
    }
    fn model(&self) -> String {
        self.model.clone()
    }
    fn status(&self) -> Status {
        if keys::has("anthropic") { status("ready", "Key saved") } else { status("no_key", "Add an API key") }
    }
    fn models(&self) -> Vec<(String, String)> {
        if !keys::has("anthropic") {
            return vec![];
        }
        get_json(&format!("{ANTHROPIC_URL}/v1/models?limit=50"), &Self::headers())
            .map(|d| {
                d["data"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|m| {
                        let id = m["id"].as_str()?;
                        Some((id.to_string(), m["display_name"].as_str().unwrap_or(id).to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
    fn stream(&self, messages: &[Message], on_token: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool, _: &mut dyn FnMut(&str)) -> Result<String, AskError> {
        self.require()?;
        if !keys::has("anthropic") {
            return Err(AskError::NotConfigured("Add your Anthropic API key in Settings → Advanced → API keys.".into()));
        }
        let system: Vec<&str> = messages.iter().filter(|m| m.role == "system").map(|m| m.content.as_str()).collect();
        let turns: Vec<&Message> = messages.iter().filter(|m| m.role == "user" || m.role == "assistant").collect();
        let mut payload = json!({"model": self.model, "max_tokens": 4096, "stream": true, "messages": turns});
        if !system.is_empty() {
            payload["system"] = json!(system.join("\n\n"));
        }
        let mut parts = String::new();
        post_stream(&format!("{ANTHROPIC_URL}/v1/messages"), &payload, &Self::headers(), cancel, &mut |event| {
            if event["type"] == "error" {
                return Err(AskError::Provider(event["error"]["message"].as_str().unwrap_or("The Claude API returned an error").into()));
            }
            if event["type"] == "content_block_delta" && event["delta"]["type"] == "text_delta" {
                let text = event["delta"]["text"].as_str().unwrap_or("");
                parts.push_str(text);
                on_token(text);
            }
            Ok(())
        })?;
        Ok(parts)
    }
}

// ---------------------------------------------------------------- the CLIs

/// (system prompt, one prompt string) for CLIs that take a single prompt.
pub fn transcript(messages: &[Message]) -> (String, String) {
    let system = messages.iter().filter(|m| m.role == "system").map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n\n");
    let turns: Vec<&Message> = messages.iter().filter(|m| m.role != "system").collect();
    let last = turns.last().map(|m| m.content.clone()).unwrap_or_default();
    if turns.len() <= 1 {
        return (system, last);
    }
    let history = turns[..turns.len() - 1]
        .iter()
        .map(|m| format!("{}: {}", if m.role == "user" { "User" } else { "Assistant" }, m.content))
        .collect::<Vec<_>>()
        .join("\n\n");
    (system, format!("Conversation so far:\n\n{history}\n\nUser: {last}"))
}

/// The first program named ``name`` on PATH (with PATHEXT's extensions on Windows), as shutil.which finds it.
pub(crate) fn which(name: &str) -> Option<PathBuf> {
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT").unwrap_or(".COM;.EXE;.BAT;.CMD".into()).split(';').filter(|e| !e.is_empty()).map(str::to_lowercase).collect()
    } else {
        vec![String::new()]
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH")?) {
        for ext in &exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn newest(paths: impl IntoIterator<Item = Option<PathBuf>>) -> Option<PathBuf> {
    paths
        .into_iter()
        .flatten()
        .filter(|p| p.is_file())
        .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH))
}

/// Files matching base/<a>/<b>/.../<file> where '*' parts are any folder.
fn glob(base: &Path, pattern: &[&str]) -> Vec<PathBuf> {
    let Some((first, rest)) = pattern.split_first() else { return vec![base.to_path_buf()] };
    if *first != "*" {
        return glob(&base.join(first), rest);
    }
    let Ok(entries) = std::fs::read_dir(base) else { return vec![] };
    entries.flatten().filter(|e| e.path().is_dir()).flat_map(|e| glob(&e.path(), rest)).collect()
}

fn env_path(name: &str) -> PathBuf {
    std::env::var_os(name).map(PathBuf::from).unwrap_or_default()
}

fn user_home() -> PathBuf {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from).unwrap_or_default()
}

/// Claude Code: on PATH, installed natively or by npm, or bundled with the Claude desktop app.
pub fn find_claude() -> Option<PathBuf> {
    let bundled = glob(&env_path("LOCALAPPDATA").join("Claude-Data"), &["*", "claude-code", "*", "*", "claude.exe"]);
    newest(
        [which("claude"), Some(user_home().join(".local").join("bin").join("claude.exe")), Some(env_path("APPDATA").join("npm").join("claude.cmd"))]
            .into_iter()
            .chain(bundled.into_iter().map(Some)),
    )
}

/// Codex: on PATH, installed by npm, or bundled with the Codex desktop app.
pub fn find_codex() -> Option<PathBuf> {
    let bundled = glob(&env_path("LOCALAPPDATA").join("OpenAI").join("Codex").join("bin"), &["*", "codex.exe"]);
    newest([which("codex"), Some(env_path("APPDATA").join("npm").join("codex.cmd"))].into_iter().chain(bundled.into_iter().map(Some)))
}

/// Runs a CLI hidden in an empty folder with ``prompt`` on stdin; ``handle`` gets each JSON line. (exit code, stderr)
fn run_cli(
    exe: &Path,
    args: &[String],
    prompt: &str,
    home: &Path,
    env_remove: &[&str],
    cancel: &dyn Fn() -> bool,
    handle: &mut dyn FnMut(Value),
) -> Result<(Option<i32>, String), AskError> {
    let runs = home.join("cli-runs");
    let folder = runs.join(format!("run-{}-{}", std::process::id(), Instant::now().elapsed().as_nanos() ^ rand_suffix()));
    std::fs::create_dir_all(&folder).map_err(|e| AskError::Provider(e.to_string()))?;
    let mut command = Command::new(exe);
    command.args(args).current_dir(&folder).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    for name in env_remove {
        command.env_remove(name);
    }
    let result = (|| {
        let mut child = runtime::hidden(&mut command).spawn().map_err(|e| AskError::Provider(format!("Could not start {}: {e}", exe.display())))?;
        let mut stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let errors = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        let prompt = prompt.to_string();
        let writer = std::thread::spawn(move || {
            let _ = stdin.write_all(prompt.as_bytes());
        });
        let child = Arc::new(Mutex::new(child));
        let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watchdog = {
            let (child, finished) = (child.clone(), finished.clone());
            std::thread::spawn(move || {
                let started = Instant::now();
                while !finished.load(std::sync::atomic::Ordering::Relaxed) {
                    if started.elapsed() > CLI_TIMEOUT {
                        let _ = child.lock().unwrap().kill();
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
            })
        };
        for line in BufReader::new(stdout).split(b'\n') {
            if cancel() {
                let _ = child.lock().unwrap().kill();
                break;
            }
            let Ok(line) = line else { break };
            let line = String::from_utf8_lossy(&line);
            let line = line.trim();
            if line.starts_with('{') {
                if let Ok(value) = serde_json::from_str::<Value>(line) {
                    handle(value);
                }
            }
        }
        let code = child.lock().unwrap().wait().ok().and_then(|s| s.code());
        finished.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = watchdog.join();
        let _ = writer.join();
        Ok((code, errors.join().unwrap_or_default().trim().to_string()))
    })();
    let _ = std::fs::remove_dir_all(&folder);
    result
}

fn rand_suffix() -> u128 {
    let mut bytes = [0u8; 8];
    let _ = getrandom::fill(&mut bytes);
    u64::from_le_bytes(bytes) as u128
}

/// Claude through the user's Claude plan (Claude Code CLI).
pub struct ClaudeCode {
    model: String,
    effort: String,
    home: PathBuf,
}

impl ClaudeCode {
    /// (installed, logged in, plan, e-mail) from `claude auth status`.
    pub fn account(&self) -> Option<(bool, Option<String>, Option<String>)> {
        let exe = find_claude()?;
        let mut command = Command::new(&exe);
        command.args(["auth", "status"]).env_remove("ANTHROPIC_API_KEY").env_remove("ANTHROPIC_AUTH_TOKEN").stdin(Stdio::null());
        let out = runtime::hidden(&mut command).output().ok();
        let text = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        let info: Value = text.find('{').and_then(|i| serde_json::from_str(&text[i..]).ok()).unwrap_or(Value::Null);
        Some((
            info["loggedIn"].as_bool().unwrap_or(false),
            info["subscriptionType"].as_str().map(String::from),
            info["email"].as_str().map(String::from),
        ))
    }
}

impl Provider for ClaudeCode {
    fn kind(&self) -> &'static str {
        "claude_code"
    }
    fn model(&self) -> String {
        self.model.clone()
    }
    fn status(&self) -> Status {
        match self.account() {
            None => status("missing", "Claude Code not found"),
            Some((false, _, _)) => status("signed_out", "Not signed in"),
            Some((true, plan, email)) => {
                let plan = plan.map(|p| format!(" · {}{}", p[..1].to_uppercase(), &p[1..])).unwrap_or_default();
                status("ready", &format!("Signed in{plan}{}", email.map(|e| format!(" · {e}")).unwrap_or_default()))
            }
        }
    }
    fn models(&self) -> Vec<(String, String)> {
        if self.status().state == "ready" { CLAUDE_PLAN_MODELS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect() } else { vec![] }
    }
    fn stream(&self, messages: &[Message], on_token: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool, on_status: &mut dyn FnMut(&str)) -> Result<String, AskError> {
        self.require()?;
        let exe = find_claude().ok_or_else(|| {
            AskError::NotConfigured("Claude Code wasn’t found. Install the Claude desktop app, or run: npm i -g @anthropic-ai/claude-code".into())
        })?;
        let (system, prompt) = transcript(messages);
        let mut args: Vec<String> = [
            "-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages", "--model", &self.model, "--tools", "",
            "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
        ]
        .map(String::from)
        .to_vec();
        if CLAUDE_EFFORTS.contains(&self.effort.as_str()) {
            args.extend(["--effort".into(), self.effort.clone()]);
        }
        if !system.is_empty() {
            args.extend(["--system-prompt".into(), system]);
        }
        let (mut parts, mut result) = (String::new(), Value::Null);
        let (code, stderr) = run_cli(&exe, &args, &prompt, &self.home, &["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"], cancel, &mut |event| {
            if event["type"] == "stream_event" {
                let inner = &event["event"];
                if inner["type"] == "content_block_delta" && inner["delta"]["type"] == "text_delta" {
                    let text = inner["delta"]["text"].as_str().unwrap_or("");
                    parts.push_str(text);
                    on_token(text);
                } else if inner["type"] == "content_block_start" && inner["content_block"]["type"] == "thinking" {
                    on_status("Thinking…");
                }
            } else if event["type"] == "result" {
                result = event;
            }
        })?;
        if cancel() {
            return Ok(parts);
        }
        let failed = code.is_some_and(|c| c != 0) || code.is_none();
        if result["is_error"].as_bool() == Some(true) || (failed && parts.is_empty()) {
            let message = result["result"]
                .as_str()
                .map(String::from)
                .filter(|m| !m.is_empty())
                .or_else(|| (!stderr.is_empty()).then(|| stderr.clone()))
                .unwrap_or_else(|| format!("Claude Code exited with code {}", code.unwrap_or(-1)));
            let lowered = message.to_lowercase();
            if lowered.contains("login") || lowered.contains("logged in") || lowered.contains("authenticate") {
                return Err(AskError::NotConfigured("Claude Code isn’t signed in. Settings → Ask Juno → Claude → Sign in.".into()));
            }
            if lowered.contains("limit") {
                return Err(AskError::Provider(format!("Your Claude plan’s usage limit was reached. {message}")));
            }
            return Err(AskError::Provider(message.chars().take(400).collect()));
        }
        if parts.is_empty() {
            let text = result["result"].as_str().unwrap_or("").to_string();
            if !text.is_empty() {
                on_token(&text);
            }
            return Ok(text);
        }
        Ok(parts)
    }
}

/// ChatGPT models through the user's ChatGPT plan (Codex CLI).
pub struct Codex {
    model: String,
    home: PathBuf,
}

impl Provider for Codex {
    fn kind(&self) -> &'static str {
        "codex"
    }
    fn model(&self) -> String {
        self.model.clone()
    }
    fn configured(&self) -> bool {
        true // an empty model means "Codex's default model"
    }
    fn describe(&self) -> Value {
        if self.model.is_empty() {
            return json!({"configured": true, "provider": "codex", "model": "Codex default", "name": "Codex default", "cloud": true,
                          "location": "remote", "group": group("codex"), "summary": format!("Codex default model · {}", group("codex"))});
        }
        json!({"configured": true, "provider": "codex", "model": self.model, "name": self.model, "cloud": true, "location": "remote",
               "group": group("codex"), "summary": format!("{} · {}", self.model, group("codex"))})
    }
    fn status(&self) -> Status {
        let Some(exe) = find_codex() else { return status("missing", "Codex not found") };
        let mut command = Command::new(exe);
        command.args(["login", "status"]).stdin(Stdio::null());
        let text = runtime::hidden(&mut command)
            .output()
            .map(|o| format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
            .unwrap_or_default();
        let lowered = text.to_lowercase();
        if lowered.contains("logged in") && !lowered.contains("not logged in") {
            status("ready", text.lines().next().unwrap_or("Signed in"))
        } else {
            status("signed_out", "Not signed in")
        }
    }
    fn stream(&self, messages: &[Message], on_token: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool, on_status: &mut dyn FnMut(&str)) -> Result<String, AskError> {
        let exe = find_codex()
            .ok_or_else(|| AskError::NotConfigured("Codex wasn’t found. Install the Codex app, or run: npm i -g @openai/codex".into()))?;
        let (system, mut prompt) = transcript(messages);
        if !system.is_empty() {
            prompt = format!("{system}\n\n{prompt}");
        }
        let mut args: Vec<String> =
            ["exec", "--json", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral", "--color", "never"].map(String::from).to_vec();
        if !self.model.is_empty() {
            args.extend(["-m".into(), self.model.clone()]);
        }
        args.push("-".into()); // the prompt comes from stdin
        let (mut parts, mut failure) = (String::new(), None::<String>);
        let (code, stderr) = run_cli(&exe, &args, &prompt, &self.home, &[], cancel, &mut |event| {
            let kind = event["type"].as_str().unwrap_or("");
            let item = &event["item"];
            if (kind == "item.completed" || kind == "item.updated") && item["type"] == "agent_message" {
                let text = item["text"].as_str().unwrap_or("");
                if text.starts_with(parts.as_str()) && text.len() > parts.len() {
                    let new = text[parts.len()..].to_string();
                    parts.push_str(&new);
                    on_token(&new);
                }
            } else if kind == "item.started" && item["type"] == "reasoning" {
                on_status("Thinking…");
            } else if kind == "turn.failed" || kind == "error" {
                let message = event["error"]["message"].as_str().or(event["message"].as_str()).map(String::from)
                    .unwrap_or_else(|| "Codex failed".into());
                failure.get_or_insert(message);
            }
        })?;
        if cancel() {
            return Ok(parts);
        }
        if failure.is_some() || (code != Some(0) && parts.is_empty()) {
            let message = failure.unwrap_or_else(|| if stderr.is_empty() { format!("Codex exited with code {}", code.unwrap_or(-1)) } else { stderr });
            let lowered = message.to_lowercase();
            if lowered.contains("login") || lowered.contains("not logged in") || message.contains("401") {
                return Err(AskError::NotConfigured("Codex isn’t signed in. Settings → Ask Juno → ChatGPT → Sign in.".into()));
            }
            if lowered.contains("limit") {
                return Err(AskError::Provider(format!("Your ChatGPT plan’s usage limit was reached. {message}")));
            }
            return Err(AskError::Provider(message.chars().take(400).collect()));
        }
        Ok(parts)
    }
}

/// The provider (and model) Ask Juno should use: ``kind`` and ``model`` override settings'.
pub fn for_settings(settings: &Settings, runtime: Arc<Runtime>, kind: Option<&str>, model: Option<&str>) -> Box<dyn Provider> {
    let kind = kind.unwrap_or(&settings.provider);
    let model = model.unwrap_or(&settings.model).trim().to_string();
    match kind {
        "claude_code" => Box::new(ClaudeCode {
            model: if model.is_empty() { "sonnet".into() } else { model },
            effort: settings.effort.clone(),
            home: settings.home.clone(),
        }),
        "codex" => Box::new(Codex { model, home: settings.home.clone() }),
        "anthropic" => Box::new(Anthropic { model }),
        "openai" => Box::new(Compatible { kind: "openai", base: OPENAI_URL.into(), model, key_name: "openai" }),
        "compatible" => Box::new(Compatible {
            kind: "compatible",
            base: settings.compatible_base_url.trim().trim_end_matches('/').to_string(),
            model,
            key_name: "compatible",
        }),
        _ => Box::new(Local { runtime, model, temperature: settings.temperature }),
    }
}
