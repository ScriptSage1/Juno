//! Ask Juno in the panel (milestone 5): questions answered from the user's files with juno-core::ask, the answer
//! streamed into the chat as it is written, the files it cites listed under it, and chats kept in the same JSON files
//! as the Python app (juno/ui.py AskView and Turn).
//!
//! Answers are written on a thread of their own. Each change to the newest turn comes back to the UI thread tagged
//! with the chat's generation, so a new chat (or a loaded one) drops whatever an older answer still sends.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

use juno_core::ask::{self, Answer, Citation, Event, Question};
use juno_core::chats::{self, Chat, ChatStore};
use juno_core::embed::{Embedder, QueryVectors};
use juno_core::providers::{self, AskError, Message};
use juno_core::runtime::Runtime;
use juno_core::{Index, Settings};
use serde_json::{json, Value};
use slint::{ComponentHandle, Model, ModelRc, SharedString, VecModel};

use crate::{badge, ChatRow, Panel, SourceChip, TurnData};

pub struct Job {
    generation: u64,
    turn: usize,
    question: String,
    history: Vec<Message>,
    scope: Option<String>,
    cancel: Arc<AtomicBool>,
}

enum Change {
    Status(String),
    Token(String),
    Cite(Citation),
    Done(Result<Answer, (String, bool)>),
}

pub struct AskState {
    generation: u64,
    turns: Rc<VecModel<TurnData>>,
    /// Each turn's cited files, in the order its source rows show them.
    cited: Vec<Vec<String>>,
    /// The streamed text of the newest answer, before display clean-up.
    streamed: String,
    history: Vec<Message>,
    chat: Option<Chat>,
    cancel: Option<Arc<AtomicBool>>,
    scope: Option<String>,
    store: ChatStore,
    saving: bool,
    model_name: String,
    provider_kind: String,
    jobs: Option<mpsc::Sender<Job>>,
    /// What the bar held in each mode: Tab brings it back.
    pub other_text: String,
}

thread_local! {
    pub static ASK: RefCell<Option<AskState>> = const { RefCell::new(None) };
}

fn with<T>(f: impl FnOnce(&mut AskState) -> T) -> Option<T> {
    ASK.with_borrow_mut(|a| a.as_mut().map(f))
}

/// Starts the answer thread and puts the empty chat in the panel.
pub fn setup(ui: &Panel, settings: &Settings, runtime: Arc<Runtime>) {
    let (jobs, inbox) = mpsc::channel();
    let provider = providers::for_settings(settings, runtime.clone(), None, None);
    let info = provider.describe();
    ui.set_ask_status(info["summary"].as_str().unwrap_or("").into());
    ui.set_ask_ready(info["configured"].as_bool().unwrap_or(false));
    let turns = Rc::new(VecModel::<TurnData>::default());
    ui.set_turns(ModelRc::from(turns.clone()));
    ASK.with_borrow_mut(|a| {
        *a = Some(AskState {
            generation: 0,
            turns,
            cited: vec![],
            streamed: String::new(),
            history: vec![],
            chat: None,
            cancel: None,
            scope: None,
            store: ChatStore::new(settings.chats_dir()),
            saving: settings.save_chat_history,
            model_name: info["name"].as_str().or(info["model"].as_str()).unwrap_or("").to_string(),
            provider_kind: provider.kind().to_string(),
            jobs: Some(jobs),
            other_text: String::new(),
        })
    });
    let settings = settings.clone();
    let weak = ui.as_weak();
    std::thread::Builder::new().name("ask".into()).spawn(move || worker(settings, runtime, inbox, weak)).expect("ask thread");
}

fn worker(settings: Settings, runtime: Arc<Runtime>, jobs: mpsc::Receiver<Job>, ui: slint::Weak<Panel>) {
    let embedder = Embedder::from_settings(&settings, runtime.clone()).filter(|e| e.available().is_none());
    let mut index: Option<Index> = None;
    while let Ok(job) = jobs.recv() {
        let (generation, turn) = (job.generation, job.turn);
        let post = |change: Change| {
            let _ = ui.upgrade_in_event_loop(move |ui| apply(&ui, generation, turn, change));
        };
        if index.is_none() {
            match Index::open(&settings) {
                Ok(opened) => index = Some(opened),
                Err(error) => {
                    post(Change::Done(Err((error.to_string(), false))));
                    continue;
                }
            }
        }
        let provider = providers::for_settings(&settings, runtime.clone(), None, None);
        let question = Question { question: &job.question, history: &job.history, only_path: job.scope.as_deref(), beyond: settings.answer_beyond_files };
        let mut on_event = |event: Event| match event {
            Event::Status(text) => post(Change::Status(text)),
            Event::Token(text) => post(Change::Token(text)),
            Event::Cite(citation) => post(Change::Cite(citation)),
            Event::Sources(_) => {}
        };
        let cancel = job.cancel.clone();
        let meaning = embedder.as_ref().map(|e| e as &dyn QueryVectors);
        let result = ask::ask(index.as_ref().unwrap(), provider.as_ref(), meaning, &question, &mut on_event, &|| cancel.load(Ordering::Relaxed));
        post(Change::Done(result.map_err(|e| (e.to_string(), matches!(e, AskError::NotConfigured(_))))));
    }
}

/// The answer as shown: Markdown's bold and heading marks dropped (the Text element draws plain text).
fn display(text: &str) -> String {
    text.lines()
        .map(|line| {
            let trimmed = line.trim_start();
            let line = if trimmed.starts_with('#') { trimmed.trim_start_matches('#').trim_start() } else { line };
            let line = line.replace("**", "").replace("__", "");
            match line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
                Some(rest) => format!("•  {rest}"),
                None => line,
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

fn chip(number: usize, filename: &str, place: &str) -> SourceChip {
    let kind = filename.rsplit_once('.').map(|x| x.1.to_lowercase()).unwrap_or_default();
    let (label, tint) = badge(&kind);
    SourceChip { number: number as i32, title: filename.into(), place: place.into(), badge: label, badge_color: tint }
}

fn place(citation: &Citation) -> &str {
    if citation.location.is_empty() { &citation.label } else { &citation.location }
}

fn apply(ui: &Panel, generation: u64, turn: usize, change: Change) {
    let Some(Some(model)) = with(|a| (a.generation == generation).then(|| a.turns.clone())) else { return };
    let Some(mut row) = model.row_data(turn) else { return };
    let mut finished = None;
    match change {
        Change::Status(text) => row.status = text.into(),
        Change::Token(text) => {
            let shown = with(|a| {
                a.streamed.push_str(&text);
                display(&a.streamed)
            })
            .unwrap_or_default();
            row.answer = shown.into();
            row.status = SharedString::default();
        }
        Change::Cite(citation) => {
            let number = citation.number.or(citation.marker).unwrap_or(citation.n);
            let sources = row.sources.clone();
            let known = with(|a| {
                let cited = &mut a.cited[turn];
                let known = cited.contains(&citation.path);
                if !known {
                    cited.push(citation.path.clone());
                }
                known
            })
            .unwrap_or(true);
            if !known {
                let mut list: Vec<SourceChip> = sources.iter().collect();
                list.push(chip(number, &citation.filename, place(&citation)));
                row.sources = ModelRc::new(VecModel::from(list));
            }
        }
        Change::Done(result) => {
            row.status = SharedString::default();
            match &result {
                Ok(answer) => {
                    row.answer = display(&answer.answer).into();
                    let list: Vec<SourceChip> = answer
                        .citations
                        .iter()
                        .map(|c| chip(c.number.or(c.marker).unwrap_or(c.n), &c.filename, place(c)))
                        .collect();
                    with(|a| a.cited[turn] = answer.citations.iter().map(|c| c.path.clone()).collect());
                    row.sources = ModelRc::new(VecModel::from(list));
                    let flagged = answer.flags.len();
                    row.note = if answer.cancelled {
                        "Stopped".into()
                    } else if flagged > 0 {
                        format!("{flagged} sentence{} could not be matched to the sources", if flagged == 1 { "" } else { "s" }).into()
                    } else {
                        SharedString::default()
                    };
                }
                Err((message, _)) => row.error = message.as_str().into(),
            }
            finished = Some(result);
        }
    }
    model.set_row_data(turn, row);
    ui.invoke_scroll_thread_bottom();
    if let Some(result) = finished {
        ui.set_busy(false);
        record(ui, turn, result);
    }
}

/// Keeps the exchange in the conversation and in the chat's file (when chat history is on).
fn record(ui: &Panel, turn: usize, result: Result<Answer, (String, bool)>) {
    let title = with(|a| {
        a.cancel = None;
        let question = a.turns.row_data(turn).map(|t| t.question.to_string()).unwrap_or_default();
        let scope = a.scope.clone();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let reply = match &result {
            Ok(answer) => {
                a.history.push(Message::new("user", &question));
                a.history.push(Message::new("assistant", &answer.answer));
                let sources: Vec<Value> = answer
                    .citations
                    .iter()
                    .map(|c| {
                        let all = serde_json::to_value(c).unwrap_or(Value::Null);
                        let keys = ["marker", "path", "filename", "folder", "kind", "location", "label", "segment_id", "text", "highlight"];
                        Value::Object(keys.iter().map(|k| (k.to_string(), all.get(*k).cloned().unwrap_or(Value::Null))).collect())
                    })
                    .collect();
                json!({"content": answer.answer, "sources": sources, "error": null, "beyond": answer.beyond,
                       "small_talk": answer.small_talk, "query": answer.query})
            }
            Err((message, setup)) => json!({"content": "", "sources": [], "error": message, "setup": setup}),
        };
        let chat = a.chat.get_or_insert_with(|| Chat::new(&question, &a.model_name));
        chat.data.insert("model".into(), json!(a.model_name));
        chat.data.insert("provider".into(), json!(a.provider_kind));
        chat.push(json!({"role": "user", "content": question, "time": now, "scope": scope}));
        let mut reply = reply;
        reply["role"] = json!("assistant");
        reply["time"] = json!(now);
        reply["model"] = json!(a.model_name);
        reply["provider"] = json!(a.provider_kind);
        chat.push(reply);
        if a.saving {
            let _ = a.store.save(chat, true);
        }
        chat.title().to_string()
    });
    if let Some(title) = title {
        ui.set_chat_title(title.into());
    }
    if ui.get_history_open() {
        refresh_chats(ui);
    }
}

/// Asks ``question`` (or stops the answer on its way, as the Python panel does when Return is pressed again).
pub fn submit(ui: &Panel, question: &str) {
    if ui.get_busy() {
        stop();
        return;
    }
    let question = question.trim();
    if question.is_empty() {
        return;
    }
    let job = with(|a| {
        let cancel = Arc::new(AtomicBool::new(false));
        a.cancel = Some(cancel.clone());
        a.streamed.clear();
        a.cited.push(vec![]);
        let scope = a.scope.clone();
        a.turns.push(TurnData {
            question: question.into(),
            scope: scope.as_deref().map(|s| format!("Only from {}", file_name(s))).unwrap_or_default().into(),
            status: "Searching your files…".into(),
            ..TurnData::default()
        });
        Job { generation: a.generation, turn: a.turns.row_count() - 1, question: question.to_string(), history: a.history.clone(), scope, cancel }
    });
    let Some(job) = job else { return };
    ui.set_query(SharedString::default());
    ui.set_busy(true);
    ui.set_history_open(false);
    with(|a| a.jobs.as_ref().map(|j| j.send(job)));
    ui.invoke_scroll_thread_bottom();
}

pub fn stop() {
    with(|a| {
        if let Some(cancel) = &a.cancel {
            cancel.store(true, Ordering::Relaxed);
        }
    });
}

fn file_name(path: &str) -> String {
    std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string())
}

/// An empty chat: whatever answer is on its way is stopped and dropped.
pub fn new_chat(ui: &Panel) {
    stop();
    with(|a| {
        a.generation += 1;
        a.turns.set_vec(vec![]);
        a.cited.clear();
        a.history.clear();
        a.chat = None;
        a.cancel = None;
    });
    ui.set_busy(false);
    ui.set_chat_title("New chat".into());
    if ui.get_history_open() {
        refresh_chats(ui);
    }
}

pub fn toggle_history(ui: &Panel) {
    let open = !ui.get_history_open();
    if open {
        refresh_chats(ui);
    }
    ui.set_history_open(open);
}

fn refresh_chats(ui: &Panel) {
    let rows = with(|a| {
        let current = a.chat.as_ref().map(|c| c.id().to_string()).unwrap_or_default();
        let mut rows = vec![];
        for (name, items) in chats::group(&a.store.list("")) {
            rows.push(ChatRow { header: true, title: name.to_uppercase().into(), ..ChatRow::default() });
            for chat in items {
                rows.push(ChatRow { header: false, current: chat.id == current, title: chat.title.into(), id: chat.id.into() });
            }
        }
        rows
    })
    .unwrap_or_default();
    ui.set_chat_rows(ModelRc::new(VecModel::from(rows)));
}

/// Shows a saved chat, and carries on from it.
pub fn open_chat(ui: &Panel, id: &str) {
    stop();
    let Some(Some(chat)) = with(|a| a.store.load(id)) else { return };
    let (mut turns, mut cited, mut history) = (vec![], vec![], vec![]);
    let messages = chat.messages().to_vec();
    let mut at = 0;
    while at < messages.len() {
        let message = &messages[at];
        if message["role"] != "user" {
            at += 1;
            continue;
        }
        let question = message["content"].as_str().unwrap_or("").to_string();
        let reply = messages.get(at + 1).filter(|m| m["role"] == "assistant");
        let mut turn = TurnData { question: question.as_str().into(), ..TurnData::default() };
        if let Some(scope) = message["scope"].as_str() {
            turn.scope = format!("Only from {}", file_name(scope)).into();
        }
        let mut paths = vec![];
        if let Some(reply) = reply {
            let content = reply["content"].as_str().unwrap_or("");
            turn.answer = display(content).into();
            turn.error = reply["error"].as_str().unwrap_or("").into();
            let sources: Vec<SourceChip> = reply["sources"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(i, s)| {
                    paths.push(s["path"].as_str().unwrap_or("").to_string());
                    let location = s["location"].as_str().filter(|l| !l.is_empty()).or(s["label"].as_str()).unwrap_or("");
                    chip(s["marker"].as_u64().map(|m| m as usize).unwrap_or(i + 1), s["filename"].as_str().unwrap_or(""), location)
                })
                .collect();
            turn.sources = ModelRc::new(VecModel::from(sources));
            if !content.is_empty() && reply["error"].is_null() {
                history.push(Message::new("user", &question));
                history.push(Message::new("assistant", content));
            }
        }
        turns.push(turn);
        cited.push(paths);
        at += if reply.is_some() { 2 } else { 1 };
    }
    let title = chat.title().to_string();
    with(|a| {
        a.generation += 1;
        a.turns.set_vec(turns);
        a.cited = cited;
        a.history = history;
        a.chat = Some(chat);
        a.cancel = None;
    });
    ui.set_busy(false);
    ui.set_chat_title(title.into());
    ui.set_history_open(false);
    ui.invoke_scroll_thread_bottom();
}

/// The file behind source ``source`` of turn ``turn``.
pub fn source_path(turn: i32, source: i32) -> Option<String> {
    with(|a| a.cited.get(turn as usize)?.get(source as usize).cloned()).flatten()
}

/// Fills the chat with one finished exchange (for snapshots: no model is asked).
pub fn demo(ui: &Panel) {
    with(|a| {
        a.turns.set_vec(vec![TurnData {
            question: "What did we decide about working from home?".into(),
            answer: display(
                "**Decision**\n- Staff may work from home up to two days a week [1].\n- Core hours are 10:00 to 15:00, wherever people work [1].\n- The policy is reviewed after six months [2].",
            )
            .into(),
            sources: ModelRc::new(VecModel::from(vec![
                chip(1, "remote_work_policy.docx", "paragraphs 3–5"),
                chip(2, "meeting_notes_march.md", "lines 12–18"),
            ])),
            ..TurnData::default()
        }]);
    });
    ui.set_chat_title("What did we decide about working from home?".into());
}

/// Opens the newest saved chat (for snapshots).
pub fn open_saved(ui: &Panel) {
    if let Some(Some(id)) = with(|a| a.store.list("").first().map(|c| c.id.clone())) {
        open_chat(ui, &id);
    }
}

pub fn clear_demo(ui: &Panel) {
    with(|a| a.turns.set_vec(vec![]));
    ui.set_chat_title("New chat".into());
}
