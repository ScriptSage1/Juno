//! juno-rs: Juno's core from the command line.
//!
//!   juno-rs search "query" [--limit N] [--per-file N] [--weak] [--keyword] [--home DIR]   results as JSON
//!   juno-rs batch QUERIES.txt [--weak] [--keyword] [--home DIR]                         one JSON line per query
//!   juno-rs index [--quiet] [--keyword] [--home DIR]                                     bring the index up to date
//!   juno-rs code-index FOLDER... [--keyword] [--home DIR]                             build code.sqlite (search_code)
//!   juno-rs startup [status|enable|disable|refresh] [--folder DIR]                    start Juno at sign-in
//!   juno-rs shortcut read PATH                                                        what a .lnk starts, as JSON
//!   juno-rs models [download|remove KEY]                                   model files and the engine (engine, embed-text, …)
//!   juno-rs settings [set KEY=JSON...]                                    the stored settings; set saves as Python does
//!   juno-rs connect [add|remove TOOL | check PROGRAM]                     AI tools and Juno's entry in each (add: no check)
//!   juno-rs keys get|put|delete SERVICE NAME [VALUE]                      Credential Manager as keyring keeps it (parity)
//!   juno-rs ocr FILE... [--threads N] [--interval S]                      text OCR reads, one JSON line per file
//!   juno-rs bench QUERIES.txt [--repeat N] [--hybrid] [--home DIR]                        search time per query
//!   juno-rs --mcp [--home DIR]                                                         the MCP server on stdin/stdout
//!   juno-rs ask "question" [--provider KIND] [--model M] [--scope FILE] [--json] [--home DIR]  an answer from the files
//!
//! For the parity scripts (JSON cases on stdin, one JSON line out per case):
//!   juno-rs proof            answers checked against their sources (proof.check)
//!   juno-rs stream           citations cleaned while an answer streams (CitationStream)
//!   juno-rs sources          retrieval, chosen sources and the prompt for questions
//!   juno-rs ask-batch        whole answers (with --provider / --model)
//!   juno-rs picture-jpeg FILE OUT   the base64 JPEG a picture is embedded from (picture vectors)
//!
//! Search and indexing use meaning (the EmbeddingGemma vectors, through the llama.cpp search server: Python's if it
//! runs, else one started here) unless --keyword, search by meaning is off in settings, or the model is missing.
//!
//! The data folder is --home, else JUNO_HOME, else Juno's usual folder (the index the Python app keeps).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use juno_core::ask::{self, CitationStream, Event, Question, Source};
use juno_core::embed::{Embedder, QueryVectors};
use juno_core::providers::{self, Message};
use juno_core::runtime::Runtime;
use juno_core::{data_home, Index, SearchOptions, Settings};

/// Stops this process's servers when a command ends (a linger timer may still hold the runtime at exit, and Python
/// removes its records at exit too).
struct Stop<'a>(&'a Option<Embedder>);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        if let Some(embedder) = self.0 {
            embedder.runtime.stop_all();
        }
    }
}

/// The embedder, unless --keyword, meaning is off, or the engine or model is missing (said on stderr).
fn embedder(settings: &Settings, keyword: bool) -> Option<Embedder> {
    if keyword {
        return None;
    }
    let embedder = Embedder::from_settings(settings, Runtime::new(settings))?;
    if let Some(reason) = embedder.available() {
        eprintln!("{reason}: keyword matches only");
        return None;
    }
    Some(embedder)
}

fn meaning(embedder: &Option<Embedder>) -> Option<&dyn QueryVectors> {
    embedder.as_ref().map(|e| e as &dyn QueryVectors)
}

fn take_value(args: &mut Vec<String>, flag: &str) -> Option<String> {
    let at = args.iter().position(|a| a == flag)?;
    args.remove(at);
    (at < args.len()).then(|| args.remove(at))
}

fn take_flag(args: &mut Vec<String>, flag: &str) -> bool {
    match args.iter().position(|a| a == flag) {
        Some(at) => {
            args.remove(at);
            true
        }
        None => false,
    }
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let home = take_value(&mut args, "--home").map(PathBuf::from).unwrap_or_else(data_home);
    let settings = Settings::load(&home);
    let command = if args.is_empty() { String::new() } else { args.remove(0) };
    match command.as_str() {
        "--mcp" | "mcp" => juno_core::mcp::serve(&home).map_err(|e| e.to_string()),
        "search" => {
            let mut options = SearchOptions::default();
            if let Some(v) = take_value(&mut args, "--limit") {
                options.limit = v.parse().map_err(|_| "--limit takes a number")?;
            }
            if let Some(v) = take_value(&mut args, "--per-file") {
                options.per_file = v.parse().map_err(|_| "--per-file takes a number")?;
            }
            options.include_weak = take_flag(&mut args, "--weak");
            let embedder = embedder(&settings, take_flag(&mut args, "--keyword"));
            let _stop = Stop(&embedder);
            let query = args.join(" ");
            let index = Index::open(&settings).map_err(|e| e.to_string())?;
            let results = index.search(&query, &options, meaning(&embedder)).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&results).unwrap());
            Ok(())
        }
        "batch" => {
            // one query per line in, one JSON array of results per line out (the parity script's input)
            let options = SearchOptions { include_weak: take_flag(&mut args, "--weak"), ..SearchOptions::default() };
            let embedder = embedder(&settings, take_flag(&mut args, "--keyword"));
            let _stop = Stop(&embedder);
            let file = args.first().ok_or("batch needs a file with one query per line")?;
            let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
            let index = Index::open(&settings).map_err(|e| e.to_string())?;
            for query in text.lines() {
                let results = index.search(query, &options, meaning(&embedder)).map_err(|e| e.to_string())?;
                println!("{}", serde_json::to_string(&results).unwrap());
            }
            Ok(())
        }
        "index" => {
            // names, the text of new and changed files, then vectors; prints the summary as JSON
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let quiet = take_flag(&mut args, "--quiet");
            let embedder = embedder(&settings, take_flag(&mut args, "--keyword"));
            let _stop = Stop(&embedder);
            let summary = juno_core::update(&settings, embedder.as_ref(), &cancel, &mut |p| {
                if !quiet && p.phase != "indexing" {
                    eprintln!("{} {}/{}", p.phase, p.done, p.total);
                }
            })?;
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            Ok(())
        }
        "code-index" => {
            // code.sqlite in the data folder from these folders' code files, then their vectors (unless --keyword);
            // prints {files, removed, embedded, seconds}
            let started = Instant::now();
            let embedder = embedder(&settings, take_flag(&mut args, "--keyword"));
            let _stop = Stop(&embedder);
            if args.is_empty() {
                return Err("code-index needs one or more folders".into());
            }
            let mut index = juno_core::code_index::CodeIndexWriter::open(&settings.code_db_path())?;
            let (mut files, mut removed) = (0, 0);
            for root in &args {
                let found = juno_core::indexer::code_files(std::path::Path::new(root));
                let (read, gone) = index.update_root(root, &found, &|| false)?;
                files += read;
                removed += gone;
            }
            let embedded = match &embedder {
                Some(embedder) => index.embed_missing(embedder, &|| false, &mut |done, total| eprintln!("learning code {done}/{total}"))?,
                None => 0,
            };
            let seconds = started.elapsed().as_secs_f64();
            println!("{}", serde_json::json!({"files": files, "removed": removed, "embedded": embedded, "seconds": seconds}));
            Ok(())
        }
        "connect" => {
            use juno_core::connect::{self, TOOLS};
            if args.first().map(String::as_str) == Some("check") {
                // juno-rs connect check PROGRAM: the handshake an AI tool's start of PROGRAM --mcp gets
                let program = args.get(1).ok_or("usage: juno-rs connect check PROGRAM")?;
                let env: serde_json::Map<String, serde_json::Value> =
                    connect::server_spec().env.into_iter().map(|(k, v)| (k, serde_json::Value::from(v))).collect();
                let entry = serde_json::json!({"command": program, "args": ["--mcp"], "env": env});
                connect::check_server(&entry, std::time::Duration::from_secs(45))?;
                println!("the server answered as Juno");
                return Ok(());
            }
            if let (Some(action), Some(id)) = (args.first(), args.get(1)) {
                let tool = connect::tool(id).ok_or(format!("no tool {id}"))?;
                match action.as_str() {
                    "add" => tool.add()?,
                    "remove" => tool.disconnect(connect::NAME)?,
                    other => return Err(format!("unknown action {other}")),
                }
            }
            let spec = connect::server_spec();
            let tools: Vec<serde_json::Value> = TOOLS
                .iter()
                .map(|t| {
                    let status = t.status();
                    serde_json::json!({"id": t.id(), "name": t.name(), "found": t.found(), "state": status.state, "detail": status.detail,
                                       "path": t.path().map(|p| p.display().to_string())})
                })
                .collect();
            println!("{}", serde_json::json!({"spec": {"command": spec.command, "args": spec.args, "env": spec.env.into_iter().map(|(k, v)| (k, serde_json::Value::from(v))).collect::<serde_json::Map<String, serde_json::Value>>()}, "tools": tools}));
            Ok(())
        }
        "keys" => {
            let (Some(action), Some(service), Some(name)) = (args.first(), args.get(1), args.get(2)) else {
                return Err("usage: juno-rs keys get|put|delete SERVICE NAME [VALUE]".into());
            };
            match action.as_str() {
                "get" => println!("{}", juno_core::keys::get_in(service, name)),
                "put" => juno_core::keys::put_in(service, name, args.get(3).map(String::as_str).unwrap_or(""))?,
                "delete" => juno_core::keys::delete_in(&[service.as_str()], name),
                other => return Err(format!("unknown action {other}")),
            }
            Ok(())
        }
        "settings" => {
            if args.first().map(String::as_str) == Some("set") {
                let mut changes = serde_json::Map::new();
                for pair in &args[1..] {
                    let (key, value) = pair.split_once('=').ok_or("usage: juno-rs settings set KEY=JSON...")?;
                    let value: serde_json::Value = serde_json::from_str(value).map_err(|e| format!("{key}: {e}"))?;
                    changes.insert(key.to_string(), value);
                }
                juno_core::settings::save_changes(&settings.home, &changes).map_err(|e| e.to_string())?;
            }
            println!("{}", serde_json::Value::Object(juno_core::settings::stored(&settings.home)));
            Ok(())
        }
        "models" => {
            // no action: every file's state and what first-run setup would offer, as JSON
            let home = &settings.home;
            match (args.first().map(String::as_str), args.get(1).map(String::as_str)) {
                (None, _) => {
                    let keys = [juno_core::models::ENGINE, "embed-text", "embed-pictures", "answer"];
                    let states: Vec<_> = keys.iter().filter_map(|k| juno_core::models::state(home, k)).collect();
                    println!("{}", serde_json::json!({"files": states, "first_run": juno_core::models::first_run_needs(home)}));
                    Ok(())
                }
                (Some(action @ ("download" | "remove")), Some(key)) => {
                    let cancel = std::sync::atomic::AtomicBool::new(false);
                    let mut shown = 0u64;
                    let mut progress = |done: u64, total: u64| {
                        let step = (done * 20).checked_div(total).unwrap_or(0);
                        if step > shown || done == total {
                            shown = step;
                            eprintln!("{} of {}", juno_core::models::mb(done), juno_core::models::mb(total));
                        }
                    };
                    let result = match (action, key) {
                        ("download", juno_core::models::ENGINE) => juno_core::models::download_engine(home, &mut progress, &cancel).map(|p| p.display().to_string()),
                        ("download", key) => juno_core::models::download(home, key, &mut progress, &cancel).map(|p| p.display().to_string()),
                        ("remove", juno_core::models::ENGINE) => juno_core::models::remove_engine(home, None).map(|r| r.to_string()),
                        (_, key) => juno_core::models::remove(home, key, None).map(|r| r.to_string()),
                    };
                    println!("{}", result.map_err(|e| e.to_string())?);
                    Ok(())
                }
                _ => Err("usage: juno-rs models [download|remove KEY]".into()),
            }
        }
        "startup" => {
            // start at sign-in: status | enable | disable | refresh, in the Startup folder or --folder DIR
            use juno_core::startup;
            let folder = take_value(&mut args, "--folder").map(PathBuf::from);
            let at = folder.as_deref();
            let changed = match args.first().map(String::as_str).unwrap_or("status") {
                "status" => false,
                "enable" => startup::enable(at).map(|_| true)?,
                "disable" => startup::disable(at).map(|_| true)?,
                "refresh" => startup::refresh(at)?,
                other => return Err(format!("startup takes status, enable, disable or refresh, not {other}")),
            };
            let link = folder.clone().unwrap_or_else(startup::startup_folder).join(startup::NAME);
            println!("{}", serde_json::json!({"enabled": startup::enabled(at), "changed": changed, "link": link, "program": startup::program()}));
            Ok(())
        }
        "shortcut" => {
            // shortcut read PATH: what a .lnk starts, as JSON (the parity script's reader)
            let path = args.get(1).filter(|_| args.first().map(String::as_str) == Some("read")).ok_or("usage: shortcut read PATH")?;
            let link = juno_core::shortcut::read(std::path::Path::new(path))?;
            println!("{}", serde_json::to_string(&link).unwrap());
            Ok(())
        }
        "ocr" => {
            // what the OCR layer reads in pictures, videos and scanned PDFs: {path, passages, seconds} or {path, error}
            let threads: usize = take_value(&mut args, "--threads").and_then(|v| v.parse().ok()).unwrap_or(4);
            let interval: f64 = take_value(&mut args, "--interval").and_then(|v| v.parse().ok()).unwrap_or(10.0);
            let dir = juno_core::ocr::model_dir(&settings.home).ok_or_else(|| juno_core::ocr::missing(&settings.home).unwrap_or_default())?;
            let ocr = juno_core::ocr::Ocr::new(dir, threads);
            let cancel = std::sync::atomic::AtomicBool::new(false);
            if take_flag(&mut args, "--lines") {
                // development: each picture's raw lines (corners, text, score) before layout
                for path in &args {
                    let picture = juno_core::media::open_picture(std::path::Path::new(path))?;
                    let lines = ocr.read_lines(&picture)?;
                    let rows: Vec<serde_json::Value> = lines.iter().map(|l| serde_json::json!([l.corners, l.text, l.score])).collect();
                    println!("{}", serde_json::json!({"path": path, "lines": rows}));
                }
                return Ok(());
            }
            for path in &args {
                let started = Instant::now();
                let line = match juno_core::media::ocr_passages(&ocr, &settings.home, path, interval, &cancel) {
                    Ok(passages) => {
                        let rows: Vec<serde_json::Value> = passages.iter().map(|p| serde_json::json!([p.kind, p.text, p.loc])).collect();
                        serde_json::json!({"path": path, "passages": rows, "seconds": started.elapsed().as_secs_f64()})
                    }
                    Err(error) => serde_json::json!({"path": path, "error": error.to_string()}),
                };
                println!("{line}");
            }
            Ok(())
        }
        "bench" => {
            let repeat: usize = take_value(&mut args, "--repeat").map(|v| v.parse().unwrap_or(20)).unwrap_or(20);
            let embedder = embedder(&settings, !take_flag(&mut args, "--hybrid"));
            let _stop = Stop(&embedder);
            let file = args.first().ok_or("bench needs a file with one query per line")?;
            let queries: Vec<String> = std::fs::read_to_string(file)
                .map_err(|e| format!("{file}: {e}"))?
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect();
            let started = Instant::now();
            let index = Index::open(&settings).map_err(|e| e.to_string())?;
            let opened = started.elapsed();
            let options = SearchOptions { include_weak: true, ..SearchOptions::default() };
            let mut times = vec![];
            for _ in 0..repeat {
                for q in &queries {
                    let t = Instant::now();
                    index.search(q, &options, meaning(&embedder)).map_err(|e| e.to_string())?;
                    times.push(t.elapsed().as_secs_f64() * 1000.0);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let at = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
            println!(
                "{{\"open_ms\": {:.2}, \"searches\": {}, \"median_ms\": {:.3}, \"p95_ms\": {:.3}, \"max_ms\": {:.3}}}",
                opened.as_secs_f64() * 1000.0,
                times.len(),
                at(0.5),
                at(0.95),
                at(1.0)
            );
            Ok(())
        }
        "proof" => {
            for case in stdin_cases()? {
                let sources: Vec<Source> = case["sources"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|s| Source {
                        n: s["n"].as_u64().unwrap_or(0) as usize,
                        text: text(&s["text"]),
                        filename: text(&s["filename"]),
                        label: text(&s["label"]),
                        location: text(&s["location"]),
                        parts: s["parts"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .map(|p| (text(&p[0]), p[1].as_object().cloned().unwrap_or_default()))
                            .collect(),
                        ..Source::default()
                    })
                    .collect();
                let checked = juno_core::proof::check(&text(&case["answer"]), &sources, &text(&case["question"]), juno_core::proof::NOT_FOUND);
                println!("{}", serde_json::to_string(&checked).unwrap());
            }
            Ok(())
        }
        "picture-jpeg" => {
            let (Some(file), Some(out)) = (args.first(), args.get(1)) else { return Err("usage: juno-rs picture-jpeg FILE OUT".into()) };
            let frames = juno_core::media::picture_frames(&settings.home, file, &[], juno_core::embed::PICTURE_SIDE)?;
            let jpeg = juno_core::embed::picture_jpeg(&frames.first().ok_or("No picture")?.1)?;
            std::fs::write(out, jpeg).map_err(|e| e.to_string())?;
            Ok(())
        }
        "stream" => {
            for case in stdin_cases()? {
                let valid = case["valid"].as_array().into_iter().flatten().filter_map(|v| v.as_u64()).map(|v| v as usize);
                let mut stream = CitationStream::new(valid);
                let mut pieces: Vec<String> = case["tokens"].as_array().into_iter().flatten().map(|t| stream.feed(&text(t))).collect();
                pieces.push(stream.finish());
                println!("{}", serde_json::json!({"pieces": pieces, "text": stream.text, "used": stream.used()}));
            }
            Ok(())
        }
        "sources" => {
            // retrieval, the chosen sources and the messages for each case: {question, query, history, scope, beyond, kind}
            let embedder = embedder(&settings, take_flag(&mut args, "--keyword"));
            let _stop = Stop(&embedder);
            let index = Index::open(&settings).map_err(|e| e.to_string())?;
            for case in stdin_cases()? {
                let question = text(&case["question"]);
                let query = case["query"].as_str().map(String::from).unwrap_or_else(|| question.clone());
                let mut queries = vec![query.clone()];
                queries.extend(case["searches"].as_array().into_iter().flatten().map(text));
                let scope = case["scope"].as_str();
                let history: Vec<Message> = serde_json::from_value(case["history"].clone()).unwrap_or_default();
                let (ranked, retrieved) = ask::gather(&index, &queries, meaning(&embedder), scope);
                let sources = ask::build_sources(&index, &ask::choose(&index, &ranked, scope), ask::budget_chars(case["kind"].as_str().unwrap_or("local")));
                let messages = ask::build_messages(&question, &sources, &history, case["beyond"].as_bool().unwrap_or(false), scope, Some(&query), !sources.is_empty());
                let ranked: Vec<serde_json::Value> = ranked.iter().map(|c| serde_json::json!([c.segment_id, c.relevance])).collect();
                println!("{}", serde_json::json!({"retrieved": retrieved, "ranked": ranked, "sources": sources, "messages": messages}));
            }
            Ok(())
        }
        "ask" | "ask-batch" => {
            let kind = take_value(&mut args, "--provider");
            let model = take_value(&mut args, "--model");
            let scope = take_value(&mut args, "--scope");
            let as_json = take_flag(&mut args, "--json");
            let embedder = embedder(&settings, take_flag(&mut args, "--keyword"));
            let _stop = Stop(&embedder);
            let runtime = embedder.as_ref().map(|e| e.runtime.clone()).unwrap_or_else(|| Runtime::new(&settings));
            let provider = providers::for_settings(&settings, runtime.clone(), kind.as_deref(), model.as_deref());
            let index = Index::open(&settings).map_err(|e| e.to_string())?;
            let cases: Vec<serde_json::Value> = if command == "ask" {
                vec![serde_json::json!({"question": args.join(" "), "scope": scope})]
            } else {
                stdin_cases()?
            };
            for case in cases {
                let history: Vec<Message> = serde_json::from_value(case["history"].clone()).unwrap_or_default();
                let question = text(&case["question"]);
                let q = Question { question: &question, history: &history, only_path: case["scope"].as_str(), beyond: settings.answer_beyond_files };
                let live = command == "ask" && !as_json;
                let mut on_event = |event: Event| match event {
                    Event::Token(t) if live => {
                        use std::io::Write;
                        print!("{t}");
                        let _ = std::io::stdout().flush();
                    }
                    Event::Status(s) if live => eprintln!("· {s}"),
                    _ => {}
                };
                let result = ask::ask(&index, provider.as_ref(), meaning(&embedder), &q, &mut on_event, &|| false);
                match result {
                    Ok(answer) if live => {
                        println!();
                        for c in &answer.citations {
                            println!("[{}] {} · {}", c.number.unwrap_or(0), c.filename, c.location);
                        }
                        for flag in &answer.flags {
                            eprintln!("unverified: {} ({})", flag.sentence, flag.reasons.join(", "));
                        }
                    }
                    Ok(answer) => println!("{}", serde_json::to_string(&answer).unwrap()),
                    Err(error) if live => return Err(error.to_string()),
                    Err(error) => println!("{}", serde_json::json!({"error": error.to_string()})),
                }
            }
            runtime.stop_all();
            Ok(())
        }
        _ => Err("usage: juno-rs search \"query\" [--limit N] [--per-file N] [--weak] [--home DIR]\n       \
                  juno-rs bench QUERIES.txt [--repeat N] [--home DIR]"
            .into()),
    }
}

/// The JSON array of cases on stdin.
fn stdin_cases() -> Result<Vec<serde_json::Value>, String> {
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).map_err(|e| e.to_string())?;
    serde_json::from_str(&input).map_err(|e| format!("stdin: {e}"))
}

fn text(value: &serde_json::Value) -> String {
    value.as_str().unwrap_or("").to_string()
}

fn main() -> ExitCode {
    let result = run();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
