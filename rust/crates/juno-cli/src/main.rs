//! juno-rs: Juno's core from the command line.
//!
//!   juno-rs search "query" [--limit N] [--per-file N] [--weak] [--home DIR]   results as JSON
//!   juno-rs batch QUERIES.txt [--weak] [--home DIR]                         one JSON line per query
//!   juno-rs index [--quiet] [--home DIR]                                     bring the index up to date
//!   juno-rs bench QUERIES.txt [--repeat N] [--home DIR]                       search time per query
//!
//! The data folder is --home, else JUNO_HOME, else Juno's usual folder (the index the Python app keeps).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use juno_core::{data_home, Index, SearchOptions, Settings};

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
        "search" => {
            let mut options = SearchOptions::default();
            if let Some(v) = take_value(&mut args, "--limit") {
                options.limit = v.parse().map_err(|_| "--limit takes a number")?;
            }
            if let Some(v) = take_value(&mut args, "--per-file") {
                options.per_file = v.parse().map_err(|_| "--per-file takes a number")?;
            }
            options.include_weak = take_flag(&mut args, "--weak");
            let query = args.join(" ");
            let index = Index::open(&settings).map_err(|e| e.to_string())?;
            let results = index.search(&query, &options).map_err(|e| e.to_string())?;
            println!("{}", serde_json::to_string_pretty(&results).unwrap());
            Ok(())
        }
        "batch" => {
            // one query per line in, one JSON array of results per line out (the parity script's input)
            let options = SearchOptions { include_weak: take_flag(&mut args, "--weak"), ..SearchOptions::default() };
            let file = args.first().ok_or("batch needs a file with one query per line")?;
            let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
            let index = Index::open(&settings).map_err(|e| e.to_string())?;
            for query in text.lines() {
                let results = index.search(query, &options).map_err(|e| e.to_string())?;
                println!("{}", serde_json::to_string(&results).unwrap());
            }
            Ok(())
        }
        "index" => {
            // layers 1 and 2: names, then the text of new and changed files; prints the summary as JSON
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let quiet = take_flag(&mut args, "--quiet");
            let summary = juno_core::update(&settings, &cancel, &mut |p| {
                if !quiet && p.phase != "indexing" {
                    eprintln!("{} {}/{}", p.phase, p.done, p.total);
                }
            })?;
            println!("{}", serde_json::to_string_pretty(&summary).unwrap());
            Ok(())
        }
        "bench" => {
            let repeat: usize = take_value(&mut args, "--repeat").map(|v| v.parse().unwrap_or(20)).unwrap_or(20);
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
                    index.search(q, &options).map_err(|e| e.to_string())?;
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
        _ => Err("usage: juno-rs search \"query\" [--limit N] [--per-file N] [--weak] [--home DIR]\n       \
                  juno-rs bench QUERIES.txt [--repeat N] [--home DIR]"
            .into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
