# Juno in Rust: the rewrite plan

Branch `optimization`, folder `rust/`. The Python app keeps working and shipping until the Rust app matches it; the two
share the data folder (`%LOCALAPPDATA%\Juno`, or `JUNO_HOME`) and **the same index file** (`index.sqlite`, schema
version 3), so either can run against the other's index while the rewrite is under way.

## Why, and what to expect

Measured on the Python app (2026-12-15): keyword search takes ~0.5 ms and every animation already paints in 1-6 ms of a
10 ms frame, so search speed and animation smoothness are not where Rust wins. Where it does: start-up (Python spends
~0.5 s importing the UI and ~0.5 s building the window), memory (~190 MB hidden, ~205 MB open), one small executable
instead of a Python install, and indexing throughput (text extraction and hashing run in parallel without a GIL).

## Stack

| Part | Python today | Rust |
|---|---|---|
| UI | PySide6 (Qt widgets) | Slint (GPU or software renderer; "Made with Slint" credit in About, per its royalty-free licence) |
| Index | sqlite3 + FTS5 | rusqlite (bundled SQLite, FTS5), same schema |
| Text from files | pymupdf, python-docx/pptx, openpyxl | PDF: pdfium; Office: zip + quick-xml; spreadsheets: calamine |
| OCR, picture and meaning vectors | rapidocr, llama.cpp servers | the same llama.cpp servers over HTTP (Juno already owns them); OCR via ONNX Runtime (`ort`) |
| Ask Juno providers | httpx | reqwest (blocking client on worker threads) |
| MCP server | Python stdio JSON-RPC | the same protocol, `juno-rs --mcp` |
| Folder watching, hotkey, tray | watchdog, Win32 via ctypes | notify, global-hotkey, tray-icon |

## Milestones

Each milestone ends with a parity check against the Python app on the benchmark corpus and is committed on its own.

1. **Core search (started).** `juno-core` opens the existing index read-only and runs keyword search exactly as
   `juno/index.py` does: tokens, word variants, identifier and date forms, phrase lists, rank fusion, the confidence
   rule, per-file cap, weak matches, snippets, location labels, folders. `juno-cli search` prints the results as JSON.
   Parity: `rust/parity/search_parity.py` runs both on many queries and compares result lists.
2. **The panel.** Slint window: search bar, results with sections, preview, filters, footer; the quiet look in
   dark and light; hotkey, tray, open / show in folder. Searches through `juno-core`.
3. **Indexing.** Folder walk, change detection (`files` mtime/size), text extraction per type, `segments` + `fts`
   writes, "only new files" folders, the watcher. Writes the same schema; Python can read what Rust indexed.
4. **Meaning search.** llama.cpp embedding server start/stop (`juno/runtime.py`), vectors, the semantic list and
   hybrid fusion, picture vectors.
5. **Ask Juno.** Providers (local server, Claude and ChatGPT subscriptions, API keys), retrieval (`juno/rag.py`),
   answer proof (`juno/proof.py`), streaming, chats store (same JSON files).
6. **Everything else.** Settings pages, first-run setup, model downloads, MCP server, code search, OCR and picture
   layers, start at sign-in.
7. **Switch over.** Full parity run, packaging (one exe + llama.cpp), the Python app retired.

## Rules

- Same files, same formats: settings.json, index.sqlite, chats. No migration step for users.
- Port behaviour, not just shape: every rule in the Python code (thresholds, fusion constants, the confidence
  floor) moves over with its comment, and the parity script is the judge.
- No Claude co-author on commits.
