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
| UI | PySide6 (Qt widgets) | Slint with its CPU renderer (measured: 180+ fps while animating in ~35 MB, against ~65 fps in ~110 MB for its OpenGL renderer); "Made with Slint" credit in About, per its royalty-free licence |
| Index | sqlite3 + FTS5 | rusqlite (bundled SQLite, FTS5), same schema |
| Text from files | pymupdf, python-docx/pptx, openpyxl | PDF: MuPDF itself (mupdf-sys, the engine under pymupdf, so the text is the same); DOCX, PPTX, XLSX: zip + roxmltree |
| OCR, picture and meaning vectors | rapidocr, llama.cpp servers | the same llama.cpp servers over HTTP (Juno already owns them); OCR via ONNX Runtime (`ort`) |
| Ask Juno providers | httpx | reqwest (blocking client on worker threads) |
| MCP server | Python stdio JSON-RPC | the same protocol, `juno-rs --mcp` |
| Folder watching, hotkey, tray | watchdog, Win32 via ctypes | notify, global-hotkey, tray-icon |

## Milestones

Each milestone ends with a parity check against the Python app on the benchmark corpus and is committed on its own.

1. **Core search (done).** `juno-core` opens the existing index read-only and runs keyword search exactly as
   `juno/index.py` does: tokens, word variants, identifier and date forms, phrase lists, rank fusion, the confidence
   rule, per-file cap, weak matches, snippets, location labels, folders. `juno-cli search` prints the results as JSON.
   Parity: `rust/parity/search_parity.py` runs both on many queries and compares result lists.
2. **The panel (done, first cut).** `crates/juno-app` (`juno.exe`): search bar, results in the Python panel's
   sections, preview with the file's text, footer, empty states and weaker matches; the quiet look in dark and light
   (following settings.json `theme`); the shortcut from settings, tray icon, open / show in folder; searches on a
   worker thread. `juno --snapshot DIR` draws every state in both themes; `juno --measure FILE` times start-up.
   Still to come in later milestones: filter chips, the shell's file icons and picture thumbnails, query words
   highlighted in the preview, the Ask and Settings buttons.
3. **Indexing (done: names and text).** `juno-core::indexer` (`juno-rs index`) does layers 1 and 2 of
   `Index.update`: the folder walk with the same skip rules, change detection, names first, then the text of new and
   changed files read on worker threads (one MuPDF context per thread) and written in order: the same rows, location
   JSON, search text with its header line, and "pending" layer rows for scanned PDF pages, so the Python app carries on
   with OCR, vectors, pictures and PDF tables. "Only new files" folders, the OCR switch, stale folders and the header
   signature refresh are ported too.
   Parity: `rust/parity/index_parity.py` indexes a folder with both and compares every row, then each updates the
   other's index (nothing to re-read). Identical on corpus_medium, mcp_lite and mcp_scale (4,351 files, 15,400
   passages). Speed on mcp_scale (2,670 files, warm disk cache, median of 3): first index 1.6 s against 8.8 s;
   a check with nothing changed 0.12 s for both (the folder walk).
   Still to come: the folder watcher (milestone 6, with the tray app's background work).
4. **Meaning search (done).** `juno-core::runtime` ports `juno/runtime.py` for the search and index roles: the
   same server records, lock files and job objects, so either app uses a server the other started; the same
   arguments, CPU/GPU choice, graphics card check (its verdicts shared in run\gpu_check.json), restart after a
   crash and the index server's one-minute linger. `juno-core::embed` is EmbeddingGemma's prompts and batching
   (`ai.Embedder`), search gains the meaning list, the vector matrix, reciprocal-rank fusion with it, the picture
   lift and the meaning floors, and indexing embeds passages without a vector. The panel shows keyword matches at
   once and adds meaning matches when the query's vector arrives (the search server starts with the app), instead
   of making every search wait for the server as the Python panel does.
   Parity: `rust/parity/meaning_parity.py` indexes a folder with both apps (vectors on the CPU) and compares every
   vector, then runs both apps' hybrid search on the same index through one search server (Rust must find Python's
   through its record). corpus_medium: 726 vectors alike (lowest cosine 0.999999), 326 queries identical (308 with
   meaning matches). Run on this PC with DigUp's build of EmbeddingGemma 2 standing in for Juno's (JUNO_EMBED_MODEL,
   development only), the engine from JUNO_LLAMA_DIR.
   Still to come: picture vectors and the picture projector (milestone 6), retrieval for answers (milestone 5).
5. **Ask Juno.** Providers (local server, Claude and ChatGPT subscriptions, API keys), retrieval (`juno/rag.py`),
   answer proof (`juno/proof.py`), streaming, chats store (same JSON files).
6. **Everything else.** Settings pages, first-run setup, model downloads, MCP server, code search, OCR and picture
   layers, start at sign-in.
7. **Switch over.** Full parity run, packaging (one exe + llama.cpp), the Python app retired.

## Building

`rust\cargo.cmd build --release` (not plain `cargo`): MuPDF is compiled from C by mupdf-sys, which needs the Visual
Studio 2022 build tools (`cargo.cmd` finds them with vswhere and loads their environment, and pins the v143 toolset)
and libclang for its bindings (`rust\.tools\libclang\libclang.dll`, taken from the `libclang` package on PyPI;
not committed: `pip download libclang` and copy `clang\native\libclang.dll` there). The first build takes a few
minutes; later builds reuse the compiled MuPDF.

## Rules

- Same files, same formats: settings.json, index.sqlite, chats. No migration step for users.
- Port behaviour, not just shape: every rule in the Python code (thresholds, fusion constants, the confidence
  floor) moves over with its comment, and the parity script is the judge.
- No Claude co-author on commits.
