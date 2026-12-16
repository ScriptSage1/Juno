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
| Ask Juno providers | httpx | ureq (blocking, on worker threads) with Windows' own TLS (SChannel) |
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
   Picture vectors and the picture projector followed in milestone 6.
5. **Ask Juno.** Done. `juno-core::ask` is `juno/rag.py`: the follow-up rewrite, small talk, retrieval (keyword and
   meaning lists of several searches fused by reciprocal rank, scoped to one file when asked), the relevance band,
   diversity (MMR), sources grown with their neighbours within each provider's budget, the prompt, the second look
   (the model may ask to search again) and the citation stream that renumbers citations as they are written.
   `juno-core::proof` is `juno/proof.py` (claims, values, support windows, the rewrite of what the sources do not
   back), with the word measure only. `juno-core::providers` has the six providers: the answer server on this PC
   (the `answer` role of the runtime, started on the first question and stopped after keep_alive_minutes), any
   OpenAI-compatible server, the OpenAI and Claude APIs (keys read from Windows Credential Manager where Python's
   keyring stores them, `juno-core::keys`), and Claude Code and Codex run locked down as Python runs them.
   `juno-core::chats` reads and writes the same chat files. The panel switches to Ask Juno on Tab: the answer
   streams into the chat with its cited files under it (click to open), Stop, New chat (Ctrl+N) and the chat
   history drawer (Ctrl+H), and the footer names the chat model.
   Parity: `rust/parity/ask_parity.py` runs both apps on one indexed home (meaning on the CPU, one search server)
   and compares four things: retrieval, chosen sources and the full prompt for each question; the answer check on
   answers made up from those sources (right, wrong, missing and invalid citations, changed numbers, cut sentences,
   lists, "not in your files" lines, Beyond sections) and hand-written ones (dates, money, codes, times); citation
   streaming on those answers written in seven citation styles and cut into random tokens; and whole answers
   through a mock OpenAI-compatible server that answers from the sources it is sent, asks to search again and
   rewrites follow-ups. corpus_medium: 276 questions, 263 checked answers, 263 streams, 62 whole answers (11 with a
   second search, 10 rewritten): no differences. The answer model is not on this PC: JUNO_ANSWER_MODEL points the
   local provider at another GGUF file (development only). `juno --snapshot` with JUNO_SNAPSHOT_ASK set asks a real
   question in the panel and reopens the saved chat (development only).
   Left out by choice: the Python app's optional reranker (an ONNX cross-encoder for proof and retrieval, off by
   default there): a 590 MB download and a few hundred MB of memory for a gain never measured, against the
   low-memory goal. The Rust app behaves as Python does without it. Still to come: the chat model and API key pages
   of Settings (milestone 6), and asking about one file from search results.
6. **Everything else.** Settings pages, first-run setup, model downloads, MCP server, code search, OCR and picture
   layers, start at sign-in. In progress, one part at a time:
   - MCP server: done. `juno-core::mcp` (`juno --mcp`, `juno-rs --mcp`) is `juno/mcp_server.py`: the protocol,
     search_files (with the kind, date and one-file filters, now in `Index::search` too), read_passage (from a
     passage, a page or a line), search_code, consent per AI tool (mcp_clients.json, a message box) and the call log
     (mcp_calls.jsonl), both shared with the Python app. `juno-core::code_search` is the reading side of
     `juno/code_search.py` (fusion, exact names, call graph).
     Parity: `rust/parity/mcp_parity.py` sends 605 messages (handshake, malformed messages, every bad argument,
     searches with filters, reads, code searches, a refused client) to both servers: every reply and all 594 call
     log entries identical.
   - Code indexer: done. `juno-core::code_index` builds code.sqlite as `juno/code_search.py` does (update_root,
     keep_roots, embed_missing) and runs as the indexer's code layer after the meaning layer (`juno-rs index`; code
     search off deletes the file); `juno-rs code-index FOLDER...` builds it alone. Python is chunked by its syntax tree
     with ruff's parser (`ruff_python_parser`, git tag 0.17.7, Python 3.14 syntax) in place of `ast`: def and class
     lines, decorators, end lines, and each function's calls in the order `ast.NodeVisitor` meets them (CPython's
     field order: a nested def's decorators after its body, dict keys before values, defaults after parameters);
     identifiers NFKC-normalised; null bytes and unknown leading `__future__` features fall back to windows, as
     `ast.parse` refuses them. Parity: `rust/parity/code_parity.py` builds code.sqlite with both from this repo's
     juno and Rust crates, Python's standard library, a copy of the installed packages' Python files and 46
     hand-made edge cases (3.12-3.14 syntax, \r and \x1c line breaks, cp1252, code that does not parse; 25 files
     in all fall back to windows):
     6,429 files and 174,603 chunks identical (text, lines, symbols, calls with lines, keyword rows), also after a
     change, a removal and a new file; 75 vectors at cosine 1.0. Rust builds it in 24.9 s, Python in 78.2 s.
   - Folder watcher and start at sign-in: done. `juno-core::watcher` is `juno/watcher.py` with one recursive
     watch per tracked folder (the notify crate, ReadDirectoryChangesW) instead of up to 6,000 registered
     subfolders, debounced 2 s; changes indexing would never see do not wake it (dot-folders and other skipped
     folders, dot-files, `~$` lock files, credential-looking names, the data folder, a folder's own times, which
     change when indexing reads a file in it). The app (`indexing.rs`) catches up 0.7 s after start, or 15 s after
     sign-in with `juno --startup` (hidden), runs again when the watcher fires, one run at a time; runs are
     automatic ones (`update_with(.., background)`: a quarter of the CPUs, and on battery only names and text,
     retried each minute until mains power), with progress in the footer and summaries in `logs\juno-app.log`.
     `juno-core::shortcut` writes and reads .lnk files through IShellLinkW (no PowerShell), `juno-core::startup`
     is `juno/startup.py`'s enable/disable/enabled/refresh for juno.exe (`juno-rs startup ...`); the same
     Juno.lnk as Python's, so one Juno starts at sign-in. Also fixed: the Rust indexer now honours
     `index_threads`. Parity: `rust/parity/startup_parity.py`: shortcuts written by Python read identically by Rust
     and Rust's sign-in shortcut by Python, each side counts only its own Juno.lnk, and the app run for real on a
     scratch folder: one catch-up run, one run per new file, none for a dot-folder or a lock file, new code indexed.
     Still Python's: the macOS LaunchAgent, the Start menu shortcut, notifications, low priority while hidden, and
     the Settings switch (with the Settings pages).
   - OCR layer: done. `juno-core::ocr` is RapidOCR as Juno runs it (PP-OCRv6 detection and recognition, the
     angle classifier) on ONNX Runtime through `ort`, CPU only, no memory arena; `juno-core::vision` holds the
     OpenCV 5 and Pillow pieces it needs, ported to give the same pixels and boxes (bilinear and Pillow resizing,
     thumbnails, contours, convex hull, minAreaRect and boxPoints, Clipper's round offset, the cubic perspective
     crop); `juno-core::media` opens pictures (EXIF orientation, transparency on white) and reads videos through
     ffmpeg (one frame per `video_interval` seconds, at most 120, repeated frames and text skipped); scanned PDF
     pages are rendered at 200 dpi by MuPDF. The indexer's layer 4 reads every picture, video and scanned PDF whose
     OCR is missing or out of date on worker threads, keeps each read in media_cache by SHA-1 (a copy is not read
     again; Python's cached PDF reads, made with tables, are taken as they are) and replaces the file's text
     passages, its picture vectors kept, then embeds what it read. `juno-rs ocr FILE...` prints what it reads.
     Parity: `rust/parity/ocr_parity.py` on 374 files (scans, screenshots, charts, photos, videos, a scanned
     PDF): 372 (99.5%) read word for word as Python, mean text similarity 1.000 (none below 0.9); the other 2 differ by one character where
     ONNX Runtime 1.31 and Python's 1.24.4 tip a borderline letter. `index_parity.py --ocr` on 38 pictures,
     videos and scans: passages, locations and layer rows identical, and each app finds nothing to read again in
     the other's index. Still Python's: OCR on the graphics card (DirectML), PDF tables.
   - Picture vectors: done. The index server loads the search model's picture projector (`--mmproj`, and
     `--no-mmproj-offload` on the CPU) when the memory budget leaves room for it (1.6 GB), reads the server's
     picture marker from `/props` and reads it again after an HTTP 400; a server without the projector is
     replaced, and another process's is reused only if it has one. `Embedder::embed_pictures` sends batches of 8
     pictures as JPEG (quality 88, 4:2:0 like Pillow, at most 512 pixels). The indexer's layer 5 embeds each
     picture, up to 8 keyframes of a video (near-identical neighbours dropped) and each scanned PDF page, caches
     the vectors in media_cache by SHA-1 in Python's format, and records failures in the layers table.
     Parity: `rust/parity/picture_parity.py` on 38 pictures, videos and scans (DigUp's projector standing in for
     Juno's, CPU): the same 50 frames and locations, layer rows identical, neither app embeds anything again in
     the other's index, a copied picture comes from the cache; vectors mean cosine 0.997, lowest 0.976 (a mostly
     white receipt). Not 1.0 because the JPEGs differ by about 0.1/255 per pixel (Pillow's libjpeg-turbo against
     the jpeg-encoder crate), and the model is that sensitive on some pictures.
   - Model downloads (the core): done. `juno-core::models` is `juno/models.py`: the model files and the pinned
     llama.cpp build, each file's state for Settings (Juno's own copy, the one that came with Juno, JUNO_MODELS_DIR,
     Ollama's, or missing; unfinished downloads), what first-run setup offers, resumable downloads (HTTP Range into
     `.part`, https only, checked by SHA-256, refused without room for the file plus 200 MB), removal of Juno's own
     copy only (after stopping this process's servers that use it), and the engine zip unpacked to the server, its
     libraries and licences (a path leaving the folder refuses the zip). `juno-rs models [download|remove KEY]`.
     Checked: juno-core's tests port tests/test_downloads.py (a local server with fake files: resume after cancel, a
     server without Range, checksum mismatch, the next address, HTTP 404, unsafe zip paths, the pinned build), and
     `rust/parity/models_parity.py` compares state and first-run needs with Python's in 8 data-folder states: identical.
   - Saving settings: done. `juno-core::settings::save_changes` writes settings.json as Python's `Settings.save`
     does (the two apps share it): config.DEFAULTS' keys only, in their order, old keys migrated, json.dumps(indent=2)
     with non-ASCII escaped and Windows line endings, through settings.tmp. `juno-rs settings [set KEY=JSON...]`.
     Parity: `rust/parity/settings_parity.py`, 15 cases (three starting files × five sets of changes): byte for byte.
   - Notice of a newer Juno: done (new; the Python app has none). `juno-core::updates` asks GitHub for Juno's releases
     at most once a day (settings' `check_updates`, on by default; config.DEFAULTS has the key too, so both apps keep
     it), takes the newest finished release whose tag is a version (drafts, pre-releases, test tags and the model
     release are left out), and announces each version once (JUNO_HOME\updates.json). The app checks hourly from a
     minute after start; a newer release shows a Windows notification from the tray icon ("Juno 0.2.0 is available")
     and puts "Get Juno 0.2.0…" at the top of the tray menu: both open the release page. Juno never installs anything.
     Checked: three tests (version order, which release counts, once a day and once per version against a local
     server) and the app against a local server (JUNO_UPDATES_URL): GitHub asked once, Windows showed the notice.
   - Settings: done for five pages (`ui/settings.slint`, `settings_ui.rs`): General (theme, reduce motion, start at
     sign-in, the shortcut, recorded by pressing it, check for updates, version), Folders (tracked folders: add with
     Windows' folder chooser, remove; keep the index up to date; index on battery), Search (search by meaning with its
     download, OCR, pictures, code), Ask Juno (answer model shown, answers beyond your files, chat history and its
     folder) and Advanced (devices, search on the graphics card, keep models loaded, model files with download,
     progress, cancel and remove, the video interval). It opens from the gear in the bar, Ctrl+, or the tray menu; Esc
     goes back. Each change saves at once (save_changes). Takes effect at once: theme, shortcut, start at sign-in,
     folders (the watcher and an indexing run), downloads; indexing reads settings at each run and meaning search at
     each query (a search model downloaded while Juno runs is used from the next search). Devices and keep-loaded
     count from the next start of Juno. A folder inside or around a tracked one is refused for now (Python moves the
     files over: index.adopt, not ported). Checked: snapshots of every page in both themes, tests for the shortcut's
     spelling, the steps, and tracking and untracking folders.
   - First-run setup: done (`ui/setup.slint`, `setup_ui.rs`), three steps as in the Python app: the folders to search
     (Documents, Desktop, Downloads and Pictures where Windows keeps them, with file counts; another folder; everything
     or only new files from now on, with the time estimate and the large-folder hint), the search model and the
     picture search model (both on by default; pictures carry a "Recommended" badge and say what they find), and the
     shortcut (keycaps that answer when it is pressed, change it there) with start at sign-in. It shows at the first
     run (setup not done, no folder tracked; a Juno that tracks folders is marked as set up), and from General → Run
     setup again; Skip setup and Esc work as in Python. Nothing is saved before Continue. Run again, it does not
     switch already tracked folders between everything and only new files (Python does). Checked: snapshots of each
     step in both themes, tests of the counts and estimates, a first start against an empty data folder.
   - AI tools and accounts: done (`connect.rs`, `keys::put`/`delete`, `tools_ui.rs`). Settings → AI tools lists the
     tools found on this PC (Claude Code and Codex through their own `mcp add`; Claude Desktop, Cursor, VS Code,
     VS Code Insiders, Windsurf and Gemini CLI by changing only Juno's entry in their JSON file, keeping the original
     once as `.before-juno` and leaving JSON with comments alone), checks after connecting that the tool can start
     `juno.exe --mcp`, copies the entry for any other tool, and shows the tools that asked (Allowed / Remove) and the
     latest requests. Ask Juno shows the Claude and ChatGPT plans (Sign in opens the CLI's own sign-in); Advanced →
     API keys takes a key in a hidden field and stores it in Windows Credential Manager as Python's keyring does, so
     both apps read each other's keys. Checked: `connect_parity.py`, 30 tool cases (6 JSON tools × 5 starting files,
     add, remove, add again) byte for byte with backups, and 5 key checks across the two apps; the handshake against
     the real server; snapshots. Still Python's: moving Alfred's entries over at start (`move_from_alfred` is ported
     but not called), the diagnostics section; reduce motion is saved but the Rust panel's animations do not follow
     it yet.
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
