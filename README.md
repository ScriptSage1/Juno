<p align="center">
  <img src="docs/juno-logo.png" width="120" alt="Juno logo">
</p>

<h1 align="center">Juno</h1>

<p align="center">
  Spotlight-style search for <b>Windows and macOS</b> that finds your files by what is <b>in</b> them.<br>
  Press <b>Ctrl+Alt+L</b> on Windows or <b>⌥Space</b> on a Mac. Everything is indexed and searched on your computer.
</p>

<p align="center">
  <a href="https://github.com/ScriptSage1/Juno/releases/latest"><b>Download for Windows</b></a> ·
  <a href="https://github.com/ScriptSage1/Juno/releases/latest"><b>Download for macOS (.dmg)</b></a> ·
  <a href="#install-on-a-mac">Mac install guide</a>
</p>

<p align="center">
  <a href="docs/ring_compare.mp4"><img src="docs/ring_compare.gif" width="880" alt="Searching 'ring counter': Windows search offers only web results, Juno finds the photo of the whiteboard by the text in it"></a>
</p>

<p align="center"><sub>Real recordings on the same PC. The whiteboard photo is saved as IMG_20261014_1612.jpg: Windows search offers only web results for "ring counter"; Juno reads the text inside the photo.</sub></p>

## What it does

- **Keyword and meaning together.** `banker's algorithm` finds the slide; `kid on a bench in autumn` finds the photo.
- **Reads inside files.** Word, PowerPoint, Excel, PDF (scans included, through OCR), text, photos and video frames.
- **Cites where.** Results point to the page, slide, sheet rows or video timestamp, and Enter opens it there when the app can.
- **Says when it doesn't know.** Weak matches stay hidden behind "Show N weaker matches".
- **Ask Juno.** Answers from your documents, with citations, using a model on this PC or your Claude / ChatGPT plan.
- **Works with AI tools.** Claude Code, Codex and other MCP clients can search your files through Juno, and the code
  in your folders too: by what it does, by name, and by what calls it.

## Benchmark: Claude with and without Juno

Claude Sonnet 5.5 answered 109 questions about 1,080 synthetic personal, work and college files, once using
Juno's MCP tools and once using Claude Code's own Glob, Grep, Read and shell.

<p align="center"><img src="docs/bench-accuracy.png" width="880" alt="Questions answered correctly: 97% with Juno, 91% on its own"></p>
<p align="center"><img src="docs/bench-tokens.png" width="880" alt="Tokens per question: 20k with Juno, 58k on its own"></p>
<p align="center"><img src="docs/bench-question-types.png" width="880" alt="Question types where the two differed"></p>

## Downloads

Every build is on the [Releases page](https://github.com/ScriptSage1/Juno/releases/latest), under **Assets**.
The installers are too large for the repository itself, so they live there rather than in a folder of the code.

| Platform | File | Use it for |
| --- | --- | --- |
| Windows 10/11 (64-bit) | `Juno-<version>-win64.zip` | Unzip and run `Juno.exe`. |
| macOS 12+ (Apple Silicon and Intel) | `Juno-<version>-macos-universal.dmg` | Open it and drag Juno to Applications. |
| macOS 12+ (Apple Silicon and Intel) | `Juno-<version>-macos-universal.zip` | Used by the one-line installer, `install.sh`. |

### Install on a Mac with one command

Open **Terminal** (⌘Space, type `Terminal`, press Return), paste **one** of these lines and press Return. Each one
installs `Juno.app` in Applications, removes the macOS quarantine flag (so there is no "Juno can't be opened" warning)
and opens Juno. Run the same line again later to update.

**Download and install the latest release (nothing else needed):**

```bash
curl -fsSL https://raw.githubusercontent.com/ScriptSage1/Juno/main/install.sh | bash
```

**Clone the repository and install from it:**

```bash
git clone https://github.com/ScriptSage1/Juno.git && cd Juno && bash install.sh
```

**Downloaded the `.dmg`? Install it with one command.** Download `Juno-<version>-macos-universal.dmg` from
[Releases](https://github.com/ScriptSage1/Juno/releases/latest) (it lands in your Downloads folder), don't open it, and
run this. It takes the newest Juno `.dmg` in Downloads, quits a running Juno, copies `Juno.app` into Applications,
removes the quarantine and opens it. It needs nothing else, not even an internet connection:

```bash
DMG=$(ls -t ~/Downloads/Juno-*-macos-universal.dmg | head -n 1) && xattr -c "$DMG" && M=$(mktemp -d) && hdiutil attach "$DMG" -nobrowse -readonly -mountpoint "$M" >/dev/null && { pkill -f /Applications/Juno.app/Contents/; rm -rf /Applications/Juno.app; ditto "$M/Juno.app" /Applications/Juno.app; } && hdiutil detach "$M" >/dev/null && xattr -cr /Applications/Juno.app && open /Applications/Juno.app
```

Don't start Juno from the mounted disk image: the image is read-only, so its quarantine can't be removed and macOS
keeps saying Apple "could not verify" Juno. Install it into Applications as above.

**Already dragged Juno to Applications and macOS says it "can't be opened"?** Remove the quarantine and open it:

```bash
xattr -cr /Applications/Juno.app && open /Applications/Juno.app
```

More detail is in [Install on a Mac](#install-on-a-mac).

### Where things are in this repository

| Path | What it is |
| --- | --- |
| `juno/` | The app, shared by Windows and macOS. `juno/mac_glass.py` (see-through panel) and `juno/macdialog.py` (native dialogs) are Mac only. |
| `install.sh` | Mac installer and updater: downloads the newest `.zip` from Releases, or installs a `.dmg`/`.zip` you pass it. |
| `packaging/build-mac.sh` | Builds `Juno.app` on a Mac and makes the `.dmg` and `.zip`. |
| `packaging/build.cmd` | Builds the Windows folder and zip. |
| `.github/workflows/release-mac.yml` | Builds the Mac `.dmg` and `.zip` on GitHub and attaches them to the release when a `v*` tag is pushed. |
| `tests/` | Unit tests (`tests/test_hotkey.py` covers the Mac shortcuts). |

## Install on Windows

The quickest way: download `Juno-<version>-win64.zip` from [Releases](https://github.com/ScriptSage1/Juno/releases),
unzip it and run `Juno.exe`. It needs no Python, and search by meaning works straight away (the engine and search
model come in the zip).

From source:

1. Install Python 3.11 or newer.
2. Double-click `Setup-Juno.cmd`. It creates `.venv`, installs the requirements, adds Juno to the Start menu and starts it.
3. In the first-run setup, leave **Download the search model (once)** on. Juno downloads what search by meaning needs
   (about 340 MB): the pinned [llama.cpp](https://github.com/ggml-org/llama.cpp) engine and the EmbeddingGemma 2 search
   model, each checked by SHA-256. Search by name and text works while it downloads. The same downloads, and the optional
   picture model (about 1 GB), are in Settings → Advanced → Model files. Juno starts and stops the engine itself.

To use your own llama.cpp build, set `JUNO_LLAMA_DIR` to its folder.

No administrator rights needed. Juno starts hidden in the tray when you sign in (turn this off in Settings).
A folder build that needs no Python is made with `packaging\build.cmd` (see `packaging\README.md`).

## Install on a Mac

One app, `Juno.app`, runs on Apple Silicon and Intel Macs (macOS 12 or newer). It is unsigned (no Apple Developer
account), so it is ad-hoc signed only, and macOS needs a nudge the first time.

**Install or update (recommended).** Run this in Terminal. Run it again later to update to the newest release:

```
curl -fsSL https://raw.githubusercontent.com/ScriptSage1/Juno/main/install.sh | bash
```

Files downloaded with curl are not quarantined, so Gatekeeper stays quiet. The script puts `Juno.app` in
`/Applications` (or `~/Applications`), closes a running Juno, replaces it, and opens it. `JUNO_VERSION=1.2.3` installs a
specific release.

**From a clone.** `git clone https://github.com/ScriptSage1/Juno.git && cd Juno && bash install.sh` does the same
from a copy of the repository.

**From a file you already have.** To install or update from a `.dmg` or `.zip` (a path or a URL), for example one
shared by a teammate, pass it to the script. It does the same steps and clears the quarantine flag:

```bash
curl -fsSL https://raw.githubusercontent.com/ScriptSage1/Juno/main/install.sh | bash -s -- ~/Downloads/Juno-1.2.3-macos-universal.dmg
```

(From a clone: `bash install.sh ~/Downloads/Juno-1.2.3-macos-universal.dmg`.)

**Or by hand.** Download `Juno-<version>-macos-universal.dmg` (or `.zip`) from [Releases](https://github.com/ScriptSage1/Juno/releases)
and drag Juno to Applications. A browser download is quarantined, so the first launch says Juno "can't be opened":

- right-click Juno.app → **Open** → **Open**, or
- in Terminal, remove the quarantine and open it in one go: `xattr -cr /Applications/Juno.app && open /Applications/Juno.app`. (On macOS 15 and newer, if right-click → Open shows no
  Open button, use System Settings → Privacy & Security → **Open Anyway**.)

Juno lives in the menu bar. **⌥Space** (Option and Space) opens it. It needs no permission, and macOS leaves it free. ⌘Space is Spotlight's; to use it
for Juno, switch Spotlight's shortcut off first (System Settings → Keyboard → Keyboard Shortcuts → Spotlight), then set
it in Juno's Settings. ⌘⌥Space also works once Finder's "Show Finder search window" shortcut is off. ⌘fn can be typed as
`"hotkey": "Ctrl+Fn"` in `settings.json`; it needs the Input Monitoring permission (System Settings → Privacy & Security),
and macOS may require granting it again after each update. If the shortcut is taken, Juno falls back to ⌘⌥Space, then
⌘⌥⇧Space, then ⌘⌥J. Settings, the index and the log are in
`~/Library/Application Support/Juno`. To remove Juno, quit it from the menu bar and delete `Juno.app` and that folder.

Setup offers the picture search model (about 1 GB, recommended) next to the search model, so photos can be found by
describing them. On a Mac the see-through panel uses the system blur (Settings → General → See-through panel), and the
Automatic theme follows macOS Light or Dark.

**Memory.** On a Mac Juno plans to stay within 25% of the installed memory (it normally uses about 1 GB). When that
budget is small it drops the picture search first, then shortens the answer model's context, and it declines to load the
answer model if even that does not fit. Change the share with `"memory_limit_percent"` in `settings.json`.

**Cut a release.** Push a tag named `v<major>.<minor>.<patch>`:

```
git tag v1.2.3 && git push origin v1.2.3
```

[.github/workflows/release-mac.yml](.github/workflows/release-mac.yml) builds Apple Silicon and Intel on GitHub's Mac
runners, joins them into one universal `Juno.app`, ad-hoc signs it (`codesign --force --deep -s -`), and attaches
`Juno-1.2.3-macos-universal.dmg` and `.zip` to the release. The version comes from the tag (it replaces `__version__` for
the build only). To build on a Mac yourself, run `packaging/build-mac.sh build` on an Apple Silicon Mac and on an Intel
Mac, put both `build/mac/dist-*` folders on one of them, then run `packaging/build-mac.sh assemble <version>`. A build
with only one CPU runs on that kind of Mac only.

## Use

- **Track folders:** Settings (Ctrl+4) → Tracked folders → Track folder…. New, changed and deleted files are picked up automatically.
  For privacy Juno won't track whole drives, your user folder, Windows, Program Files or AppData, and it skips hidden files and anything that looks like keys or passwords.
- **Search:** type, then Enter to open. Alt+1…Alt+7 filter by kind, Alt+D by date. Esc hides the panel.
- **Ask:** Ctrl+2 or Tab. Pick the model at the top right: on this PC, Claude (Pro/Max), ChatGPT (Plus/Pro), an API key, or any OpenAI-compatible server.
  With a cloud model only your question and the passages found for it are sent, after you allow it once per provider.
- **Shortcut:** Ctrl+Alt+L, falling back to Ctrl+Alt+K or Ctrl+Alt+A if taken. Change it in Settings.
- **On a Mac** the same keys use ⌘ for Ctrl and ⌥ for Alt (Settings is ⌘4, Ask is ⌘2), the shortcut is ⌥Space, and Juno sits in the menu bar instead of the tray.

## Connect AI tools (MCP)

Open **Settings → AI tools** and click **Connect** next to your tool. Juno finds Claude Code, Codex, Claude Desktop,
Cursor, VS Code / VS Code Insiders (Copilot), Windsurf and Gemini CLI, and adds itself through the tool's own `mcp add`
command or its MCP settings file (only Juno's entry is changed, the original file is kept as `*.before-juno`, and a
file with comments is left alone). It then starts the server exactly as the tool will and checks that it answers.
Restart the tool if it is open. For any other MCP tool, **Copy** gives the entry to paste:

```json
{ "mcpServers": { "juno": {
  "command": "C:\\path\\to\\Juno\\.venv\\Scripts\\pythonw.exe",
  "args": ["-m", "juno", "--mcp"],
  "env": { "PYTHONPATH": "C:\\path\\to\\Juno" } } } }
```

Read-only tools, for tracked folders only: `search_files` and `read_passage` for your files, and `search_code` for the
code in them (Python, JavaScript, TypeScript, Go, Rust, Java, C, C++, C# and more). `search_code` combines search by meaning,
keywords and symbol names, and gives each match with its file, line range, snippet, and its callers and callees (Python).
It is on by default; turn it off under Settings → Search → Search code. Juno asks before a tool's first search, and logs
every call to `mcp_calls.jsonl`.

## Command line

```
python -m juno --track "C:\Users\me\Documents\Reports"
python -m juno --search "budget approved"
python -m juno --status
```

## Development

```
.venv\Scripts\python -m unittest discover -s tests -v
```

Data, settings, index and logs live in `%LOCALAPPDATA%\Juno` (override with `JUNO_HOME`).
Search is SQLite FTS5 (BM25) plus EmbeddingGemma 2 vectors, merged by reciprocal-rank fusion; `juno/rag.py` describes how answers are built.
