<p align="center">
  <img src="docs/readme/banner.svg" width="880" alt="Juno, in pixel art: the Juno logo next to a search bar that types 'ring counter' and finds IMG_20261014_1612.JPG by the text in the photo">
</p>

<p align="center">
  Spotlight-style search for <b>Windows and macOS</b> that finds your files by what is <b>in</b> them.<br>
  Press <kbd>Ctrl</kbd>+<kbd>Alt</kbd>+<kbd>L</kbd> on Windows or <kbd>⌥</kbd>+<kbd>Space</kbd> on a Mac. Everything is indexed and searched on your computer.
</p>

<p align="center">
  <a href="https://github.com/ScriptSage1/Juno/releases/latest"><img src="https://img.shields.io/github/v/release/ScriptSage1/Juno?style=flat-square&label=release&color=ff7a59&labelColor=2b1638" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/Windows-10%20%7C%2011-ff7a59?style=flat-square&labelColor=2b1638" alt="Windows 10 and 11">
  <img src="https://img.shields.io/badge/macOS-12%2B-ff7a59?style=flat-square&labelColor=2b1638" alt="macOS 12 or newer">
  <img src="https://img.shields.io/badge/Windows_app-Rust-ffb38a?style=flat-square&labelColor=2b1638" alt="The Windows app is written in Rust">
  <img src="https://img.shields.io/badge/MCP-ready-ffb38a?style=flat-square&labelColor=2b1638" alt="Works with MCP clients">
</p>

<p align="center">
  <a href="https://github.com/ScriptSage1/Juno/releases/latest"><img src="https://img.shields.io/badge/Download_for-Windows-ff7a59?style=for-the-badge&labelColor=2b1638" alt="Download for Windows"></a>
  <a href="https://github.com/ScriptSage1/Juno/releases/latest"><img src="https://img.shields.io/badge/Download_for-macOS_(.dmg)-ff7a59?style=for-the-badge&labelColor=2b1638" alt="Download for macOS (.dmg)"></a>
  <a href="#install-on-a-mac"><img src="https://img.shields.io/badge/Mac-install_guide-ffb38a?style=for-the-badge&labelColor=2b1638" alt="Mac install guide"></a>
</p>

<p align="center">
  <a href="docs/ring_compare.mp4"><img src="docs/ring_compare.gif" width="880" alt="Searching 'ring counter': Windows search offers only web results, Juno finds the photo of the whiteboard by the text in it"></a>
</p>

<p align="center"><sub>Real recordings on the same PC. The whiteboard photo is saved as IMG_20261014_1612.jpg: Windows search offers only web results for "ring counter"; Juno reads the text inside the photo.</sub></p>

<p align="center"><img src="docs/readme/divider.svg" width="880" alt=""></p>

<details>
<summary><b>Contents</b></summary>

- [What it does](#what-it-does)
- [Benchmark: Claude with and without Juno](#benchmark-claude-with-and-without-juno)
- [Downloads](#downloads)
- [Install on Windows](#install-on-windows)
- [Install on a Mac](#install-on-a-mac)
- [Use](#use)
- [Connect AI tools (MCP)](#connect-ai-tools-mcp)
- [Command line](#command-line)
- [Development](#development)

</details>

## What it does

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/readme/icon-search.svg" width="40" align="left" alt="">
      <b>Keyword and meaning together.</b><br>
      <code>banker's algorithm</code> finds the slide; <code>kid on a bench in autumn</code> finds the photo.
    </td>
    <td width="50%" valign="top">
      <img src="docs/readme/icon-file.svg" width="40" align="left" alt="">
      <b>Reads inside files.</b><br>
      Word, PowerPoint, Excel, PDF (scans included, through OCR), text, photos and video frames.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/readme/icon-pin.svg" width="40" align="left" alt="">
      <b>Cites where.</b><br>
      Results point to the page, slide, sheet rows or video timestamp, and <kbd>Enter</kbd> opens it there when the app can.
    </td>
    <td valign="top">
      <img src="docs/readme/icon-question.svg" width="40" align="left" alt="">
      <b>Says when it doesn't know.</b><br>
      Weak matches stay hidden behind "Show N weaker matches".
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/readme/icon-chat.svg" width="40" align="left" alt="">
      <b>Ask Juno.</b><br>
      Answers from your documents, with citations, using a model on this PC or your Claude / ChatGPT plan.
    </td>
    <td valign="top">
      <img src="docs/readme/icon-plug.svg" width="40" align="left" alt="">
      <b>Works with AI tools.</b><br>
      Claude Code, Codex and other MCP clients can search your files through Juno, and the code in your folders too:
      by what it does, by name, and by what calls it.
    </td>
  </tr>
</table>

## Benchmark: Claude with and without Juno

Claude Sonnet 5.5 answered 109 questions about 1,080 synthetic personal, work and college files, once using
Juno's MCP tools and once using Claude Code's own Glob, Grep, Read and shell.

| | With Juno | On its own |
| --- | :---: | :---: |
| Questions answered correctly | **97%** | 91% |
| Tokens per question | **20k** | 58k |

<p align="center"><img src="docs/bench-accuracy.png" width="880" alt="Questions answered correctly: 97% with Juno, 91% on its own"></p>
<p align="center"><img src="docs/bench-tokens.png" width="880" alt="Tokens per question: 20k with Juno, 58k on its own"></p>
<p align="center"><img src="docs/bench-question-types.png" width="880" alt="Question types where the two differed"></p>

<p align="center"><img src="docs/readme/divider.svg" width="880" alt=""></p>

## Downloads

Every build is on the [Releases page](https://github.com/ScriptSage1/Juno/releases/latest), under **Assets**.
The installers are too large for the repository itself, so they live there rather than in a folder of the code.

| Platform | File | Use it for |
| --- | --- | --- |
| 🪟 Windows 10/11 (64-bit) | `Juno-<version>-win64.zip` | Unzip and run `Juno.exe` (about 90 MB). |
| 🍎 macOS 12+ (Apple Silicon and Intel) | `Juno-<version>-macos-universal.dmg` | Open it and drag Juno to Applications. |
| 🍎 macOS 12+ (Apple Silicon and Intel) | `Juno-<version>-macos-universal.zip` | Used by the one-line installer, `install.sh`. |

## Install on Windows

Download `Juno-<version>-win64.zip` from [Releases](https://github.com/ScriptSage1/Juno/releases), unzip it somewhere it
can stay (for example `%LOCALAPPDATA%\Programs\Juno`) and run `Juno.exe`. It needs no Python and no installer: the zip
holds the app, the [llama.cpp](https://github.com/ggml-org/llama.cpp) engine and the models that read text in pictures.
Juno adds itself to the Start menu the first time it starts.

> [!WARNING]
> **Windows may stop Juno the first time: "Windows protected your PC".** Juno isn't code-signed yet (a certificate costs
> money every year), and Microsoft Defender SmartScreen warns about any new app it doesn't recognize. The message means
> "unknown publisher"; it doesn't mean a virus was found. Click **More info**, then **Run anyway**:

<p align="center">
  <img src="docs/media/windows-warning-1.svg" width="400" alt="Illustration of the Windows message, with More info highlighted: click it first">
  <img src="docs/media/windows-warning-2.svg" width="400" alt="Illustration of the same message after More info, with Run anyway highlighted: click it next">
</p>

On 18 December 2026, VirusTotal ran the Juno 0.2.2 zip through 66 virus scanners, Microsoft's included. None flagged it:
[full report](https://www.virustotal.com/gui/file/f1d56c698a4452db44c55d79bee53ba38f842d4ebd32d1cb62d5f7f483a0eb49).

<p align="center">
  <a href="https://www.virustotal.com/gui/file/f1d56c698a4452db44c55d79bee53ba38f842d4ebd32d1cb62d5f7f483a0eb49"><img src="docs/media/virustotal-0.2.2.png" width="640" alt="VirusTotal report for the Juno 0.2.2 zip: 0 of 66, no security vendors flagged this file as malicious"></a>
</p>

Download Juno only from [Releases](https://github.com/ScriptSage1/Juno/releases), and check the zip against the SHA-256
in its release notes: `Get-FileHash .\Juno-<version>-win64.zip` in PowerShell. Leave your antivirus on: if it names a
specific threat, don't run the file and [open an issue](https://github.com/ScriptSage1/Juno/issues). With Smart App
Control turned on there is no **Run anyway**, so Juno can't run on that PC until it is signed.

First-run setup asks which folders to search and offers two downloads, each checked by SHA-256: the search model
(about 300 MB, for search by meaning) and the picture search model (about 1 GB, recommended, to find photos by what they
show). Search by name and text works while they download, and both are also in Settings → Advanced → Model files.

To remove Juno, run `Uninstall-Juno.cmd` in its folder. It asks before deleting your settings, index and saved keys, and
never touches the files Juno searched.

<details>
<summary><b>Coming from Juno 0.1.0</b></summary>

0.1.0 was the Python app. 0.2.0 is the same app rewritten in Rust: it starts in a fraction of a second, uses less
memory, and keeps your settings, search index and chats (they stay in `%LOCALAPPDATA%\Juno`). Quit the old Juno from its
tray icon, delete its folder, and run the new `Juno.exe`. Two things to do once:

- The 0.1.0 zip had the search model inside it. Download it again in Settings → Search (or Advanced → Model files).
- If you connected AI tools, open Settings → AI tools and click **Update** next to each one.

</details>

<details>
<summary><b>Build it yourself</b></summary>

The Windows app is in `rust/` (see `docs/RUST_REWRITE.md`). Build it with `rust\cargo.cmd build --release` (it sets up
the Visual Studio tools that MuPDF's C code needs), then make the release folder and zip:

```
python packaging\build-windows.py --llama <llama.cpp b12318 Vulkan folder> --ocr <folder with the OCR models>
```

The Python app in `juno/` still runs on Windows from source (`Setup-Juno.cmd`, Python 3.11 or newer), and it is
what the Mac build packages.

</details>

No administrator rights needed. Juno starts hidden in the tray when you sign in (turn this off in Settings).

## Install on a Mac

One app, `Juno.app`, runs on Apple Silicon and Intel Macs (macOS 12 or newer). It is unsigned (no Apple Developer
account), so it is ad-hoc signed only, and macOS needs a nudge the first time.

### One command (recommended)

Open **Terminal** (<kbd>⌘</kbd>+<kbd>Space</kbd>, type `Terminal`, press Return), paste **one** of these lines and press
Return. Each one installs `Juno.app` in Applications, removes the macOS quarantine flag (so there is no "Juno can't be
opened" warning) and opens Juno. Run the same line again later to update.

**Download and install the latest release (nothing else needed):**

```bash
curl -fsSL https://raw.githubusercontent.com/ScriptSage1/Juno/main/install.sh | bash
```

Files downloaded with curl are not quarantined, so Gatekeeper stays quiet. The script puts `Juno.app` in
`/Applications` (or `~/Applications`), closes a running Juno, replaces it, and opens it. `JUNO_VERSION=1.2.3` installs a
specific release.

**Clone the repository and install from it:**

```bash
git clone https://github.com/ScriptSage1/Juno.git && cd Juno && bash install.sh
```

**From a file you already have.** To install or update from a `.dmg` or `.zip` (a path or a URL), for example one
shared by a teammate, pass it to the script. It does the same steps and clears the quarantine flag:

```bash
curl -fsSL https://raw.githubusercontent.com/ScriptSage1/Juno/main/install.sh | bash -s -- ~/Downloads/Juno-1.2.3-macos-universal.dmg
```

(From a clone: `bash install.sh ~/Downloads/Juno-1.2.3-macos-universal.dmg`.)

**Downloaded the `.dmg`? Install it with one command.** Download `Juno-<version>-macos-universal.dmg` from
[Releases](https://github.com/ScriptSage1/Juno/releases/latest) (it lands in your Downloads folder), don't open it, and
run this. It takes the newest Juno `.dmg` in Downloads, quits a running Juno, copies `Juno.app` into Applications,
removes the quarantine and opens it. It needs nothing else, not even an internet connection:

```bash
DMG=$(ls -t ~/Downloads/Juno-*-macos-universal.dmg | head -n 1) && xattr -c "$DMG" && M=$(mktemp -d) && hdiutil attach "$DMG" -nobrowse -readonly -mountpoint "$M" >/dev/null && { pkill -f /Applications/Juno.app/Contents/; rm -rf /Applications/Juno.app; ditto "$M/Juno.app" /Applications/Juno.app; } && hdiutil detach "$M" >/dev/null && xattr -cr /Applications/Juno.app && open /Applications/Juno.app
```

> [!WARNING]
> Don't start Juno from the mounted disk image: the image is read-only, so its quarantine can't be removed and macOS
> keeps saying Apple "could not verify" Juno. Install it into Applications as above.

### By hand

Download `Juno-<version>-macos-universal.dmg` (or `.zip`) from [Releases](https://github.com/ScriptSage1/Juno/releases)
and drag Juno to Applications. A browser download is quarantined, so the first launch says Juno "can't be opened":

- right-click Juno.app → **Open** → **Open**, or
- in Terminal, remove the quarantine and open it in one go:

  ```bash
  xattr -cr /Applications/Juno.app && open /Applications/Juno.app
  ```

> [!TIP]
> On macOS 15 and newer, if right-click → Open shows no Open button, use System Settings → Privacy & Security →
> **Open Anyway**.

### On a Mac

Juno lives in the menu bar. <kbd>⌥</kbd>+<kbd>Space</kbd> (Option and Space) opens it. It needs no permission, and
macOS leaves it free. Settings, the index and the log are in `~/Library/Application Support/Juno`. To remove Juno, quit
it from the menu bar and delete `Juno.app` and that folder.

Setup offers the picture search model (about 1 GB, recommended) next to the search model, so photos can be found by
describing them. On a Mac the Automatic theme follows macOS Light or Dark.

<details>
<summary><b>Other shortcuts on a Mac</b></summary>

<kbd>⌘</kbd>+<kbd>Space</kbd> is Spotlight's; to use it for Juno, switch Spotlight's shortcut off first (System
Settings → Keyboard → Keyboard Shortcuts → Spotlight), then set it in Juno's Settings. <kbd>⌘</kbd>+<kbd>⌥</kbd>+<kbd>Space</kbd>
also works once Finder's "Show Finder search window" shortcut is off. <kbd>⌘</kbd>+<kbd>fn</kbd> can be typed as
`"hotkey": "Ctrl+Fn"` in `settings.json`; it needs the Input Monitoring permission (System Settings → Privacy &
Security), and macOS may require granting it again after each update.

If the shortcut is taken, Juno falls back to <kbd>⌘</kbd>+<kbd>⌥</kbd>+<kbd>Space</kbd>, then
<kbd>⌘</kbd>+<kbd>⌥</kbd>+<kbd>⇧</kbd>+<kbd>Space</kbd>, then <kbd>⌘</kbd>+<kbd>⌥</kbd>+<kbd>J</kbd>.

</details>

<details>
<summary><b>Memory use on a Mac</b></summary>

On a Mac Juno plans to stay within 25% of the installed memory (it normally uses about 1 GB). When that budget is small
it drops the picture search first, then shortens the answer model's context, and it declines to load the answer model
if even that does not fit. Change the share with `"memory_limit_percent"` in `settings.json`.

</details>

<p align="center"><img src="docs/readme/divider.svg" width="880" alt=""></p>

## Use

- **Track folders:** Settings → Folders → Add a folder… (on a Mac: Settings → Tracked folders → Track folder…). New,
  changed and deleted files are picked up automatically.
  For privacy Juno won't track whole drives, your user folder, Windows, Program Files or AppData, and it skips hidden
  files and anything that looks like keys or passwords.
- **Search:** type, then Enter to open.
- **Ask:** pick the model at the top right: on this PC, Claude (Pro/Max), ChatGPT (Plus/Pro), an API key, or any
  OpenAI-compatible server. With a cloud model only your question and the passages found for it are sent, after you
  allow it once per provider.

| | Windows | macOS |
| --- | --- | --- |
| Open Juno | <kbd>Ctrl</kbd>+<kbd>Alt</kbd>+<kbd>L</kbd> | <kbd>⌥</kbd>+<kbd>Space</kbd> |
| Open the selected result | <kbd>Enter</kbd> | <kbd>Enter</kbd> |
| Show it in its folder | <kbd>Ctrl</kbd>+<kbd>Enter</kbd> | |
| Filter by kind | not yet in the Rust app | <kbd>⌥</kbd>+<kbd>1</kbd> … <kbd>⌥</kbd>+<kbd>7</kbd> |
| Filter by date | not yet in the Rust app | <kbd>⌥</kbd>+<kbd>D</kbd> |
| Ask | <kbd>Tab</kbd>, or the **Ask Juno** button in the search bar | <kbd>⌘</kbd>+<kbd>2</kbd> or <kbd>Tab</kbd> |
| New chat, chat history | <kbd>Ctrl</kbd>+<kbd>N</kbd>, <kbd>Ctrl</kbd>+<kbd>H</kbd> | |
| Settings | <kbd>Ctrl</kbd>+<kbd>,</kbd> | <kbd>⌘</kbd>+<kbd>4</kbd> |
| Hide the panel | <kbd>Esc</kbd> | <kbd>Esc</kbd> |

On Windows, change the shortcut in Settings → General (or in setup). On a Mac the same keys use <kbd>⌘</kbd> for
<kbd>Ctrl</kbd> and <kbd>⌥</kbd> for <kbd>Alt</kbd>, and Juno sits in the menu bar instead of the tray.

## Connect AI tools (MCP)

Open **Settings → AI tools** and click **Connect** next to your tool. Juno finds Claude Code, Codex, Claude Desktop,
Cursor, VS Code / VS Code Insiders (Copilot), Windsurf and Gemini CLI, and adds itself through the tool's own `mcp add`
command or its MCP settings file (only Juno's entry is changed, the original file is kept as `*.before-juno`, and a
file with comments is left alone). It then starts the server exactly as the tool will and checks that it answers.
Restart the tool if it is open. For any other MCP tool, **Copy** gives the entry to paste:

```json
{ "mcpServers": { "juno": {
  "command": "C:\\Users\\you\\AppData\\Local\\Programs\\Juno\\Juno.exe",
  "args": ["--mcp"],
  "env": {} } } }
```

Read-only tools, for tracked folders only:

| Tool | What it does |
| --- | --- |
| `search_files` | Searches your tracked files by keyword and by meaning, and returns passages with where in the file they are. |
| `read_passage` | Reads the indexed text of one file, starting at the passage a search found. |
| `search_code` | Searches the code in them (Python, JavaScript, TypeScript, Go, Rust, Java, C, C++, C# and more), combining search by meaning, keywords and symbol names. Each match comes with its file, line range, snippet, and its callers and callees (Python). |

`search_code` is on by default; turn it off under Settings → Search → Search code. Juno asks before a tool's first
search, and logs every call to `mcp_calls.jsonl`.

## Command line

From a source checkout, the Python app:

```
python -m juno --track "C:\Users\me\Documents\Reports"
python -m juno --search "budget approved"
python -m juno --status
```

The Rust build has `juno-rs` for the same work (`juno-rs index`, `juno-rs search "budget approved"`); run it without
arguments for the list.

<p align="center"><img src="docs/readme/divider.svg" width="880" alt=""></p>

## Development

```
rust\cargo.cmd test --release
.venv\Scripts\python -m unittest discover -s tests -v
```

`rust/parity/` holds the scripts that compare the Rust app with the Python one on the same files.

Data, settings, index and logs live in `%LOCALAPPDATA%\Juno` (override with `JUNO_HOME`).
Search is SQLite FTS5 (BM25) plus EmbeddingGemma 2 vectors, merged by reciprocal-rank fusion; `juno/rag.py` describes how answers are built.

### Where things are in this repository

| Path | What it is |
| --- | --- |
| `rust/` | The Windows app in Rust: `juno-core` (indexing, search, answers, the MCP server), `juno-app` (the panel, in Slint) and `juno-cli` (`juno-rs`). |
| `juno/` | The Python app: what the Mac build packages, and the reference the Rust app is checked against. `juno/macos.py` (system settings) and `juno/macdialog.py` (native dialogs) are Mac only. |
| `install.sh` | Mac installer and updater: downloads the newest `.zip` from Releases, or installs a `.dmg`/`.zip` you pass it. |
| `packaging/build-mac.sh` | Builds `Juno.app` on a Mac and makes the `.dmg` and `.zip`. |
| `packaging/build-windows.py` | Makes the Windows release folder and zip from the Rust build. |
| `packaging/build.cmd` | Builds the Python app's Windows folder (before 0.2.0). |
| `.github/workflows/release-mac.yml` | Builds the Mac `.dmg` and `.zip` on GitHub and attaches them to the release when a `v*` tag is pushed. |
| `tests/` | Unit tests (`tests/test_hotkey.py` covers the Mac shortcuts). |
| `docs/` | The project site, plus the README's images (`docs/readme/` holds the pixel-art banner, icons and dividers). |

### Cut a release

Push a tag named `v<major>.<minor>.<patch>`:

```
git tag v1.2.3 && git push origin v1.2.3
```

[.github/workflows/release-mac.yml](.github/workflows/release-mac.yml) builds Apple Silicon and Intel on GitHub's Mac
runners, joins them into one universal `Juno.app`, ad-hoc signs it (`codesign --force --deep -s -`), and attaches
`Juno-1.2.3-macos-universal.dmg` and `.zip` to the release. The version comes from the tag (it replaces `__version__` for
the build only). To build on a Mac yourself, run `packaging/build-mac.sh build` on an Apple Silicon Mac and on an Intel
Mac, put both `build/mac/dist-*` folders on one of them, then run `packaging/build-mac.sh assemble <version>`. A build
with only one CPU runs on that kind of Mac only.

The Windows zip is built on a Windows PC (see [Build it yourself](#install-on-windows)) and attached to the same release:
`gh release upload v1.2.3 dist\Juno-1.2.3-win64.zip`. Set the version in `rust/Cargo.toml` first; the app compares it
with the newest release to say when a newer Juno is out.

<p align="center"><img src="docs/readme/divider.svg" width="880" alt=""></p>

## Contributors

<a href="https://github.com/ScriptSage1/Juno/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=ScriptSage1/Juno" alt="Contributors to Juno">
</a>
