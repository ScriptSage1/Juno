"""Start at sign-in and the folder watcher: the Rust core against juno/shortcut.py and juno/startup.py, and the app run
for real on a scratch folder.

    python rust/parity/startup_parity.py

1. Shortcuts: .lnk files written by Python (plain and odd paths, arguments, icons, show states, descriptions) read by
   Rust (juno-rs shortcut read), and Rust's sign-in shortcut (juno-rs startup enable --folder) read by Python.
2. Sign-in: Rust's Juno.lnk starts juno.exe --startup, hidden, from its folder; each side counts only its own
   shortcut as "on" (Python's starts Python), refresh leaves the other's alone, disable removes either.
3. The app (juno.exe --hidden on a scratch data folder, keyword only): the catch-up run after start indexes the
   tracked folder (and its code); a new file is indexed by one more run once the folder is quiet; changes in a
   dot-folder and to an Office lock file start no run; the code layer picks up a new Python file.

Uses scratch folders only (never the real Startup folder). Exits 1 if anything differs. Build first:
rust\\cargo.cmd build --release."""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from juno import shortcut, startup  # noqa: E402

RELEASE = REPO / 'rust' / 'target' / 'release'
CLI, APP = RELEASE / 'juno-rs.exe', RELEASE / 'juno.exe'


def rust(*args):
    out = subprocess.run([str(CLI), *map(str, args)], capture_output=True, text=True, encoding='utf-8')
    if out.returncode:
        raise RuntimeError(f'juno-rs {args[0]} failed: {out.stderr.strip()}')
    return json.loads(out.stdout)


def shortcuts(scratch, problems):
    folder = scratch / 'links with spaces ü'
    folder.mkdir()
    cases = [
        dict(target=r'C:\Windows\System32\notepad.exe', arguments='', workdir='', icon='', icon_index=0, show=shortcut.SW_SHOWNORMAL,
             description=''),
        dict(target=sys.executable, arguments='-m juno --startup', workdir=str(REPO), icon=str(startup.ICON), icon_index=0,
             show=shortcut.SW_SHOWMINNOACTIVE, description='Juno (starts hidden in the tray)'),
        dict(target=str(APP), arguments='--home "C:\\a folder\\ünïcode" --hidden', workdir=str(folder), icon=str(APP), icon_index=3,
             show=3, description='Ünïcode — and "quotes"'),
    ]
    for number, case in enumerate(cases):
        link = folder / f'case {number}.lnk'
        shortcut.write(link, **case)
        mine, theirs = shortcut.read(link), rust('shortcut', 'read', link)
        if mine != theirs:
            problems.append(f'shortcut {number}: python {mine} rust {theirs}')
    return len(cases)


def sign_in(scratch, problems):
    rust_folder, python_folder = scratch / 'startup-rust', scratch / 'startup-python'
    status = rust('startup', 'enable', '--folder', rust_folder)
    link = rust_folder / startup.NAME
    found = shortcut.read(link)
    expected = {'target': str(APP), 'arguments': '--startup', 'workdir': str(RELEASE), 'icon': str(APP), 'icon_index': 0,
                'show': shortcut.SW_SHOWMINNOACTIVE, 'description': 'Juno (starts hidden in the tray)'}
    if {k: (v.lower() if isinstance(v, str) else v) for k, v in found.items()} != \
            {k: (v.lower() if isinstance(v, str) else v) for k, v in expected.items()}:
        problems.append(f'Rust sign-in shortcut as Python reads it: {found}, expected {expected}')
    checks = {
        'rust says on after enable': status['enabled'] is True,
        'python does not count the Rust shortcut as its own': startup.enabled(rust_folder) is False,
        'python refresh leaves the Rust shortcut alone': startup.refresh(rust_folder) is False and shortcut.read(link) == found,
    }
    startup.enable(python_folder)
    checks['rust does not count the Python shortcut as its own'] = rust('startup', 'status', '--folder', python_folder)['enabled'] is False
    before = shortcut.read(python_folder / startup.NAME)
    checks['rust refresh leaves the Python shortcut alone'] = (rust('startup', 'refresh', '--folder', python_folder)['changed'] is False
                                                              and shortcut.read(python_folder / startup.NAME) == before)
    stale = dict(found, arguments='')
    shortcut.write(link, **stale)
    checks['rust refresh rewrites its own out-of-date shortcut'] = (rust('startup', 'refresh', '--folder', rust_folder)['changed'] is True
                                                                   and shortcut.read(link)['arguments'] == '--startup')
    rust('startup', 'disable', '--folder', python_folder)
    rust('startup', 'disable', '--folder', rust_folder)
    checks['disable removes either'] = not (python_folder / startup.NAME).exists() and not link.exists()
    problems += [f'sign-in: {name}' for name, ok in checks.items() if not ok]
    return {name: ok for name, ok in checks.items()}


def runs(home):
    log = home / 'logs' / 'juno-app.log'
    if not log.exists():
        return []
    out = []
    for line in log.read_text(encoding='utf-8').splitlines():
        _, _, rest = line.partition(' Indexed: ')
        out.append(json.loads(rest) if rest else {'failed': line})
    return out


def wait_for(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.25)
    return condition()


def app(scratch, problems):
    home, folder = scratch / 'home', scratch / 'tracked'
    home.mkdir()
    (folder / 'notes').mkdir(parents=True)
    (folder / 'notes' / 'first.md').write_text('# First\nThe quarterly budget review.\n', encoding='utf-8')
    (folder / 'tool.py').write_text('def first_tool():\n    return 1\n', encoding='utf-8')
    (home / 'settings.json').write_text(json.dumps({'tracked_folders': [str(folder)], 'embed_enabled': False, 'auto_index': True,
                                                    'code_search': True, 'ocr_enabled': False, 'picture_search': False,
                                                    'setup_done': True, 'index_on_battery': True}), encoding='utf-8')
    process = subprocess.Popen([str(APP), '--home', str(home), '--hidden'])
    report = {}
    try:
        report['catch-up run'] = wait_for(lambda: len(runs(home)) >= 1, 60)
        time.sleep(3)  # nothing else should follow
        first = runs(home)
        # tool.py is code: the file index has it by name only (unsupported), the code index reads it
        report['one run at start'] = len(first) == 1 and first[0].get('indexed') == 1 and first[0].get('code_files') == 1
        (folder / 'notes' / 'second.md').write_text('# Second\nMinutes of the hiking club.\n', encoding='utf-8')
        report['a new file is indexed'] = wait_for(lambda: len(runs(home)) >= 2, 30) and runs(home)[1].get('indexed') == 1
        time.sleep(3)
        report['one run for it'] = len(runs(home)) == 2
        (folder / '.git').mkdir()
        (folder / '.git' / 'index').write_text('x', encoding='utf-8')
        (folder / 'notes' / '~$draft.docx').write_text('x', encoding='utf-8')
        time.sleep(5)
        report['no run for a dot-folder or a lock file'] = len(runs(home)) == 2
        (folder / 'more.py').write_text('def second_tool():\n    return first_tool()\n', encoding='utf-8')
        report['new code is indexed'] = wait_for(lambda: len(runs(home)) >= 3, 30) and runs(home)[2].get('code_files') == 2
        con = sqlite3.connect(home / 'index.sqlite')
        files = {Path(p).name for (p,) in con.execute('SELECT path FROM files')}
        con.close()
        report['all files are in the index'] = files == {'first.md', 'second.md', 'tool.py', 'more.py'}
        con = sqlite3.connect(home / 'code.sqlite')
        symbols = {s for (s,) in con.execute("SELECT symbol FROM chunks WHERE kind='function'")}
        con.close()
        report['code index has both functions'] = symbols == {'first_tool', 'second_tool'}
    finally:
        process.terminate()
        process.wait(10)
    problems += [f'app: {name}' for name, ok in report.items() if not ok]
    if not all(report.values()):
        problems.append(f'app runs: {runs(home)}')
    return report


def main():
    for exe in (CLI, APP):
        if not exe.exists():
            sys.exit(f'{exe} not found: run rust\\cargo.cmd build --release')
    scratch = Path(tempfile.mkdtemp(prefix='juno-startup-parity-'))
    problems, report = [], {}
    try:
        report['shortcuts compared'] = shortcuts(scratch, problems)
        report['sign-in'] = sign_in(scratch, problems)
        report['app'] = app(scratch, problems)
        report['problems'] = len(problems)
        print(json.dumps(report, indent=1))
        for line in problems:
            print(' -', line[:1500])
        sys.exit(1 if problems else 0)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
