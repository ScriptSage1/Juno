"""AI tools and API keys parity: juno/connect.py and juno/keys.py against juno-core's connect and keys.

    python rust/parity/connect_parity.py

AI tools: in scratch user folders (USERPROFILE, APPDATA, LOCALAPPDATA), each JSON tool's settings file starts the
same way (none, empty, other servers with a byte-order mark and non-ASCII text, an old Juno entry, JSON with comments),
then each app adds Juno's entry and removes it again. Python's server_spec is set to the Rust app's (the program
differs by design), so the files must match byte for byte, the backups too, and both must say the same about each
tool (found, state). Claude Code and Codex change through their own CLIs and are not run here.
Keys: under a scratch Credential Manager service (never Juno's), a key saved by one app is read by the other, a
second key and a replaced key are read back, and deleting removes it for both.
Build first: rust\\cargo.cmd build --release."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rust.parity import index_parity as P  # noqa: E402

JSON_TOOLS = ['claude_desktop', 'cursor', 'vscode', 'vscode_insiders', 'windsurf', 'gemini']
STARTS = {
    'none': None,
    'empty': '',
    'others': '\ufeff' + json.dumps({'theme': 'dark', 'mcpServers': {'other': {'command': 'x.exe', 'args': ['é']}},
                                     'servers': {'other': {'type': 'stdio', 'command': 'y'}}, 'note': 'naïve ☃'}),
    'old': json.dumps({'mcpServers': {'juno': {'command': 'python.exe', 'args': ['-m', 'juno', '--mcp']}},
                       'servers': {'juno': {'command': 'python.exe'}}}, indent=4),
    'comments': '{\n  // a comment\n  "mcpServers": {}\n}\n',
}


def rust(args, env):
    out = subprocess.run([str(P.EXE)] + args, capture_output=True, text=True, encoding='utf-8', env=env)
    if out.returncode:
        return None, out.stderr.strip()
    return json.loads(out.stdout), None


def scratch_env(root):
    env = dict(os.environ, USERPROFILE=str(root / 'home'), HOME=str(root / 'home'), APPDATA=str(root / 'appdata'),
               LOCALAPPDATA=str(root / 'local'), CLAUDE_CONFIG_DIR=str(root / 'claude'), CODEX_HOME=str(root / 'codex'))
    for name in ('JUNO_HOME', 'JUNO_MODELS_DIR', 'JUNO_LLAMA_DIR'):
        env.pop(name, None)
    env['JUNO_HOME'] = str(root / 'juno')
    for key in ('home', 'appdata', 'local', 'claude', 'codex', 'juno'):
        (root / key).mkdir(parents=True, exist_ok=True)
    (root / 'appdata' / 'Claude').mkdir(parents=True)          # Claude Desktop's older folder
    (root / 'home' / '.cursor').mkdir(parents=True)
    (root / 'appdata' / 'Code' / 'User').mkdir(parents=True)
    (root / 'appdata' / 'Code - Insiders' / 'User').mkdir(parents=True)
    (root / 'home' / '.codeium' / 'windsurf').mkdir(parents=True)
    (root / 'home' / '.gemini').mkdir(parents=True)
    return env


PY_RUN = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
from juno import connect
spec = json.loads(sys.argv[2])
connect.server_spec = lambda: spec
tool = connect.tool(sys.argv[4])
error = None
try:
    tool.add() if sys.argv[3] == 'add' else (tool.disconnect() if sys.argv[3] == 'remove' else None)
except connect.ConnectError as e:
    error = str(e)
print(json.dumps({'error': error, 'found': tool.found(), 'state': tool.status()['state'], 'path': str(tool.path())}))
'''


def python(action, tool, spec, env):
    out = subprocess.run([sys.executable, '-c', PY_RUN, str(REPO), json.dumps(spec), action, tool], capture_output=True, text=True,
                         encoding='utf-8', env=dict(env, PYTHONDONTWRITEBYTECODE='1'))
    if out.returncode:
        sys.exit(f'Python failed:\n{out.stderr}')
    return json.loads(out.stdout)


def snapshot(root):
    """Every file under the scratch user folders: relative path -> bytes, with this side's folder name made neutral."""
    side = root.name.encode()
    neutral = b'-'.join(side.split(b'-')[:-1]) + b'-SIDE'
    return {str(p.relative_to(root)): p.read_bytes().replace(side, neutral) for p in sorted(root.rglob('*'))
            if p.is_file() and 'juno' not in p.parts[len(root.parts):][:1]}


def connect_cases(scratch):
    problems, cases = [], 0
    for start_name, start in STARTS.items():
        for tool in JSON_TOOLS:
            cases += 1
            sides = {}
            for side in ('python', 'rust'):
                root = scratch / f'{start_name}-{tool}-{side}'
                env = scratch_env(root)
                listing, error = rust(['connect'], env)
                if error:
                    sys.exit(error)
                path = Path(next(t['path'] for t in listing['tools'] if t['id'] == tool))
                if start is not None:
                    path.write_text(start, encoding='utf-8')
                steps = []
                for action in ('add', 'remove', 'add'):
                    if side == 'python':
                        result = python(action, tool, listing['spec'], env)
                        steps.append((result['error'] is not None, result['state'], result['found'], snapshot(root)))
                    else:
                        _, error = rust(['connect', action, tool], env)
                        after, _ = rust(['connect'], env)
                        state = next(t for t in after['tools'] if t['id'] == tool)
                        steps.append((error is not None, state['state'], state['found'], snapshot(root)))
                sides[side] = steps
            for n, (a, b) in enumerate(zip(sides['python'], sides['rust'])):
                if a != b:
                    differ = [k for k in set(a[3]) | set(b[3]) if a[3].get(k) != b[3].get(k)]
                    problems.append(f'{start_name}/{tool} step {n}: python {a[:3]} rust {b[:3]} files {differ[:3]}'
                                    + (f'\n    py {a[3].get(differ[0])!r}\n    rs {b[3].get(differ[0])!r}' if differ else ''))
    return cases, problems


def key_cases():
    import keyring
    service = f'JunoParity{os.getpid()}'
    problems = []

    def rust_get(name):
        return subprocess.run([str(P.EXE), 'keys', 'get', service, name], capture_output=True, text=True, encoding='utf-8').stdout.strip()

    def rust_do(*args):
        out = subprocess.run([str(P.EXE), 'keys', *args], capture_output=True, text=True, encoding='utf-8')
        if out.returncode:
            problems.append(f'juno-rs keys {args[0]}: {out.stderr.strip()}')

    try:
        rust_do('put', service, 'anthropic', 'sk-ant-rust-1')
        if keyring.get_password(service, 'anthropic') != 'sk-ant-rust-1':
            problems.append('a key saved by Rust is not read by Python')
        keyring.set_password(service, 'openai', 'sk-openai-python-ü')
        if rust_get('openai') != 'sk-openai-python-ü' or rust_get('anthropic') != 'sk-ant-rust-1':
            problems.append('two keys: Rust does not read both after Python saved the second')
        rust_do('put', service, 'anthropic', 'sk-ant-rust-2')
        if keyring.get_password(service, 'anthropic') != 'sk-ant-rust-2' or keyring.get_password(service, 'openai') != 'sk-openai-python-ü':
            problems.append('a replaced key is not read back by Python')
        rust_do('delete', service, 'anthropic')
        if keyring.get_password(service, 'anthropic') or rust_get('anthropic'):
            problems.append('a key deleted by Rust is still there')
        keyring.delete_password(service, 'openai')
        if rust_get('openai'):
            problems.append('a key deleted by Python is still read by Rust')
    finally:
        for name in ('anthropic', 'openai'):
            for target in (service, f'{name}@{service}'):
                subprocess.run(['cmdkey', f'/delete:{target}'], capture_output=True)
    return 5, problems


def main():
    scratch = Path(tempfile.mkdtemp(prefix='juno-connect-parity-'))
    try:
        cases, problems = connect_cases(scratch)
        key_count, key_problems = key_cases()
        print(json.dumps({'tool_cases': cases, 'key_checks': key_count, 'differing': len(problems) + len(key_problems)}))
        for line in (problems + key_problems)[:8]:
            print(' -', line)
        sys.exit(1 if problems or key_problems else 0)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
