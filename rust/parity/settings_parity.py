"""Settings parity: settings.json as each app saves it (config.Settings.save and juno-core's save_changes).

    python rust/parity/settings_parity.py

For each case a scratch data folder starts from the same settings.json (none; an old file with Ollama keys; one with
unknown keys, a byte-order mark, folders with non-ASCII names, floats and nested folder_since), each app applies the
same changes and saves, and the two files must be identical byte for byte. Exits 1 if any differs.
Build first: rust\\cargo.cmd build --release."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rust.parity import index_parity as P  # noqa: E402
from juno import config  # noqa: E402

START = {
    'none': None,
    'old': {'provider': 'ollama', 'model': 'llama3', 'ollama_context': 8192, 'base_url': 'http://localhost:11434',
            'tracked_folders': ['C:\\Users\\me\\Documents']},
    'mixed': '\ufeff' + json.dumps({'theme': 'dark', 'unknown_key': [1, 2], 'tracked_folders': ['D:\\Fotos\\Été 2026', 'C:\\日本語'],
                                    'folder_since': {'D:\\Fotos\\Été 2026': 1765800000.25}, 'temperature': 0.7, 'top_k': 8,
                                    'cloud_ok': ['anthropic'], 'hotkey': 'Ctrl+Alt+J'}),
}
CHANGES = [
    {},
    {'theme': 'light', 'reduce_motion': True},
    {'tracked_folders': ['C:\\New folder', 'E:\\Ünïcode\\"quoted"'], 'folder_since': {'C:\\New folder': 1765900000.5},
     'not_a_setting': 1},
    {'video_interval': 30, 'keep_alive_minutes': 15, 'embed_device': 'cpu', 'chats_folder': '%USERPROFILE%\\Chats'},
    {'setup_done': True, 'model_download_asked': True, 'temperature': 0.25, 'cloud_ok': []},
]


def main():
    scratch = Path(tempfile.mkdtemp(prefix='juno-settings-parity-'))
    problems, cases = [], 0
    try:
        for start_name, start in START.items():
            for n, changes in enumerate(CHANGES):
                cases += 1
                homes = []
                for side in ('python', 'rust'):
                    home = scratch / f'{start_name}-{n}-{side}'
                    home.mkdir()
                    if start is not None:
                        text = start if isinstance(start, str) else json.dumps(start)
                        (home / 'settings.json').write_text(text, encoding='utf-8')
                    homes.append(home)
                settings = config.load(homes[0], retire=False)
                settings.update(changes)
                settings.save()
                pairs = [f'{k}={json.dumps(v)}' for k, v in changes.items()]
                out = subprocess.run([str(P.EXE), 'settings', 'set', *pairs, '--home', str(homes[1])], capture_output=True, text=True,
                                     encoding='utf-8')
                if out.returncode:
                    sys.exit(f'juno-rs settings failed:\n{out.stderr}')
                mine, theirs = (homes[0] / "settings.json").read_bytes(), (homes[1] / "settings.json").read_bytes()
                if mine != theirs:
                    problems.append(f'{start_name} + {changes}:\n  python {mine[:400]!r}\n  rust   {theirs[:400]!r}')
        print(json.dumps({'cases': cases, 'differing': len(problems)}))
        for line in problems[:5]:
            print(' -', line)
        sys.exit(1 if problems else 0)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
