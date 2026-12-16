"""Model files parity: what Settings and first-run setup see (models.state, models.first_run_needs) in both apps.

    python rust/parity/models_parity.py

Builds scratch data folders in several states and compares Python's answer with `juno-rs models` for each: nothing
there; unfinished downloads (part files); Juno's own copy of the search model (a file of the right size: Juno trusts
its own downloads by size); the engine downloaded into the data folder; the engine from JUNO_LLAMA_DIR; a copy in
JUNO_MODELS_DIR under a wrong size (not used). No download is made: the downloads themselves are covered by
juno-core's tests (a local server with fake files, as tests/test_downloads.py does in Python).
Exits 1 if anything differs. Build first: rust\\cargo.cmd build --release."""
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
from juno import models  # noqa: E402

CLEAN = ('JUNO_LLAMA_DIR', 'JUNO_MODELS_DIR', 'JUNO_EMBED_MODEL', 'JUNO_PICTURE_MODEL', 'JUNO_ANSWER_MODEL', 'OLLAMA_MODELS')


def python_side(home):
    keys = [models.ENGINE, 'embed-text', 'embed-pictures', 'answer']
    return {'files': [models.state(k, home) for k in keys], 'first_run': models.first_run_needs(home)}


def rust_side(home):
    out = subprocess.run([str(P.EXE), 'models', '--home', str(home)], capture_output=True, text=True, encoding='utf-8')
    if out.returncode:
        sys.exit(f'juno-rs models failed:\n{out.stderr}')
    return json.loads(out.stdout)


def sized(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as handle:
        handle.truncate(size)  # sparse: no data written


def main():
    scratch = Path(tempfile.mkdtemp(prefix='juno-models-parity-'))
    for name in CLEAN:
        os.environ.pop(name, None)
    os.environ['USERPROFILE'] = str(scratch / 'user')  # no Ollama copy of this PC's user
    problems, cases = [], 0
    try:
        def case(name, setup, env=None):
            nonlocal cases
            cases += 1
            home = scratch / name
            home.mkdir()
            setup(home)
            saved = dict(os.environ)
            os.environ.update(env or {})
            try:
                mine, theirs = python_side(home), rust_side(home)
            finally:
                os.environ.clear()
                os.environ.update(saved)
            if json.dumps(mine, sort_keys=True) != json.dumps(theirs, sort_keys=True):
                problems.append(f'{name}:\n  python {json.dumps(mine)}\n  rust   {json.dumps(theirs)}')

        case('empty', lambda h: None)

        def parts(h):
            sized(models._part(models.own_path('embed-text', h)), 12_345)
            sized(models._part(models._engine_zip(h)), 678)
        case('parts', parts)
        case('own-copy', lambda h: sized(models.own_path('embed-text', h), models.FILES['embed-text'].size))
        case('own-copy-wrong-size', lambda h: sized(models.own_path('embed-text', h), 1000))
        case('engine-downloaded', lambda h: sized(models.engine_dir(h) / models.SERVER, 10))
        llama = scratch / 'llama'
        sized(llama / models.SERVER, 10)
        case('engine-external', lambda h: sized(models.engine_dir(h) / models.SERVER, 10), {'JUNO_LLAMA_DIR': str(llama)})
        dev = scratch / 'dev-models'
        sized(dev / models.FILES['embed-pictures'].name, 5)
        case('models-dir-wrong-size', lambda h: None, {'JUNO_MODELS_DIR': str(dev)})

        def everything(h):
            sized(models.engine_dir(h) / models.SERVER, 10)
            sized(models.own_path('embed-text', h), models.FILES['embed-text'].size)
            sized(models.own_path('embed-pictures', h), models.FILES['embed-pictures'].size)
        case('everything', everything)
        print(json.dumps({'cases': cases, 'differing': len(problems)}))
        for line in problems:
            print(' -', line)
        sys.exit(1 if problems else 0)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
