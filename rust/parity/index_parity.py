"""Indexing parity: the Python app (juno/index.py, layers 1 and 2) and the Rust core (juno-rs index) on the same folders.

    python rust/parity/index_parity.py --folder FOLDER [--folder FOLDER ...] [--ocr]

Indexes the folders twice in scratch data folders (OCR, code search and the later layers off, so both stop after the
names and text layers; with --ocr, the OCR layer too, on the CPU, without vectors or PDF tables), then compares what
they wrote: files rows, passages (kind, text, location), full-text rows,
layer rows and meta. Then each app updates the other's index, which must find nothing to read again.
Prints a summary and the first differences; exits 1 if anything differs. Build first: rust\\cargo.cmd build --release."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXE = REPO / 'rust' / 'target' / 'release' / ('juno-rs.exe' if os.name == 'nt' else 'juno-rs')
sys.path.insert(0, str(REPO))


OCR = '--ocr' in sys.argv


def settings_file(home, folders):
    home.mkdir(parents=True, exist_ok=True)
    settings = {'tracked_folders': folders, 'ocr_enabled': OCR, 'code_search': False, 'setup_done': True}
    if OCR:
        settings.update(ocr_device='cpu', embed_enabled=False, picture_search=False)
    (home / 'settings.json').write_text(json.dumps(settings), encoding='utf-8')


def python_update(home):
    from juno import config, index
    idx = index.Index(config.load(home, retire=False))
    if OCR:
        idx._read_pdf_tables = lambda *args, **kwargs: False  # not in the Rust indexer yet
    else:
        idx._core_layers = lambda *args, **kwargs: None  # stop after layer 2 (meaning, OCR, pictures, PDF tables are later layers)
    started = time.perf_counter()
    summary = idx.update()
    seconds = time.perf_counter() - started
    idx.close()
    return summary, seconds


def rust_update(home):
    started = time.perf_counter()
    env = dict(os.environ)
    if OCR:
        import imageio_ffmpeg
        import rapidocr
        env.update(JUNO_OCR_DIR=str(Path(rapidocr.__file__).parent / 'models'), JUNO_FFMPEG=imageio_ffmpeg.get_ffmpeg_exe())
    out = subprocess.run([str(EXE), 'index', '--quiet', '--keyword', '--home', str(home)], capture_output=True, text=True, encoding='utf-8',
                         env=env)
    seconds = time.perf_counter() - started
    if out.returncode:
        sys.exit(f'juno-rs index failed:\n{out.stderr}')
    return json.loads(out.stdout), seconds


def snapshot(db):
    import sqlite3
    con = sqlite3.connect(db)
    files = {p: (root, m, s, status, n, error if status != 'error' else '')
             for p, root, m, s, status, error, n in con.execute('SELECT path, root, mtime_ns, size, status, error, passages FROM files')}
    passages = defaultdict(list)
    raw_locations = {}
    for path, order, kind, text, location, fts_text, name in con.execute(
            'SELECT s.path, s.ord, s.kind, s.text, s.location, f.text, f.name FROM segments s LEFT JOIN fts f ON f.rowid = s.id'):
        passages[path].append((order, kind, text, json.loads(location or '{}'), fts_text, name))
        raw_locations[(path, order)] = location
    for rows in passages.values():
        rows.sort(key=lambda r: r[0])
    layers = {(p, layer): (sig, status, detail) for p, layer, sig, status, detail in con.execute('SELECT path, layer, signature, status, detail FROM layers')}
    meta = dict(con.execute("SELECT key, value FROM meta WHERE key IN ('schema_version', 'ocr_enabled', 'search_signature')"))
    counts = {t: con.execute(f'SELECT count(*) FROM {t}').fetchone()[0] for t in ('files', 'segments', 'fts', 'vectors', 'pdf_tables')}
    con.close()
    return {'files': files, 'passages': passages, 'raw': raw_locations, 'layers': layers, 'meta': meta, 'counts': counts}


def compare(a, b):
    differ = []
    for path in sorted(set(a['files']) | set(b['files'])):
        if a['files'].get(path) != b['files'].get(path):
            differ.append(('files', path, a['files'].get(path), b['files'].get(path)))
    for path in sorted(set(a['passages']) | set(b['passages'])):
        left, right = a['passages'].get(path, []), b['passages'].get(path, [])
        if left != right:
            first = next((i for i, (l, r) in enumerate(zip(left, right)) if l != r), min(len(left), len(right)))
            differ.append(('passages', path, left[first] if first < len(left) else f'{len(left)} passages',
                           right[first] if first < len(right) else f'{len(right)} passages'))
    raw = sum(1 for key in a['raw'] if key in b['raw'] and a['raw'][key] != b['raw'][key])
    if raw:
        differ.append(('location text', f'{raw} passages', 'same JSON, written differently', ''))
    for key in sorted(set(a['layers']) | set(b['layers'])):
        if a['layers'].get(key) != b['layers'].get(key):
            differ.append(('layers', key, a['layers'].get(key), b['layers'].get(key)))
    if a['meta'] != b['meta']:
        differ.append(('meta', '', a['meta'], b['meta']))
    return differ


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True, action='append')
    parser.add_argument('--show', type=int, default=8)
    parser.add_argument('--ocr', action='store_true', help='also the OCR layer (pictures, videos, scanned PDF pages)')
    args = parser.parse_args()
    if not EXE.exists():
        sys.exit(f'{EXE} not found: run rust\\cargo.cmd build --release')
    scratch = Path(tempfile.mkdtemp(prefix='juno-index-parity-'))
    try:
        py_home, rs_home = scratch / 'python', scratch / 'rust'
        settings_file(py_home, args.folder)
        settings_file(rs_home, args.folder)
        py_summary, py_seconds = python_update(py_home)
        rs_summary, rs_seconds = rust_update(rs_home)
        a, b = snapshot(py_home / 'index.sqlite'), snapshot(rs_home / 'index.sqlite')
        differ = compare(a, b)
        paths_differ = len({d[1] for d in differ if d[0] in ('files', 'passages')})
        # each app updates the other's index: nothing to read again
        cross_py, cross_rs = scratch / 'cross_python', scratch / 'cross_rust'
        shutil.copytree(rs_home, cross_py)
        shutil.copytree(py_home, cross_rs)
        again_py, _ = python_update(cross_py)
        again_rs, _ = rust_update(cross_rs)
        print(json.dumps({
            'files': len(a['files']), 'passages': a['counts']['segments'], 'rust_passages': b['counts']['segments'],
            'files_with_differences': paths_differ, 'differences': len(differ),
            'python_seconds': round(py_seconds, 2), 'rust_seconds': round(rs_seconds, 2),
            'python_on_rust_index': {k: again_py[k] for k in ('changed', 'indexed', 'removed')},
            'rust_on_python_index': {k: again_rs[k] for k in ('changed', 'indexed', 'removed')},
            'python_status': {k: py_summary.get(k) for k in ('indexed', 'errors', 'unsupported', 'ocr_read', 'cache_hits')},
            'rust_status': {k: rs_summary.get(k) for k in ('indexed', 'errors', 'unsupported', 'ocr_read', 'cache_hits')}}, indent=1))
        for what, key, left, right in differ[:args.show]:
            print(f'\n--- {what}: {key}\n  python: {str(left)[:700]}\n  rust:   {str(right)[:700]}')
        clean = not differ and not any(again_py[k] for k in ('changed', 'indexed')) and not any(again_rs[k] for k in ('changed', 'indexed'))
        sys.exit(0 if clean else 1)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
