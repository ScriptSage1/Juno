"""Meaning search parity: vectors and hybrid search of the Python app and the Rust core, through the same llama.cpp.

    python rust/parity/meaning_parity.py --folder FOLDER --model EMBEDDINGGEMMA.gguf --llama LLAMA_DIR [--queries 300]

1. Indexes FOLDER with each app in its own scratch data folder, vectors included (on the CPU), and compares the rows
   (as index_parity does) and every passage's vector (cosine similarity).
2. Runs the same queries through both apps' hybrid search on the Rust-built index. The Python side starts the
   search server; the Rust side must find it through its record (run\\search.json) and use it, not start its own.
   Compares each query's results: the same passages in the same order and weak flags, similarities within 0.002.

--model may be any build of EmbeddingGemma 2 (Python is told it is Juno's: both apps then use the same file).
Prints a summary and the first differences; exits 1 if anything differs. Build first: rust\\cargo.cmd build --release."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rust.parity import index_parity as P  # noqa: E402
from rust.parity.search_parity import make_queries  # noqa: E402

MEANING = ['how often should I change the aquarium water', 'what did we decide about working from home', 'tips to fall asleep faster',
           'low iron symptoms', 'how to keep a snake healthy', 'when is the apple harvest', 'container keeps restarting',
           'garbage collector pauses in the JVM', 'what to do with a broken thermometer', 'bird of prey seen near the river',
           'the smallest planet', 'confidentiality agreement terms', 'moving to a new office', 'temple visits in Japan',
           'GPU memory allocation', 'database performance settings', 'pods evicted for memory', 'bike chain lubrication',
           'coffee tasting notes', 'sunlight vitamin', 'marketing budget for next year', 'outage postmortem',
           'publishing a python library', 'oil change for the car', 'feature toggles', 'temperature sensor data']


def settings_file(home, folders):
    home.mkdir(parents=True, exist_ok=True)
    (home / 'settings.json').write_text(json.dumps({'tracked_folders': folders, 'ocr_enabled': False, 'code_search': False,
                                                    'setup_done': True, 'embed_device': 'cpu', 'search_on_gpu': False,
                                                    'picture_search': False}), encoding='utf-8')


def python_app(model):
    """juno with the given model file standing in for Juno's (and no PDF table layer: Rust has none yet)."""
    from juno import ai, config, index, models
    models.find = lambda key, home=None: Path(model) if key == 'embed-text' else None
    return ai, config, index


def python_update(home, model):
    ai, config, index = python_app(model)
    settings = config.load(home, retire=False)
    idx = index.Index(settings)
    idx._read_pdf_tables = lambda *args, **kwargs: False
    started = time.perf_counter()
    summary = idx.update(embedder=ai.Embedder(settings))
    seconds = time.perf_counter() - started
    idx.close()
    return summary, seconds


def rust(args, home):
    out = subprocess.run([str(P.EXE), *args, '--home', str(home)], capture_output=True, text=True, encoding='utf-8')
    if out.returncode:
        sys.exit(f'juno-rs {args[0]} failed:\n{out.stderr}')
    return out.stdout


def vectors(db):
    import sqlite3
    con = sqlite3.connect(db)
    found = {(p, o): np.frombuffer(v, dtype=np.float32) for p, o, v in con.execute(
        'SELECT s.path, s.ord, v.vector FROM vectors v JOIN segments s ON s.id = v.segment_id')}
    signature = (con.execute("SELECT value FROM meta WHERE key='embed_signature'").fetchone() or [None])[0]
    con.close()
    return found, signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True, action='append')
    parser.add_argument('--model', required=True)
    parser.add_argument('--llama', required=True)
    parser.add_argument('--queries', type=int, default=300)
    parser.add_argument('--show', type=int, default=6)
    args = parser.parse_args()
    os.environ['JUNO_LLAMA_DIR'] = args.llama
    os.environ['JUNO_EMBED_MODEL'] = args.model  # the Rust side's stand-in (development only)
    scratch = Path(tempfile.mkdtemp(prefix='juno-meaning-parity-'))
    report, problems = {}, []
    try:
        py_home, rs_home = scratch / 'python', scratch / 'rust'
        settings_file(py_home, args.folder)
        settings_file(rs_home, args.folder)

        # 1. indexing with vectors
        started = time.perf_counter()
        rs_summary = json.loads(rust(['index', '--quiet'], rs_home))
        report['rust_index_seconds'] = round(time.perf_counter() - started, 2)
        py_summary, seconds = python_update(py_home, args.model)
        report['python_index_seconds'] = round(seconds, 2)
        report['embedded'] = {'python': py_summary['embedded'], 'rust': rs_summary['embedded']}
        a, b = P.snapshot(py_home / 'index.sqlite'), P.snapshot(rs_home / 'index.sqlite')
        rows = P.compare(a, b)
        report['row_differences'] = len(rows)
        problems += [f'rows: {d[0]} {d[1]}' for d in rows]
        (pv, psig), (rv, rsig) = vectors(py_home / 'index.sqlite'), vectors(rs_home / 'index.sqlite')
        cosines = [float(pv[k] @ rv[k]) for k in pv if k in rv]
        report['vectors'] = {'python': len(pv), 'rust': len(rv), 'lowest_cosine': round(min(cosines), 6) if cosines else None,
                             'same_signature': psig == rsig}
        if len(pv) != len(rv) or not cosines or min(cosines) < 0.999 or psig != rsig:
            problems.append(f"vectors: {report['vectors']}")
        report['rust_warnings'] = rs_summary['warnings']

        # 2. hybrid search on the Rust-built index: Python starts the search server, Rust must use it
        ai, config, index = python_app(args.model)
        settings = config.load(rs_home, retire=False)
        idx, embedder = index.Index(settings), ai.Embedder(settings)
        queries = MEANING + make_queries(rs_home / 'index.sqlite', args.queries)
        py_results = [idx.search(q, limit=10, mode='hybrid', embedder=embedder, include_weak=True) for q in queries]
        record = json.loads((rs_home / 'run' / 'search.json').read_text(encoding='utf-8'))
        query_file = scratch / 'queries.txt'
        query_file.write_text('\n'.join(queries), encoding='utf-8')
        started = time.perf_counter()
        rs_results = [json.loads(line) for line in rust(['batch', '--weak', str(query_file)], rs_home).splitlines()]
        report['rust_batch_seconds'] = round(time.perf_counter() - started, 2)
        after = json.loads((rs_home / 'run' / 'search.json').read_text(encoding='utf-8'))
        report['rust_used_python_server'] = after['pid'] == record['pid'] and after['owner'] == os.getpid()
        if not report['rust_used_python_server']:
            problems.append('the Rust side started its own search server')
        differ, with_meaning = 0, 0
        for query, mine, theirs in zip(queries, py_results, rs_results):
            with_meaning += any(r.get('semantic_rank') for r in mine)
            left = [(r['segment_id'], bool(r.get('weak'))) for r in mine]
            right = [(r['segment_id'], bool(r.get('weak'))) for r in theirs]
            close = all(abs((x.get('semantic_similarity') or 0) - (y.get('semantic_similarity') or 0)) <= 0.002 for x, y in zip(mine, theirs))
            if left != right or not close:
                differ += 1
                problems.append(f'search {query!r}: python {left[:6]} rust {right[:6]}')
        idx.close()
        report.update(queries=len(queries), queries_with_meaning_matches=with_meaning, queries_differing=differ)
        print(json.dumps(report, indent=1))
        for line in problems[:args.show]:
            print(' -', line[:600])
        sys.exit(1 if problems else 0)
    finally:
        try:
            from juno import runtime
            runtime.stop_all()
        except Exception:
            pass
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
