"""Keyword search parity: the Python app (juno/index.py) and the Rust core (juno-rs) on the same index and queries.

    python rust/parity/search_parity.py --index PATH\\TO\\index.sqlite --folder TRACKED_FOLDER [--queries 400]

Copies the index into a scratch data folder (nothing is written next to the original), makes queries from the
index itself (words, word pairs, half-typed words, identifiers, dates, file names, common words, misses), runs both,
and compares each query's result list: the same passages in the same order, weak flags, folders, locations,
snippets and scores. Prints a summary and the first differences; exits 1 if any query differs.
Build first: cargo build --release (in rust/)."""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXE = REPO / 'rust' / 'target' / 'release' / ('juno-rs.exe' if os.name == 'nt' else 'juno-rs')
FIELDS = ('segment_id', 'path', 'folder', 'kind', 'location', 'snippet', 'weak', 'keyword_rank', 'size', 'modified')


def make_queries(db, count, seed=7):
    import sqlite3
    rng = random.Random(seed)
    con = sqlite3.connect(db)
    texts = [t for (t,) in con.execute("SELECT text FROM segments WHERE kind NOT IN ('picture') AND text != '' LIMIT 20000")]
    names = [Path(p).stem for (p,) in con.execute('SELECT path FROM files')]
    con.close()
    words = [w for t in texts for w in re.findall(r'[A-Za-z]{3,}', t)]
    idents = sorted({m for t in texts for m in re.findall(r'\b[A-Z]{2,4}-\d{2,6}(?:-\d{2,6})?\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{5,}\b', t)})
    queries = set()
    while len(queries) < count:
        pick = rng.random()
        if pick < 0.25:
            queries.add(rng.choice(words))
        elif pick < 0.45:
            text = rng.choice(texts).split()
            if len(text) > 3:
                at = rng.randrange(len(text) - 2)
                queries.add(' '.join(text[at:at + rng.choice((2, 3))]))
        elif pick < 0.6:
            word = rng.choice(words)
            queries.add(word[:rng.randint(3, max(3, len(word) - 1))])  # half typed
        elif pick < 0.72 and idents:
            ident = rng.choice(idents)
            queries.add(ident if rng.random() < 0.7 else ident[:max(4, len(ident) - 2)])
        elif pick < 0.84:
            queries.add(rng.choice(names).replace('_', ' '))
        elif pick < 0.92:
            queries.add(rng.choice(['what is it', 'the', 'how to', 'and or', 'zebra quantum lasagna', 'xyzzy', 'a b c',
                                    'invoices', 'batteries', 'second semester', 'PO 88213', 'Café']))
        else:
            queries.add(f'{rng.choice(words)} {rng.choice(words)}')
    return sorted(queries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', required=True)
    parser.add_argument('--folder', required=True, action='append')
    parser.add_argument('--queries', type=int, default=400)
    args = parser.parse_args()
    if not EXE.exists():
        sys.exit(f'{EXE} not found: run cargo build --release in rust/')
    home = Path(tempfile.mkdtemp(prefix='juno-parity-'))
    try:
        shutil.copy2(args.index, home / 'index.sqlite')
        (home / 'settings.json').write_text(json.dumps({'tracked_folders': args.folder, 'setup_done': True}), encoding='utf-8')
        os.environ['JUNO_HOME'] = str(home)
        sys.path.insert(0, str(REPO))
        from juno import config, index as juno_index
        queries = make_queries(home / 'index.sqlite', args.queries)
        settings = config.load(home, retire=False)  # read only, as the MCP server does: no legacy-file moves
        python = juno_index.Index(settings)
        started = time.perf_counter()
        ours = [python.search(q, mode='keyword', include_weak=True) for q in queries]
        python_ms = (time.perf_counter() - started) * 1000 / len(queries)
        python.close()
        listing = home / 'queries.txt'
        listing.write_text('\n'.join(queries) + '\n', encoding='utf-8')
        started = time.perf_counter()
        out = subprocess.run([str(EXE), 'batch', str(listing), '--weak', '--keyword', '--home', str(home)], capture_output=True, text=True,
                             encoding='utf-8', check=True).stdout.splitlines()
        rust_ms = (time.perf_counter() - started) * 1000 / len(queries)
        theirs = [json.loads(line) for line in out]
        differ = []
        for query, a, b in zip(queries, ours, theirs):
            left = [tuple(r.get(f) or None for f in FIELDS) + (round(r['score'], 4),) for r in a]
            right = [tuple(r.get(f) or None for f in FIELDS) + (round(r['score'], 4),) for r in b]
            if left != right:
                differ.append((query, left, right))
        found = sum(1 for a in ours if a)
        print(json.dumps({'queries': len(queries), 'with_results': found, 'identical': len(queries) - len(differ),
                          'different': len(differ), 'python_ms_per_query_in_process': round(python_ms, 3),
                          'rust_ms_per_query_incl_process_start': round(rust_ms, 3)}))
        for query, left, right in differ[:5]:
            print(f'\n--- {query!r}')
            for i, (l, r) in enumerate(zip(left + [None] * (len(right) - len(left)), right + [None] * (len(left) - len(right)))):
                if l != r:
                    print(f'  #{i} python: {l}\n  #{i} rust:   {r}')
                    break
        sys.exit(1 if differ else 0)
    finally:
        shutil.rmtree(home, ignore_errors=True)


if __name__ == '__main__':
    main()
