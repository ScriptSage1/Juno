"""Code index parity: code.sqlite built by the Python app (juno/code_search.py) and by the Rust core (juno-rs code-index)
from the same folders, every row compared.

    python rust/parity/code_parity.py [--roots FOLDER ...] [--model EMBEDDINGGEMMA.gguf --llama LLAMA_DIR]

Roots (read in place, never written): this repository's juno folder and Rust crates, and Python's standard library;
then, in a scratch folder, hand-made edge cases (new syntax, odd line breaks and encodings, and code that does not
parse, one problem per file) and a copy of the installed packages' Python files. Compared per file: the files
row (root, size:mtime signature) and each chunk (lines, symbol, kind, text, def line, calls with their lines), its
keyword row's names column, and its keyword text (the extra camelCase words as a sorted list: Python takes them from
a set). Then an update: a copy of the juno folder is indexed by both, one file is changed, one removed and one added,
and both indexes are brought up to date and compared again. With --model and --llama, a few files are embedded by
both on the CPU and their vectors compared (cosine).

Exits 1 if anything differs. Build first: rust\\cargo.cmd build --release."""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rust.parity import index_parity as P  # noqa: E402

SETTINGS = {'embed_device': 'cpu', 'search_on_gpu': False, 'picture_search': False, 'ocr_enabled': False, 'setup_done': True,
            'code_search': True}
# Python the parsers may read differently: new syntax, odd line breaks, and code that does not parse (one problem per
# file, so each is a separate case).
MODERN = """\
from dataclasses import dataclass


type Pair[T] = tuple[T, T]


@dataclass(frozen=make_frozen())
class Box[T: (int, str) = int]:
    item: T = field(default_factory=build)

    async def run[**P](self, *args: P.args, key=lookup(), **kw: P.kwargs) -> Result[T]:
        async with lock(acquire()) as held, other():
            async for x in stream(open_it()):
                if (n := count(x)) > limit():
                    match n:
                        case Point(x=0) if check(n):
                            yield f"{fmt(n):{width()}} and {f'{inner(n)!r}'}"
                        case [first, *rest] if valid(first):
                            print(t"{template(first)}")
                        case _:
                            pass
        try:
            go()
        except ValueError, TypeError:
            recover()
        except* OSError as group:
            handle(group)
        finally:
            cleanup()
        return {key(): value() for key in keys() if keep(key)} | {**base(), 'k': late()}


def ﬁnd(ﬂag=lambda v=default(): v):
    return ﬂag(ﬁnd2())


def outer():
    @decorate(arg())
    class Inner(Base(meta=pick())):
        def m(self):
            return self.helper()
    return Inner
"""
EDGE_CASES = {
    'modern.py': MODERN,
    'long.py': 'def long_one(x):\n' + ''.join(f'    step_{i}(x)\n' for i in range(170)) + '    return x\n',
    'cr_only.py': 'import os\r\rdef a():\r    return b()\r\rdef b():\r    return 1\r',
    'crlf.py': 'def a():\r\n    return b()\r\n\r\n\r\nclass C:\r\n    def b(self):\r\n        return a()\r\n',
    'separators.py': 'x = "\x1c\x1d\x0c"\n\x0cdef after():\n    return before()\n\ndef before():\n    return "\u2028"\n',
    'unicode_names.py': 'def café(naïve):\n    return naïve.ünïcode()\n\nclass Ωmega:\n    def ä(self):\n        return self.ä()\n',
    'empty.py': '',
    'blank.py': '\n\n   \n',
    'only_comment.py': '# nothing here\n',
    'one_liners.py': 'class A: pass\ndef f(): return g()\nclass B:\n    def m(self): return self.n()\n    def n(self): pass\n',
    'tabs.py': 'if True:\n\tif True:\n        \tx = 1\n',
    'mixed_indent.py': 'def f():\n\tx = 1\n        return x\n',
    'print_statement.py': 'print "hello"\n',
    'bad_def.py': 'def f(:\n    pass\n',
    'assign_call.py': 'f() = 1\n',
    'del_call.py': 'del f()\n',
    'keyword_then_positional.py': 'f(a=1, b)\n',
    'unpack_order.py': 'f(**a, *b)\n',
    'future_braces.py': 'from __future__ import braces\n',
    'bad_escape_name.py': 'x = "\\N{NOT A REAL NAME}"\n',
    'bytes_non_ascii.py': "x = b'caf\u00e9'\n",
    'octal.py': 'x = 0777\n',
    'underscore_number.py': 'x = 1_000_\n',
    'empty_fstring.py': "x = f'{}'\n",
    'bad_conversion.py': "x = f'{a!x}'\n",
    'missing_else.py': 'x = 1 if y\n',
    'bad_indent.py': 'if x:\npass\n',
    'euro_name.py': 'a\u20acb = 1\n',
    'return_outside.py': 'return 1\n',
    'nonlocal_module.py': 'nonlocal x\n',
    'await_outside.py': 'await thing()\n',
    'duplicate_args.py': 'def f(a, a):\n    return g()\n',
    'star_assign.py': '*a = 1\n',
    'break_outside.py': 'break\n',
    'yield_lambda.py': 'f = lambda: (yield)\n',
    'ann_chain.py': 'x: int = 1 = 2\n',
    'generator_base.py': 'class A(x for x in y):\n    pass\n',
    'walrus_target.py': '(a.b := 1)\n',
    'async_comprehension.py': 'def f():\n    return [x async for x in y()]\n',
    'nested_quotes.py': 'x = f"{"a" + f"{"b"}"}"\n',
    'unterminated.py': 'x = "abc\n',
    'null_late.py': 'x = 1\n' + 'y = 2\n' * 1000 + '\x00\n',
    'bom.py': '\ufeffdef with_bom():\n    return 1\n',
    'not_python.pyw': 'Just some prose in a .pyw file.\nIt does not parse.\n',
}
CP1252 = b'# caf\xe9\ndef caf():\n    return 1\n'


def edge_cases(folder):
    folder.mkdir(parents=True)
    for name, text in EDGE_CASES.items():
        (folder / name).write_bytes(text.encode('utf-8'))
    (folder / 'cp1252.py').write_bytes(CP1252)
    (folder / 'undefined_cp1252.py').write_bytes(b'x = "\x81\x9d"\ndef f():\n    return g()\n')
    return os.path.realpath(folder)


def packages(folder):
    """The .py files of this Python's installed packages, copied out of site-packages (which the index skips)."""
    source = Path(sysconfig.get_paths()['purelib'])
    shutil.copytree(source, folder, ignore=lambda d, names: [n for n in names if not n.endswith('.py') and not (Path(d) / n).is_dir()])
    return os.path.realpath(folder)


VECTOR_FILES = ['juno/code_search.py', 'juno/paths.py', 'rust/crates/juno-core/src/code_search.rs']


def python_build(home, roots, embed=False):
    from juno import ai, code_search, config, index
    started = time.perf_counter()
    code = code_search.CodeIndex(home / 'code.sqlite')
    for root in roots:
        code.update_root(root, list(index.discover(root)))
    if embed:
        code.embed_missing(ai.Embedder(config.load(home, retire=False)))
    code.close()
    return time.perf_counter() - started


def rust_build(home, roots, embed=False):
    started = time.perf_counter()
    out = subprocess.run([str(P.EXE), 'code-index', *roots, *([] if embed else ['--keyword']), '--home', str(home)],
                         capture_output=True, text=True, encoding='utf-8')
    if out.returncode:
        sys.exit(f'juno-rs code-index failed:\n{out.stderr}')
    return time.perf_counter() - started


def dump(db):
    con = sqlite3.connect(db)
    files = {path: (root, sig) for path, root, sig in con.execute('SELECT path, root, sig FROM files')}
    chunks, broken = {}, []
    for row in con.execute('SELECT c.path, c.start, c.end, c.symbol, c.kind, c.text, c.def_line, c.calls, f.text, f.names '
                           'FROM chunks c LEFT JOIN fts f ON f.rowid = c.id ORDER BY c.id'):
        path, start, end, symbol, kind, text, def_line, calls, fts_text, names = row
        if fts_text is None or not fts_text.startswith(text + '\n'):
            broken.append(f'{path}:{start} keyword row missing or not the chunk text')
            extra = ()
        else:
            extra = tuple(sorted(fts_text[len(text) + 1:].split()))
        chunks.setdefault(path, []).append({'lines': (start, end), 'symbol': symbol, 'kind': kind, 'text': text, 'def_line': def_line,
                                            'calls': json.loads(calls), 'names': names, 'extra_words': extra})
    counts = {table: con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0] for table in ('files', 'chunks', 'fts', 'vectors')}
    meta = dict(con.execute('SELECT key, value FROM meta'))
    con.close()
    return files, chunks, counts, meta, broken


def compare(py_db, rs_db, label, problems):
    a_files, a_chunks, a_counts, a_meta, a_broken = dump(py_db)
    b_files, b_chunks, b_counts, b_meta, b_broken = dump(rs_db)
    problems += [f'{label} python: {x}' for x in a_broken[:3]] + [f'{label} rust: {x}' for x in b_broken[:3]]
    if a_meta != b_meta:
        problems.append(f'{label} meta: python {a_meta} rust {b_meta}')
    differing = 0
    for path in sorted(set(a_files) | set(b_files)):
        if a_files.get(path) != b_files.get(path):
            differing += 1
            problems.append(f'{label} files row {path}: python {a_files.get(path)} rust {b_files.get(path)}')
            continue
        mine, theirs = a_chunks.get(path, []), b_chunks.get(path, [])
        if mine == theirs:
            continue
        differing += 1
        if len(mine) != len(theirs):
            show = lambda chunks: [(c['lines'], c['symbol'], c['kind']) for c in chunks][:12]  # noqa: E731
            problems.append(f'{label} {path}: {len(mine)} vs {len(theirs)} chunks; python {show(mine)} rust {show(theirs)}')
            continue
        for x, y in zip(mine, theirs):
            if x != y:
                field = next(k for k in x if x[k] != y[k])
                problems.append(f'{label} {path} chunk {x["lines"]} {x["symbol"]!r}: {field} python {str(x[field])[:300]!r} '
                                f'rust {str(y[field])[:300]!r}')
                break
    py_files = [p for p in a_files if p.lower().endswith(('.py', '.pyw'))]
    unparsed = sum(1 for p in py_files if a_chunks.get(p) and all(c['kind'] == 'block' for c in a_chunks[p]))
    return {'files': a_counts['files'], 'python_files': len(py_files), 'python_files_not_parsed': unparsed, 'chunks': a_counts['chunks'],
            'rust_chunks': b_counts['chunks'], 'fts_rows': [a_counts['fts'], b_counts['fts']], 'differing_files': differing}


def update_check(scratch, problems):
    """Both indexes of a copy of juno/, then a change, a removal and a new file, then both brought up to date."""
    code = scratch / 'update' / 'juno'
    shutil.copytree(REPO / 'juno', code, ignore=shutil.ignore_patterns('__pycache__', 'assets', 'data'))
    root = os.path.realpath(code)
    homes = {side: scratch / f'update-{side}' for side in ('python', 'rust')}
    for home in homes.values():
        home.mkdir()
    python_build(homes['python'], [root])
    rust_build(homes['rust'], [root])
    first = compare(homes['python'] / 'code.sqlite', homes['rust'] / 'code.sqlite', 'update (first)', problems)
    changed = code / 'paths.py'
    changed.write_text(changed.read_text(encoding='utf-8') + '\n\ndef added_later(x):\n    return canonical(x).lower()\n', encoding='utf-8')
    (code / 'startup.py').unlink()
    (code / 'brand_new.py').write_text('class Fresh:\n    def go(self):\n        return self.stop()\n\n    def stop(self):\n        pass\n',
                                       encoding='utf-8')
    python_build(homes['python'], [root])
    rust_build(homes['rust'], [root])
    second = compare(homes['python'] / 'code.sqlite', homes['rust'] / 'code.sqlite', 'update (second)', problems)
    return {'first': first, 'second': second}


def vector_check(scratch, model, problems):
    from rust.parity.meaning_parity import python_app
    python_app(model)
    folder = scratch / 'vectors' / 'code'
    for name in VECTOR_FILES:
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
    root = os.path.realpath(folder)
    homes = {side: scratch / f'vectors-{side}' for side in ('python', 'rust')}
    for home in homes.values():
        home.mkdir()
        (home / 'settings.json').write_text(json.dumps(SETTINGS), encoding='utf-8')
    seconds = {'python': python_build(homes['python'], [root], embed=True), 'rust': rust_build(homes['rust'], [root], embed=True)}
    compare(homes['python'] / 'code.sqlite', homes['rust'] / 'code.sqlite', 'vectors', problems)

    def vectors(home):
        con = sqlite3.connect(home / 'code.sqlite')
        rows = con.execute('SELECT c.path, c.start, c.end, c.symbol, v.vector FROM chunks c JOIN vectors v ON v.id = c.id').fetchall()
        con.close()
        return {tuple(r[:4]): np.frombuffer(r[4], dtype=np.float32) for r in rows}

    a, b = vectors(homes['python']), vectors(homes['rust'])
    if set(a) != set(b):
        problems.append(f'vectors: {len(a)} python vs {len(b)} rust chunks with vectors')
    cosines = [float(a[k] @ b[k] / (np.linalg.norm(a[k]) * np.linalg.norm(b[k]))) for k in a if k in b]
    lowest = min(cosines) if cosines else 0.0
    if lowest < 0.999999:
        problems.append(f'vectors: lowest cosine {lowest}')
    return {'vectors': len(cosines), 'lowest_cosine': lowest, 'seconds': {k: round(v, 1) for k, v in seconds.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--roots', nargs='*')
    parser.add_argument('--model')
    parser.add_argument('--llama')
    parser.add_argument('--show', type=int, default=15)
    parser.add_argument('--no-packages', action='store_true', help="leave out the copy of the installed packages' Python files")
    args = parser.parse_args()
    if not P.EXE.exists():
        sys.exit(f'{P.EXE} not found: run rust\\cargo.cmd build --release')
    roots = args.roots or [str(REPO / 'juno'), str(REPO / 'rust' / 'crates'), sysconfig.get_paths()['stdlib']]
    roots = [os.path.realpath(r) for r in roots]
    scratch = Path(tempfile.mkdtemp(prefix='juno-code-parity-'))
    report, problems = {'roots': roots}, []
    try:
        roots.append(edge_cases(scratch / 'edge' / 'cases'))
        if not args.no_packages:
            roots.append(packages(scratch / 'packages' / 'installed'))
        homes = {side: scratch / side for side in ('python', 'rust')}
        for home in homes.values():
            home.mkdir()
        report['seconds'] = {'python': round(python_build(homes['python'], roots), 1), 'rust': round(rust_build(homes['rust'], roots), 1)}
        report['full'] = compare(homes['python'] / 'code.sqlite', homes['rust'] / 'code.sqlite', 'full', problems)
        report['update'] = update_check(scratch, problems)
        if args.model and args.llama:
            os.environ['JUNO_LLAMA_DIR'] = args.llama
            os.environ['JUNO_EMBED_MODEL'] = args.model
            report['vectors'] = vector_check(scratch, args.model, problems)
        report['problems'] = len(problems)
        print(json.dumps(report, indent=1))
        for line in problems[:args.show]:
            print(' -', line[:1200])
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
