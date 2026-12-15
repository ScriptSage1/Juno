"""MCP server parity: the same JSON-RPC messages to the Python server and the Rust one (juno-rs --mcp), every reply compared.

    python rust/parity/mcp_parity.py --home DATA_FOLDER --model EMBEDDINGGEMMA.gguf --llama LLAMA_DIR [--queries 120]

DATA_FOLDER is an indexed Juno data folder with vectors. It is copied twice (one copy per server, so each writes its
own consent file and call log). A code index is built by the Python app from a copy of this repository's juno folder
and the Rust core's sources, with vectors, and copied likewise. Search by meaning runs on the CPU.

Sent: the handshake, tools/list, ping, notifications, malformed messages and unknown methods; search_files with
plain, limited, kind-, date- and file-narrowed queries; read_passage from a found passage, a page, a line, and paths
outside the tracked folders or missing; search_code by behaviour, symbol name and path; bad arguments of every kind;
and a client the user refused. The Python server runs in this process (so the stand-in model can be patched in), the
Rust one as a real stdio subprocess. Compared: every reply (the text payloads parsed as JSON) and the call logs
(without time and ms). Exits 1 if anything differs. Build first: rust\\cargo.cmd build --release."""
import argparse
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rust.parity import index_parity as P  # noqa: E402
from rust.parity.search_parity import make_queries  # noqa: E402
from rust.parity.meaning_parity import MEANING, python_app  # noqa: E402

CODE_QUERIES = ['where are chats saved to disk', 'split an identifier into words', 'IndexBusy', 'Index.search', '_embed_missing',
                'reciprocal rank fusion', 'start the llama server', 'what calls read_excerpt', 'CitationStream', 'proof check of an answer',
                'message box asking for consent', 'parse a date', 'keyword ranks with bm25', 'tie the server to its owner', 'run()',
                'how is the call log rotated', 'search_files', 'graph of callers', 'normcase', 'zzqx nothing matches here']


def unwrap(reply):
    """The reply with each text payload parsed (Python and Rust space JSON the same way, but compare meaning)."""
    reply = json.loads(json.dumps(reply))
    for item in (reply.get('result') or {}).get('content') or []:
        try:
            item['text'] = json.loads(item['text'])
        except (ValueError, TypeError):
            pass
    return reply


def first_difference(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in list(a) + [k for k in b if k not in a]:
            if k not in a or k not in b:
                return f'{path}.{k}: only in {"rust" if k in b else "python"}'
            found = first_difference(a[k], b[k], f'{path}.{k}')
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f'{path}[{i}]')
            if found:
                return found
        return f'{path}: {len(a)} vs {len(b)} items' if len(a) != len(b) else None
    return None if a == b else f'{path}: python {str(a)[:240]!r} rust {str(b)[:240]!r}'


def build_code_index(scratch, home, model):
    """code.sqlite built by the Python app from a copy of juno/ and the Rust core's sources, with vectors."""
    from juno import ai, code_search, config
    python_app(model)
    code = scratch / 'code'
    shutil.copytree(REPO / 'juno', code / 'juno', ignore=shutil.ignore_patterns('__pycache__', 'assets', 'data'))
    shutil.copytree(REPO / 'rust' / 'crates' / 'juno-core' / 'src', code / 'core')
    files = [(str(p), p.stat()) for p in sorted(code.rglob('*')) if p.is_file()]
    index = code_search.CodeIndex(home / 'code.sqlite')
    index.update_root(str(code), files)
    settings = config.load(home, retire=False)
    index.embed_missing(ai.Embedder(settings))
    stats = index.stats()
    index.close()
    return code, stats


def messages(db, code, queries, rng):
    """(description, message) pairs, in order."""
    con = sqlite3.connect(db)
    files = [p for (p,) in con.execute("SELECT path FROM files WHERE status='ok' ORDER BY path")]
    paged = [p for (p,) in con.execute("SELECT DISTINCT path FROM segments WHERE location LIKE '%\"page\"%' ORDER BY path")]
    lined = con.execute("SELECT path, location FROM segments WHERE location LIKE '%\"line\"%' ORDER BY id LIMIT 40").fetchall()
    times = sorted(m for (m,) in con.execute("SELECT mtime_ns FROM files WHERE status='ok'"))
    con.close()
    day = lambda ns: time.strftime('%Y-%m-%d', time.localtime(ns / 1e9))
    middle = times[len(times) // 2] if times else 0
    out, ident = [], [10]

    def call(name, arguments, note=''):
        ident[0] += 1
        out.append((f'{name} {note or json.dumps(arguments)[:80]}',
                    {'jsonrpc': '2.0', 'id': ident[0], 'method': 'tools/call', 'params': {'name': name, 'arguments': arguments}}))

    out += [('initialize', {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
                            'params': {'protocolVersion': '2025-03-26', 'clientInfo': {'name': 'parity\tclient ', 'version': '1.2'}}}),
            ('initialized', {'jsonrpc': '2.0', 'method': 'notifications/initialized'}),
            ('tools/list', {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'}),
            ('ping', {'jsonrpc': '2.0', 'id': 3, 'method': 'ping', 'params': None}),
            ('unknown method', {'jsonrpc': '2.0', 'id': 4, 'method': 'resources/list'}),
            ('bad params', {'jsonrpc': '2.0', 'id': 5, 'method': 'tools/call', 'params': [1]}),
            ('no jsonrpc', {'id': 6, 'method': 'ping'}),
            ('not an object', [1, 2]),
            ('a reply from the client', {'jsonrpc': '2.0', 'id': 7, 'result': {}}),
            ('method not text', {'jsonrpc': '2.0', 'id': 8, 'method': 5}),
            ('unknown tool', {'jsonrpc': '2.0', 'id': 9, 'method': 'tools/call', 'params': {'name': 'delete_files', 'arguments': {}}}),
            ('arguments not an object', {'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call', 'params': {'name': 'search_files', 'arguments': 'x'}})]
    for arguments in ({}, {'query': ''}, {'query': '  '}, {'query': 5}, {'query': 'x' * 501}, {'query': 'a', 'limit': 0},
                      {'query': 'a', 'limit': 21}, {'query': 'a', 'limit': 2.5}, {'query': 'a', 'limit': True}, {'query': 'a', 'extra': 1, 'more': 2},
                      {'query': 'a', 'kinds': 'pdfs'}, {'query': 'a', 'kinds': ['books']}, {'query': 'a', 'modified_after': 'last week'},
                      {'query': 'a', 'modified_before': 20250101}, {'query': 'a\x00b'}):
        call('search_files', arguments)
    for arguments in ({}, {'path': ''}, {'path': files[0], 'page': 0}, {'path': files[0], 'max_chars': 100}, {'path': files[0], 'segment_id': 'x'},
                      {'path': files[0], 'bogus': True}, {'path': 'C:\\Windows\\win.ini'}, {'path': str(Path(files[0]).with_name('no_such_file.txt'))}):
        call('read_passage', arguments)
    for query in queries:
        call('search_files', {'query': query})
        r = rng.random()
        if r < 0.15:
            call('search_files', {'query': query, 'limit': rng.randint(1, 20)})
        elif r < 0.3:
            call('search_files', {'query': query, 'kinds': rng.sample(['documents', 'pdfs', 'slides', 'spreadsheets', 'images', 'videos', 'text'], 2)})
        elif r < 0.4 and times:
            call('search_files', {'query': query, 'modified_after': day(middle)})
        elif r < 0.5 and times:
            call('search_files', {'query': query, 'modified_before': day(middle), 'limit': 20})
        elif r < 0.55 and times:
            stamp = time.strftime('%Y-%m-%dT%H:%M', time.localtime(middle / 1e9))
            call('search_files', {'query': query, 'modified_after': stamp + 'Z', 'modified_before': stamp[:10] + ' 23:59:59'})
        elif r < 0.7 and files:
            call('search_files', {'query': query, 'path': rng.choice(files)})
    for path in paged[:15]:
        call('read_passage', {'path': path, 'page': 2, 'max_chars': 1500})
    for path, location in lined[:15]:
        line = json.loads(location).get('line', 1)
        call('read_passage', {'path': path, 'line': line + 1})
    for path in files[:: max(1, len(files) // 25)]:
        call('read_passage', {'path': path, 'max_chars': rng.choice([200, 900, 4000, 8000])})
    for query in CODE_QUERIES:
        call('search_code', {'query': query})
    for query in CODE_QUERIES[:8]:
        call('search_code', {'query': query, 'limit': 3, 'path': rng.choice(['core', 'juno/', 'core\\mcp', 'index'])})
    call('search_code', {'query': 'x', 'path': 'a' * 2049})
    call('search_code', {'query': 'x', 'unknown': 1})
    return out


def found_segments(reply):
    """[(path, segment_id)] from a search_files reply (read_passage cases follow from them)."""
    try:
        return [(r['path'], r['segment_id']) for r in reply['result']['content'][0]['text']['results']]
    except (KeyError, TypeError, IndexError):
        return []


class Rust:
    def __init__(self, home):
        self.process = subprocess.Popen([str(P.EXE), '--mcp', '--home', str(home)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, encoding='utf-8')

    def send(self, message, expect_reply):
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + '\n')
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline()) if expect_reply else None

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=60)


def log(home):
    entries = []
    for line in (home / 'mcp_calls.jsonl').read_text(encoding='utf-8').splitlines():
        entry = json.loads(line)
        entry.pop('time', None)
        entry.pop('ms', None)
        entries.append(entry)
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--home', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--llama', required=True)
    parser.add_argument('--queries', type=int, default=120)
    parser.add_argument('--show', type=int, default=10)
    args = parser.parse_args()
    os.environ['JUNO_LLAMA_DIR'] = args.llama
    os.environ['JUNO_EMBED_MODEL'] = args.model
    scratch = Path(tempfile.mkdtemp(prefix='juno-mcp-parity-'))
    report, problems = {}, []
    rust = None
    try:
        base = scratch / 'base'
        base.mkdir()
        shutil.copy2(Path(args.home) / 'index.sqlite', base / 'index.sqlite')
        settings = json.loads((Path(args.home) / 'settings.json').read_text(encoding='utf-8'))
        settings.update(embed_device='cpu', search_on_gpu=False, picture_search=False, ocr_enabled=False, setup_done=True, code_search=True)
        (base / 'settings.json').write_text(json.dumps(settings), encoding='utf-8')
        started = time.perf_counter()
        code, stats = build_code_index(scratch, base, args.model)
        report['code_index'] = dict(stats, seconds=round(time.perf_counter() - started, 1))
        from juno import config, mcp_server, runtime
        homes = {}
        for side in ('python', 'rust'):
            homes[side] = scratch / side
            shutil.copytree(base, homes[side], ignore=shutil.ignore_patterns('run', 'logs', '*.tmp'))
            mcp_server.set_allowed(homes[side], 'parity\tclient'.replace('\t', ''), True)  # the name as both servers clean it
            mcp_server.set_allowed(homes[side], 'refused tool', False)
        python_app(args.model)
        server = mcp_server.Server(config.load(homes['python'], retire=False), ask=lambda name: None)
        rust = Rust(homes['rust'])
        rng = random.Random(11)
        queries = MEANING + make_queries(base / 'index.sqlite', args.queries)
        plan = messages(base / 'index.sqlite', code, queries, rng)
        plan += [('refused client', {'jsonrpc': '2.0', 'id': 99990, 'method': 'initialize', 'params': {'clientInfo': {'name': 'refused tool'}}}),
                 ('refused call', {'jsonrpc': '2.0', 'id': 99991, 'method': 'tools/call', 'params': {'name': 'search_files', 'arguments': {'query': 'tax'}}})]
        compared = differ = 0
        timings = {'python': 0.0, 'rust': 0.0}
        queue, at = list(plan), 0
        while at < len(queue):
            description, message = queue[at]
            at += 1
            # no reply is due to a notification or to a reply from the client
            expect = isinstance(message, list) or ('id' in message and not ('result' in message and 'method' not in message))
            t = time.perf_counter()
            mine = server.handle(message) if isinstance(message, dict) else mcp_server.Server._error(None, -32600, 'Invalid request')
            timings['python'] += time.perf_counter() - t
            t = time.perf_counter()
            theirs = rust.send(message, expect)
            timings['rust'] += time.perf_counter() - t
            compared += 1
            if mine is None and theirs is None:
                continue
            a, b = unwrap(mine) if mine else None, unwrap(theirs) if theirs else None
            found = first_difference(a, b)
            if found:
                differ += 1
                problems.append(f'{description}: {found}')
            segments = found_segments(a) if description.startswith('search_files') and a else []
            if segments and rng.random() < 0.3:
                path, segment = rng.choice(segments)
                queue.insert(at, (f'read_passage segment {segment}', {'jsonrpc': '2.0', 'id': 50000 + compared, 'method': 'tools/call',
                                                                       'params': {'name': 'read_passage', 'arguments': {'path': path, 'segment_id': segment}}}))
        rust.close()
        rust = None
        logs = log(homes['python']), log(homes['rust'])
        log_differ = sum(1 for x, y in zip(*logs) if x != y) + abs(len(logs[0]) - len(logs[1]))
        if log_differ:
            pair = next(((x, y) for x, y in zip(*logs) if x != y), None)
            problems.append(f'call log: {log_differ} entries differ, first {pair}')
        report.update(messages=compared, differing=differ, call_log_entries=len(logs[0]), call_log_differing=log_differ,
                      python_seconds=round(timings['python'], 2), rust_seconds=round(timings['rust'], 2))
        print(json.dumps(report, indent=1))
        for line in problems[:args.show]:
            print(' -', line[:900])
        sys.exit(1 if problems else 0)
    finally:
        if rust is not None:
            rust.process.kill()
        try:
            from juno import runtime
            runtime.stop_all()
        except Exception:
            pass
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
