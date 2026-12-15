"""Ask Juno parity: retrieval, prompts, the answer check, citation streaming and whole answers, Python vs Rust.

    python rust/parity/ask_parity.py --home DATA_FOLDER --model EMBEDDINGGEMMA.gguf --llama LLAMA_DIR [--queries 150]

DATA_FOLDER is an indexed Juno data folder with vectors (it is copied; the copy is used). Search by meaning runs on
the CPU through one search server both apps share.

1. Sources: for each question both apps retrieve (keyword + meaning, fused), choose and grow the sources and build
   the messages for the model. Compared: the ranked candidates, the sources and the messages, exactly.
2. Proof: answers made up from those sources (right, wrong, missing and invalid citations, changed numbers, cut
   sentences, bullets, headings, "not in your files" lines, a Beyond section, a leaked SEARCH line), plus hand-written
   ones with dates, money, codes and times, checked by proof.check in both apps. Compared: everything but the time.
3. Stream: those answers with citations written the ways models write them ([1, 2], [S3], 【4】, [1-3], [^2]),
   cut into random tokens and cleaned by CitationStream. Compared: every piece shown and the numbers used.
4. Answers: rag.ask in both apps against a local mock of an OpenAI-compatible server that answers from the sources it
   is sent (deterministically), sometimes asks to search again, and rewrites follow-up questions. Compared: the
   answer, citations, flags, refusal, query and searches.

Prints a summary and the first differences; exits 1 if anything differs. Build first: rust\\cargo.cmd build --release."""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rust.parity import index_parity as P  # noqa: E402
from rust.parity.search_parity import make_queries  # noqa: E402
from rust.parity.meaning_parity import MEANING, python_app  # noqa: E402

SOURCE = re.compile(r'<source id="(\d+)" file="([^"]*)" location="([^"]*)">\n(.*?)\n</source>', re.S)


# ------------------------------------------------------------- mock server
def mock_reply(messages):
    """A deterministic reply to a chat request, from the sources in its last message."""
    system = messages[0]['content'] if messages and messages[0]['role'] == 'system' else ''
    last = messages[-1]['content']
    seed = zlib.crc32(last.encode('utf-8'))
    rng = random.Random(seed)
    if system.startswith('Rewrite the user'):
        said = re.search(r"User's last message: (.*)\n", last)
        return f'Standalone query: "{(said.group(1) if said else "").strip()} details"'
    if 'Reply briefly and warmly' in system:
        return 'You are welcome! Ask me anything about your files.'
    sources = SOURCE.findall(last)
    if 'SEARCH:' in system and sources and seed % 4 == 0:
        words = [w for w in re.findall(r'[A-Za-z]{5,}', sources[0][3])][:4]
        return f'SEARCH: {" ".join(words[:2]) or "notes"}; {sources[0][1].rsplit(".", 1)[0]}\n'
    if not sources:
        return 'Your files don’t mention this.'
    lines = []
    for number, _, _, text in sources[:3]:
        pieces = [p.strip() for p in re.split(r'(?<=[.!?])\s+|\n', text) if len(p.strip()) > 20]
        if not pieces:
            continue
        sentence = rng.choice(pieces)[:220].rstrip('.')
        cite = number if rng.random() > 0.2 else str(int(number) % len(sources) + 1)
        lines.append(f'{sentence} [{cite}].')
    if rng.random() < 0.3:
        lines.append('The total was 987654 [1].')
    if rng.random() < 0.2:
        lines.insert(0, 'Your files don’t mention everything you asked.')
    if rng.random() < 0.3:
        lines = ['- ' + line for line in lines]
    return '\n'.join(lines) if lines else 'Your files don’t mention this.'


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        reply = mock_reply(body['messages'])
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        rng = random.Random(zlib.crc32(reply.encode('utf-8')))
        at = 0
        while at < len(reply):
            size = rng.randint(1, 9)
            chunk = reply[at:at + size]
            at += size
            self.wfile.write(f'data: {json.dumps({"choices": [{"delta": {"content": chunk}}]})}\n\n'.encode('utf-8'))
        self.wfile.write(b'data: [DONE]\n\n')

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": [{"id": "mock"}]}')


# --------------------------------------------------------------- the cases
def made_up_answers(rng, question, sources):
    """Answers a model might write about ``sources``, right and wrong."""
    picked = []
    for s in sources[:4]:
        pieces = [p.strip() for p in re.split(r'(?<=[.!?])\s+|\n', s['text']) if len(p.strip()) > 20]
        if pieces:
            picked.append((s['n'], rng.choice(pieces)[:240]))
    numbers = [s['n'] for s in sources]
    out = []
    for n, sentence in picked:
        r = rng.random()
        cite = n
        if r < 0.15 and len(numbers) > 1:
            cite = rng.choice([x for x in numbers if x != n])
        elif r < 0.22:
            cite = None
        elif r < 0.27:
            cite = 99
        if rng.random() < 0.2:
            sentence = re.sub(r'\d+', lambda m: str(int(m.group()) + 7), sentence, count=1)
        if rng.random() < 0.15:
            words = sentence.split()
            sentence = ' '.join(words[:max(3, len(words) // 2)])
        sentence = sentence.rstrip('.!?')
        if cite is None:
            out.append(sentence + '.')
        elif rng.random() < 0.7:
            out.append(f'{sentence} [{cite}].')
        else:
            out.append(f'{sentence}. [{cite}]')
    if rng.random() < 0.3:
        out = ['- ' + line for line in out]
    if rng.random() < 0.2:
        out.insert(0, '**Summary**')
    if rng.random() < 0.15:
        out.append('Your files don’t mention the exact date.')
    if rng.random() < 0.1:
        out.append('\n**Beyond your files**\nThis is general knowledge [1].')
    if rng.random() < 0.05:
        out.append('SEARCH: more; words')
    answer = '\n'.join(out)
    if rng.random() < 0.04:
        answer = 'Your files don’t mention this.'
    return answer


def source(n, text, name='notes.txt', label='lines 1–3'):
    return {'n': n, 'text': text, 'filename': name, 'label': label, 'location': label, 'parts': [(text, {'line': 1, 'end_line': 3})]}


HAND = [
    ('What was invoiced?', 'Invoice INV-2024-0117 came to $4.2M on 14 March 2025 [1]. It was paid in Q3 2024 [2].',
     [source(1, 'Invoice INV-2024-0117: total 4,200,000 USD, dated 2025-03-14.'), source(2, 'Paid during Q3 of 2024 by wire.')]),
    ('When is the call?', 'The call is at 3:30 pm [1]. Contact r.patel@example.com or +1 (555) 123-4567 [1].',
     [source(1, 'Weekly call 15:30 with R. Patel (r.patel@example.com, 555.123.4567).')]),
    ('How many rooms?', 'There are three rooms [1]. Each costs 1,250.00 [2]. The rise was 12% [2].',
     [source(1, 'We booked 3 rooms near the station.'), source(2, 'Price per room: 1250. Prices went up 12 per cent this year.')]),
    ('Which file?', 'See report_final.pdf for details [1]. Dr. Smith wrote it, e.g. the intro. It runs 940.000 words [1].',
     [source(1, 'report_final.pdf by Dr. Smith. Length 940000 words.')]),
    ('Renewal?', 'The renewal is in January 2027 [1]. It costs 40 [2][1].', [source(1, 'The 2027 renewal happens in January.'), source(2, 'Fee: forty euros.')]),
    ('Nothing', 'I could not find anything about pets in your files.', [source(1, 'Cats and dogs are not mentioned here.')]),
    ('Codes', '- Part B12 ships Friday [1].\n- Order No. DN-30981 is late [3].\n\nBeyond your files\nShipping often slips.',
     [source(1, 'Part B12: ships Friday.'), source(2, 'x'), source(3, 'Order No. DN-30981 delayed.')]),
]

STYLES = [lambda ns: '[' + ', '.join(map(str, ns)) + ']', lambda ns: ''.join(f'[S{n}]' for n in ns), lambda ns: ''.join(f'【{n}】' for n in ns),
          lambda ns: f'[{ns[0]}-{ns[-1]}]', lambda ns: ''.join(f'[^{n}]' for n in ns), lambda ns: ''.join(f'[source {n}]' for n in ns),
          lambda ns: ''.join(f'[{n}]' for n in ns)]


def stream_case(rng, answer, valid):
    text = re.sub(r'(?:\[\d+\])+', lambda m: ' ' + rng.choice(STYLES)([int(x) for x in re.findall(r'\d+', m.group())]), answer)
    if rng.random() < 0.3:
        text += ' Use array[0] here [1] [1].'
    tokens, at = [], 0
    while at < len(text):
        size = rng.randint(1, 8)
        tokens.append(text[at:at + size])
        at += size
    return {'valid': valid, 'tokens': tokens}


def rust(args, home, cases=None):
    out = subprocess.run([str(P.EXE), *args, '--home', str(home)], input=json.dumps(cases) if cases is not None else None,
                         capture_output=True, text=True, encoding='utf-8')
    if out.returncode:
        sys.exit(f'juno-rs {args[0]} failed:\n{out.stderr}')
    return [json.loads(line) for line in out.stdout.splitlines() if line.strip()]


def plain_json(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def same(a, b, tolerance=1e-6):
    """Equal, floats within ``tolerance``."""
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tolerance
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, tolerance) for x, y in zip(a, b))
    return a == b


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
    return None if same(a, b) else f'{path}: python {str(a)[:200]!r} rust {str(b)[:200]!r}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--home', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--llama', required=True)
    parser.add_argument('--queries', type=int, default=150)
    parser.add_argument('--show', type=int, default=8)
    args = parser.parse_args()
    os.environ['JUNO_LLAMA_DIR'] = args.llama
    os.environ['JUNO_EMBED_MODEL'] = args.model
    scratch = Path(tempfile.mkdtemp(prefix='juno-ask-parity-'))
    server = ThreadingHTTPServer(('127.0.0.1', 0), Mock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    report, problems = {}, []
    try:
        home = scratch / 'home'
        home.mkdir()
        shutil.copy2(Path(args.home) / 'index.sqlite', home / 'index.sqlite')
        settings_data = json.loads((Path(args.home) / 'settings.json').read_text(encoding='utf-8'))
        settings_data.update(embed_device='cpu', search_on_gpu=False, picture_search=False, ocr_enabled=False, setup_done=True,
                             provider='compatible', model='mock', compatible_base_url=f'http://127.0.0.1:{server.server_port}/v1',
                             save_chat_history=False)
        (home / 'settings.json').write_text(json.dumps(settings_data), encoding='utf-8')
        ai, config, index = python_app(args.model)
        from juno import proof, providers, rag
        settings = config.load(home, retire=False)
        idx, embedder = index.Index(settings), ai.Embedder(settings)
        provider = providers.for_settings(settings)
        rng = random.Random(7)

        # 1. sources and messages
        queries = MEANING + make_queries(home / 'index.sqlite', args.queries)
        files = [p for (p,) in idx._reader().execute("SELECT path FROM files WHERE status='ok' ORDER BY path")]
        cases = []
        for number, query in enumerate(queries):
            case = {'question': query, 'kind': rng.choice(['local', 'compatible', 'claude_code'])}
            if number % 7 == 3:
                case['searches'] = [w for w in queries[(number + 1) % len(queries)].split()[:2]] and [queries[(number + 1) % len(queries)]]
            if number % 11 == 5 and files:
                case['scope'] = rng.choice(files)
            if number % 5 == 1:
                case['history'] = [{'role': 'user', 'content': 'earlier question'}, {'role': 'assistant', 'content': 'An answer [1].\n\nBeyond your files\nmore'}]
                case['query'] = query + ' rewritten'
            cases.append(case)
        py_sources = []
        for case in cases:
            question, query = case['question'], case.get('query', case['question'])
            ranked, _, retrieved = rag.gather(idx, [query] + case.get('searches', []), embedder, None, case.get('scope'))
            kind = case['kind']
            sources = rag.build_sources(idx, rag.choose(idx, ranked, case.get('scope')), int(rag.BUDGETS.get(kind, 6000) * rag.CHARS_PER_TOKEN))
            messages = rag.build_messages(question, sources, case.get('history', []), False, case.get('scope'), query, can_search=bool(sources))
            py_sources.append({'retrieved': retrieved, 'ranked': [[c['segment_id'], c['relevance']] for c in ranked],
                               'sources': plain_json(sources), 'messages': messages})
        rs_sources = rust(['sources'], home, cases)
        differ = 0
        for case, mine, theirs in zip(cases, py_sources, rs_sources):
            theirs['sources'] = [{k: v for k, v in s.items()} for s in theirs['sources']]
            found = first_difference(mine, theirs)
            if found:
                differ += 1
                problems.append(f'sources {case["question"]!r}: {found}')
        report['sources'] = {'questions': len(cases), 'with_sources': sum(1 for s in py_sources if s['sources']), 'differing': differ}

        # 2. proof
        proof_cases = []
        for case, found in zip(cases, py_sources):
            if found['sources']:
                proof_cases.append({'question': case['question'], 'answer': made_up_answers(rng, case['question'], found['sources']),
                                    'sources': found['sources']})
        for question, answer, sources in HAND:
            proof_cases.append({'question': question, 'answer': answer, 'sources': plain_json(sources)})
        py_checked = []
        for case in proof_cases:
            by_number = {s['n']: dict(s, parts=[tuple(p) for p in s['parts']]) for s in case['sources']}
            checked = proof.check(case['answer'], by_number, case['question'])._asdict()
            checked['proof'] = dict(checked['proof'])
            checked['proof'].pop('ms')
            py_checked.append(plain_json(checked))
        rs_checked = rust(['proof'], home, proof_cases)
        differ = refused = flagged = 0
        for case, mine, theirs in zip(proof_cases, py_checked, rs_checked):
            theirs['proof'].pop('ms')
            refused += bool(mine['refused'])
            flagged += bool(mine['flags'])
            found = first_difference(mine, theirs)
            if found:
                differ += 1
                problems.append(f'proof {case["answer"][:80]!r}: {found}')
        report['proof'] = {'answers': len(proof_cases), 'refused': refused, 'with_flags': flagged, 'differing': differ}

        # 3. citation streaming
        stream_cases = [stream_case(rng, c['answer'], [s['n'] for s in c['sources']]) for c in proof_cases]
        differ = 0
        rs_streams = rust(['stream'], home, stream_cases)
        for case, theirs in zip(stream_cases, rs_streams):
            stream = rag.CitationStream(case['valid'])
            pieces = [stream.feed(t) for t in case['tokens']] + [stream.finish()]
            mine = {'pieces': pieces, 'text': stream.text, 'used': stream.used}
            found = first_difference(mine, theirs)
            if found:
                differ += 1
                problems.append(f'stream {"".join(case["tokens"])[:80]!r}: {found}')
        report['stream'] = {'answers': len(stream_cases), 'differing': differ}

        # 4. whole answers through the mock server
        asks = []
        for number, query in enumerate(queries[:60]):
            case = {'question': query}
            if number % 6 == 2:
                case['history'] = [{'role': 'user', 'content': queries[number - 1]}, {'role': 'assistant', 'content': 'It was in the report [1].'}]
                case['question'] = 'and the second one?'
            if number % 9 == 4 and files:
                case['scope'] = rng.choice(files)
            asks.append(case)
        asks += [{'question': 'thanks!'}, {'question': 'zzqx unrelated words qqq'}]
        py_answers = []
        for case in asks:
            try:
                result = rag.ask(idx, settings, case['question'], case.get('history', []), provider=provider, embedder=embedder,
                                 reranker=None, only_path=case.get('scope'))
            except Exception as error:  # noqa: BLE001
                result = {'error': str(error)}
            py_answers.append(plain_json(result))
        rs_answers = rust(['ask-batch'], home, asks)
        keys = ('answer', 'refused', 'unverified_text', 'query', 'rewritten', 'searched', 'grounded', 'beyond', 'small_talk', 'error')
        differ = searched = rewritten = 0
        for case, mine, theirs in zip(asks, py_answers, rs_answers):
            searched += bool(mine.get('searched'))
            rewritten += bool(mine.get('rewritten'))
            left = {k: mine.get(k) for k in keys if mine.get(k) not in (None, False, [], '')}
            right = {k: theirs.get(k) for k in keys if theirs.get(k) not in (None, False, [], '')}
            left['citations'] = [[c['number'], c['path'], c['location'], c['label'], c['highlight']] for c in mine.get('citations', [])]
            right['citations'] = [[c['number'], c['path'], c['location'], c['label'], c['highlight']] for c in theirs.get('citations', [])]
            left['flags'] = mine.get('flags') or []
            right['flags'] = theirs.get('flags') or []
            left['offered'] = [s['path'] for s in mine.get('offered', [])]
            right['offered'] = [s['path'] for s in theirs.get('offered', [])]
            found = first_difference(left, right)
            if found:
                differ += 1
                problems.append(f'ask {case["question"]!r}: {found}')
        report['answers'] = {'questions': len(asks), 'searched_again': searched, 'rewritten': rewritten, 'differing': differ}
        idx.close()
        print(json.dumps(report, indent=1))
        for line in problems[:args.show]:
            print(' -', line[:700])
        sys.exit(1 if problems else 0)
    finally:
        server.shutdown()
        try:
            from juno import runtime
            runtime.stop_all()
        except Exception:
            pass
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
