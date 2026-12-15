"""OCR parity: the Python app's OCR (juno/ocr.py on RapidOCR) and the Rust port (juno-rs ocr) on the same files.

    python rust/parity/ocr_parity.py FOLDER_OR_FILE... [--limit N] [--threads N] [--show N]

Reads every picture, video and PDF given (folders are searched) with both, on the CPU with the same thread budget,
the way the OCR layer reads them (extract.extract(path, True, interval, pdf_tables=False)), and compares the passages:
how many files read identically, how close the others are (difflib ratio of the text), and the time each took.
Exits 1 if fewer than --need (default 0.9) of the files read identically. Build first: rust\\cargo.cmd build --release.
Videos need ffmpeg: the script points JUNO_FFMPEG at the one imageio-ffmpeg installed for Python."""
import argparse
import difflib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from juno import extract, ocr  # noqa: E402

EXE = REPO / 'rust' / 'target' / 'release' / 'juno-rs.exe'
SUFFIXES = extract.IMAGE_SUFFIXES | extract.VIDEO_SUFFIXES | {'.pdf'}


def files(targets, limit):
    found = []
    for target in targets:
        path = Path(target)
        if path.is_file():
            found.append(path)
        else:
            found += sorted(p for p in path.rglob('*') if p.suffix.lower() in SUFFIXES and p.is_file())
    return [str(p) for p in found[:limit]]


def python_side(paths, threads):
    ocr.configure('cpu', threads)
    out = {}
    for path in paths:
        began = time.perf_counter()
        try:
            passages = [list(p) for p in extract.extract(path, True, 10, None, None, pdf_tables=False)]
            out[path] = {'passages': passages, 'seconds': time.perf_counter() - began}
        except Exception as error:  # noqa: BLE001 - reported as a result
            out[path] = {'error': str(error)}
    return out


def rust_side(paths, threads):
    import imageio_ffmpeg
    import rapidocr
    env = dict(os.environ, JUNO_OCR_DIR=str(Path(rapidocr.__file__).parent / 'models'), JUNO_FFMPEG=imageio_ffmpeg.get_ffmpeg_exe())
    out = {}
    began = time.perf_counter()
    result = subprocess.run([str(EXE), 'ocr', *paths, '--threads', str(threads)], capture_output=True, text=True,
                            encoding='utf-8', env=env, timeout=7200)
    if result.returncode:
        raise SystemExit(f'juno-rs ocr failed: {result.stderr[-2000:]}')
    for line in result.stdout.splitlines():
        row = json.loads(line)
        out[row.pop('path')] = row
    return out, time.perf_counter() - began


def text_of(result):
    return '\n'.join(p[1] for p in result.get('passages', []))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('targets', nargs='+')
    parser.add_argument('--limit', type=int, default=400)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--show', type=int, default=6)
    parser.add_argument('--need', type=float, default=0.9)
    args = parser.parse_args()
    paths = files(args.targets, args.limit)
    began = time.perf_counter()
    python = python_side(paths, args.threads)
    python_seconds = time.perf_counter() - began
    rust, rust_seconds = rust_side(paths, args.threads)
    same, ratios, differences = 0, [], []
    for path in paths:
        a, b = python.get(path, {}), rust.get(path, {})
        if a.get('passages') == b.get('passages') and ('error' in a) == ('error' in b):
            same += 1
            ratios.append(1.0)
            continue
        ratio = difflib.SequenceMatcher(None, text_of(a), text_of(b)).ratio()
        ratios.append(ratio)
        differences.append((ratio, path, a, b))
    differences.sort(key=lambda d: d[0])
    report = {
        'files': len(paths),
        'identical': same,
        'identical_share': round(same / max(1, len(paths)), 3),
        'mean_text_similarity': round(sum(ratios) / max(1, len(ratios)), 4),
        'below_0.9': sum(1 for r in ratios if r < 0.9),
        'python_seconds': round(python_seconds, 1),
        'rust_seconds': round(rust_seconds, 1),
        'with_text': sum(1 for p in paths if text_of(python.get(p, {}))),
        'errors': {'python': sum('error' in python.get(p, {}) for p in paths), 'rust': sum('error' in rust.get(p, {}) for p in paths)},
    }
    print(json.dumps(report, indent=1))
    for ratio, path, a, b in differences[:args.show]:
        print(f'\n--- {ratio:.3f} {path}')
        if 'error' in a or 'error' in b:
            print('  python error:', a.get('error'), '| rust error:', b.get('error'))
        for line in list(difflib.unified_diff(text_of(a).splitlines(), text_of(b).splitlines(), 'python', 'rust', lineterm='', n=0))[:12]:
            print('  ' + line)
    return 0 if report['identical_share'] >= args.need else 1


if __name__ == '__main__':
    sys.exit(main())
