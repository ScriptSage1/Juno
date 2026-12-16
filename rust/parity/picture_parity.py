"""Picture vector parity: the picture layer (layer 5) of the Python app and the Rust core, through the same llama.cpp.

    python rust/parity/picture_parity.py --folder FOLDER --model EMBEDDINGGEMMA.gguf --projector MMPROJ.gguf --llama LLAMA_DIR

Indexes FOLDER (pictures, videos, scanned PDFs) with each app in its own scratch data folder, picture vectors
included, on the CPU (OCR off, so only the picture layer differs from index_parity's), and compares:
  * the picture passages: the same files, frames and locations (video keyframes' seconds, PDF pages);
  * each picture vector (cosine similarity between the two apps' vectors of the same frame): mean at least 0.995 and
    none below 0.97. Not 1.0: the JPEGs differ by about 0.1/255 per pixel (Pillow's libjpeg-turbo against Rust's
    jpeg-encoder), and the model is that sensitive on some pictures (a mostly white receipt: 0.976). Batches are not
    a cause: a picture's vector is the same alone or in any slot of a batch.
  * the picture layer rows.
Then each app updates the other's index, which must embed nothing again, and a copy of a picture added to the Rust
index must come from the cache. Rust runs first, so it starts its own index server with the picture projector.
--model and --projector may be any build of EmbeddingGemma 2 and its projector (Python is told they are Juno's).
Exits 1 if anything differs. Build first: rust\\cargo.cmd build --release."""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from rust.parity import index_parity as P  # noqa: E402


def settings_file(home, folders):
    home.mkdir(parents=True, exist_ok=True)
    (home / 'settings.json').write_text(json.dumps({'tracked_folders': folders, 'ocr_enabled': False, 'code_search': False,
                                                    'setup_done': True, 'embed_device': 'cpu', 'search_on_gpu': False,
                                                    'picture_search': True}), encoding='utf-8')


def python_update(home, model, projector):
    from juno import ai, config, index, models
    models.find = lambda key, home=None: Path(model) if key == 'embed-text' else Path(projector) if key == 'embed-pictures' else None
    settings = config.load(home, retire=False)
    idx = index.Index(settings)
    idx._read_pdf_tables = lambda *args, **kwargs: False  # not in the Rust indexer yet
    started = time.perf_counter()
    summary = idx.update(embedder=ai.Embedder(settings))
    seconds = time.perf_counter() - started
    idx.close()
    return summary, seconds


def rust_update(home, env):
    started = time.perf_counter()
    out = subprocess.run([str(P.EXE), 'index', '--quiet', '--home', str(home)], capture_output=True, text=True, encoding='utf-8', env=env)
    if out.returncode:
        sys.exit(f'juno-rs index failed:\n{out.stderr}')
    return json.loads(out.stdout), time.perf_counter() - started


def pictures(db):
    con = sqlite3.connect(db)
    found = {(p, o): (json.loads(loc), np.frombuffer(v, dtype=np.float32)) for p, o, loc, v in con.execute(
        "SELECT s.path, s.ord, s.location, v.vector FROM segments s JOIN vectors v ON v.segment_id = s.id WHERE s.kind = 'picture'")}
    layers = {p: (sig, status, detail) for p, sig, status, detail in con.execute(
        "SELECT path, signature, status, detail FROM layers WHERE layer = 'picture'")}
    con.close()
    return found, layers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', required=True, action='append')
    parser.add_argument('--model', required=True)
    parser.add_argument('--projector', required=True)
    parser.add_argument('--llama', required=True)
    parser.add_argument('--show', type=int, default=8)
    args = parser.parse_args()
    import imageio_ffmpeg
    os.environ['JUNO_LLAMA_DIR'] = args.llama
    env = dict(os.environ, JUNO_EMBED_MODEL=args.model, JUNO_PICTURE_MODEL=args.projector, JUNO_FFMPEG=imageio_ffmpeg.get_ffmpeg_exe())
    scratch = Path(tempfile.mkdtemp(prefix='juno-picture-parity-'))
    report, problems = {}, []
    try:
        py_home, rs_home = scratch / 'python', scratch / 'rust'
        settings_file(py_home, args.folder)
        settings_file(rs_home, args.folder)
        rs_summary, report['rust_seconds'] = rust_update(rs_home, env)
        py_summary, report['python_seconds'] = python_update(py_home, args.model, args.projector)
        report['pictures_embedded'] = {'python': py_summary['pictures_embedded'], 'rust': rs_summary['pictures_embedded']}
        report['warnings'] = {'python': py_summary['warnings'], 'rust': rs_summary['warnings']}
        (pv, pl), (rv, rl) = pictures(py_home / 'index.sqlite'), pictures(rs_home / 'index.sqlite')
        for key in sorted(set(pv) | set(rv)):
            if key not in pv or key not in rv:
                problems.append(f'picture {key}: only in {"python" if key in pv else "rust"}')
            elif pv[key][0] != rv[key][0]:
                problems.append(f'picture {key}: location python {pv[key][0]} rust {rv[key][0]}')
        cosines = sorted((float(pv[k][1] @ rv[k][1]), k) for k in pv if k in rv)
        report['vectors'] = {'python': len(pv), 'rust': len(rv), 'lowest_cosine': round(cosines[0][0], 6) if cosines else None,
                             'mean_cosine': round(sum(c for c, _ in cosines) / len(cosines), 6) if cosines else None,
                             'below_0.99': sum(1 for c, _ in cosines if c < 0.99)}
        report['lowest'] = [(round(c, 4), Path(k[0]).name, k[1]) for c, k in cosines[:5]]
        if not cosines or len(pv) != len(rv) or cosines[0][0] < 0.97 or report['vectors']['mean_cosine'] < 0.995:
            problems.append(f"vectors: {report['vectors']}")
        for path in sorted(set(pl) | set(rl)):
            if pl.get(path, (None,))[:2] != rl.get(path, (None,))[:2] or pl.get(path, (0, 0, None))[2] != rl.get(path, (0, 0, None))[2]:
                problems.append(f'layer {Path(path).name}: python {pl.get(path)} rust {rl.get(path)}')

        # each app updates the other's index: nothing to embed again
        cross_py, cross_rs = scratch / 'cross_python', scratch / 'cross_rust'
        shutil.copytree(rs_home, cross_py, ignore=shutil.ignore_patterns('run', 'logs'))
        shutil.copytree(py_home, cross_rs, ignore=shutil.ignore_patterns('run', 'logs'))
        again_py, _ = python_update(cross_py, args.model, args.projector)
        again_rs, _ = rust_update(cross_rs, env)
        report['python_on_rust_index'] = again_py['pictures_embedded']
        report['rust_on_python_index'] = again_rs['pictures_embedded']
        if again_py['pictures_embedded'] or again_rs['pictures_embedded']:
            problems.append('an app embedded pictures again in the other\'s index')

        # a copy of a picture: taken from the cache
        first = next((Path(k[0]) for k in sorted(rv) if Path(k[0]).suffix.lower() in ('.png', '.jpg', '.jpeg')), None)
        if first is not None:
            copy = Path(args.folder[0]) / f'zz_copy_of_{first.name}'
            shutil.copy(first, copy)
            try:
                again, _ = rust_update(rs_home, env)
            finally:
                copy.unlink()
            report['copy'] = {'cache_hits': again['cache_hits'], 'pictures_embedded': again['pictures_embedded']}
            if again['cache_hits'] < 1 or again['pictures_embedded']:
                problems.append(f"a copied picture was embedded again: {report['copy']}")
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
