"""build-windows.py --llama DIR --ocr DIR [--out FOLDER]: the Windows release of the Rust app, as a folder and a zip.

    rust\\cargo.cmd build --release
    python packaging\\build-windows.py --llama <llama.cpp b12318 Vulkan folder> --ocr <folder with the 3 OCR models>

The folder (dist\\Juno-<version>-win64 by default) holds:

    Juno.exe                  the app (rust\\target\\release\\juno.exe); Juno.exe --mcp is the server for AI tools
    DirectML.dll              ONNX Runtime's graphics card support, for reading text in pictures
    runtime\\llama\\           llama.cpp's llama-server and its DLLs (search by meaning, answers on this PC)
    ocr\\                      the OCR models (PP-OCRv6 detection and recognition, the PP-OCR direction classifier)
    Uninstall-Juno.cmd        stops Juno, removes its shortcuts, asks before deleting data, keys and the folder
    THIRD-PARTY-NOTICES.md

The search model is not included: first-run setup offers it (Settings → Advanced → Model files too), checked by
SHA-256. The version is the workspace version in rust\\Cargo.toml. Prints the zip's path, size and SHA-256."""
import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RELEASE = REPO / 'rust' / 'target' / 'release'
LLAMA_BUILD = 'build 12318'
# llama.cpp's part for running a model across several computers: Juno never uses it, and a scanner on VirusTotal flags it
LEFT_OUT = ('ggml-rpc.dll',)
OCR_MODELS = ('PP-OCRv6_det_small.onnx', 'PP-OCRv6_rec_small.onnx', 'ch_ppocr_mobile_v2.0_cls_mobile.onnx')


def version():
    text = (REPO / 'rust' / 'Cargo.toml').read_text(encoding='utf-8')
    return re.search(r'^version = "([^"]+)"', text, re.M).group(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--llama', required=True, type=Path)
    parser.add_argument('--ocr', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=REPO / 'dist')
    args = parser.parse_args()

    said = subprocess.run([str(args.llama / 'llama-server.exe'), '--version'], capture_output=True, text=True)
    if LLAMA_BUILD not in said.stdout + said.stderr:
        sys.exit(f'{args.llama} is not llama.cpp {LLAMA_BUILD}: {(said.stdout + said.stderr).strip()[:200]}')
    missing = [name for name in OCR_MODELS if not (args.ocr / name).is_file()]
    if missing:
        sys.exit(f'{args.ocr} lacks {", ".join(missing)}')
    for name in ('juno.exe', 'DirectML.dll'):
        if not (RELEASE / name).is_file():
            sys.exit(f'{RELEASE / name} is missing: run rust\\cargo.cmd build --release first')

    name = f'Juno-{version()}-win64'
    folder = args.out / name
    if folder.exists():
        shutil.rmtree(folder)
    (folder / 'runtime').mkdir(parents=True)
    (folder / 'ocr').mkdir()
    shutil.copy2(RELEASE / 'juno.exe', folder / 'Juno.exe')
    shutil.copy2(RELEASE / 'DirectML.dll', folder / 'DirectML.dll')
    shutil.copytree(args.llama, folder / 'runtime' / 'llama', ignore=shutil.ignore_patterns(*LEFT_OUT))
    for model in OCR_MODELS:
        shutil.copy2(args.ocr / model, folder / 'ocr' / model)
    shutil.copy2(REPO / 'packaging' / 'Uninstall-Juno.cmd', folder / 'Uninstall-Juno.cmd')
    shutil.copy2(REPO / 'THIRD-PARTY-NOTICES.md', folder / 'THIRD-PARTY-NOTICES.md')

    sys.path.insert(0, str(REPO / 'packaging'))
    import make_zip
    target = args.out / f'{name}.zip'
    make_zip.main(folder, target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f'SHA-256 {digest}')


if __name__ == '__main__':
    main()
