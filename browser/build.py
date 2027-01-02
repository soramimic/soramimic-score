"""Build the static browser app in a new directory."""

from importlib.metadata import distribution
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
root = here.parent
target = Path(sys.argv[1]).resolve()
modules = here / "node_modules"
runtime = modules / "pyodide"
target.mkdir(parents=True)
for name in ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm",
             "pyodide-lock.json", "python_stdlib.zip"):
    shutil.copyfile(runtime / name, target / name)
for name in ("index.html", "worker.js", "pitch.js", "app.js"):
    shutil.copyfile(here / name, target / name)
with ZipFile(target / "score.zip", "w", ZIP_DEFLATED) as archive:
    archive.write(here / "adapter.py", "adapter.py")
    archive.writestr("soramimic_score/__init__.py", "")
    for name in ("alignment", "document", "exports", "ir", "japanese", "lyric_input", "realization"):
        path = f"soramimic_score/{name}.py"
        archive.write(root / path, path)
    archive.write(root / "LICENSE", "LICENSE")
    package = distribution("jasyllablesep")
    for path in package.files:
        if (str(path).startswith("jasyllablesep/") and path.suffix == ".py") or path.name == "LICENSE":
            archive.write(package.locate_file(path), str(path))

# Keep the runtime's relative WASM URLs intact for both SIMD variants.
chibi = modules / "chibi-runtime"
(target / "chibi/js").mkdir(parents=True)
for name in ("asr-v2.mjs", "fetch.mjs", "catalog.mjs", "load.mjs"):
    shutil.copy(chibi / "js" / name, target / "chibi/js")
shutil.copytree(chibi / "dist/asr-v2/web", target / "chibi/dist/asr-v2/web",
                ignore=shutil.ignore_patterns("*.d.ts"))

# Bundle the ONNX pipelines against the same CPU-only runtime.
ort = "./node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs"
for entry in ("inference.js", "stage-worker.js"):
    subprocess.run([
        str(modules / ".bin/esbuild"), entry, "--bundle", "--format=esm",
        "--minify", "--external:node:*", f"--outfile={target / entry}",
        *(f"--alias:onnxruntime-web{suffix}={ort}" for suffix in ("", "/wasm", "/webgpu", "/webgl")),
    ], cwd=here, check=True)
for ext in ("wasm", "mjs"):
    shutil.copy(modules / f"onnxruntime-web/dist/ort-wasm-simd-threaded.{ext}", target)
shutil.copy(modules / "kuromoji/build/kuromoji.js", target)
shutil.copytree(modules / "kuromoji/dict", target / "dict")
notices = [
    "ONNX Runtime (MIT) Copyright (c) Microsoft Corporation",
    "Whisper (MIT) Copyright (c) 2022 OpenAI",
    "SwiftF0 0.3.0 (https://github.com/lars76/swift-f0)",
    (here / "SwiftF0-LICENSE").read_text(encoding="utf-8"),
    "chibi-runtime and chibi-asr-v2 (Apache-2.0) Simulacra Inc.",
    "SCNet (MIT) Copyright (c) 2024 starrytong",
    "Transformers.js and Kuromoji.js (Apache-2.0)",
]
for name in ("chibi-runtime/LICENSE", "@noble/hashes/LICENSE", "@audio/neural-separate/NOTICE", "fourier-transform/LICENSE",
             "@huggingface/transformers/LICENSE", "kuromoji/NOTICE.md", "protobufjs/LICENSE", "long/LICENSE",
             *sorted(str(path.relative_to(modules)) for path in modules.glob("@protobufjs/*/LICENSE"))):
    notices.append((modules / name).read_text(encoding="utf-8"))
(target / "licenses.txt").write_text("\n\n".join(notices), encoding="utf-8")
