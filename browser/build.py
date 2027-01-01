"""Build a self-contained static site in a new directory."""

from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
root = here.parent
runtime, target = map(Path, sys.argv[1:])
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
