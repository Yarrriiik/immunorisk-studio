"""Assemble the isolated Windows interpreter from the tested environment."""
import hashlib
from importlib import metadata
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "packaging/windows/runtime-lock.txt"


def make_runtime(target):
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11) or sys.maxsize < 2**32:
        raise RuntimeError("Run with 64-bit Windows CPython 3.11")
    target.mkdir(parents=True)
    home = Path(sys.base_prefix)
    for name in ("python.exe", "python3.dll", "python311.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        shutil.copyfile(home / name, target / name)
    (target / "python311._pth").write_text("python311.zip\nDLLs\npackages\n..\n", encoding="ascii")
    (target / "DLLs").mkdir()
    for path in (home / "DLLs").iterdir():
        if path.suffix in (".dll", ".pyd") and not path.name.startswith(("_test", "tcl", "tk", "_tk")):
            shutil.copyfile(path, target / "DLLs" / path.name)
    lib = home / "Lib"
    with zipfile.ZipFile(target / "python311.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for folder in lib.iterdir():
            if folder.stem not in sys.stdlib_module_names or folder.stem in ("ensurepip", "tkinter", "idlelib"):
                continue
            for path in folder.rglob("*.py") if folder.is_dir() else [folder]:
                if path.suffix == ".py" and not set(path.relative_to(lib).parts) & {"test", "tests"}:
                    z.write(path, path.relative_to(lib))
    shutil.copyfile(LOCK, target / LOCK.name)
    for line in LOCK.read_text().splitlines():
        name, version = line.split("==")
        dist = metadata.distribution(name)
        if dist.version != version or not dist.files:
            raise RuntimeError(f"Expected {line}, got {dist.version}")
        for item in dist.files:
            if (".." in item.parts or item.is_absolute() or item.suffix in (".pyc", ".pyo")
                    or set(item.parts) & {"tests", "test", "__pycache__"}
                    or item.name in ("direct_url.json", "INSTALLER", "REQUESTED")):
                continue
            source = Path(dist.locate_file(item))
            if not source.is_file():
                raise FileNotFoundError(source)
            if item.hash and item.hash.mode == "sha256":
                from base64 import urlsafe_b64encode
                digest = urlsafe_b64encode(hashlib.sha256(source.read_bytes()).digest()).decode().rstrip("=")
                if digest != item.hash.value:
                    raise ValueError(f"Modified dependency: {item}")
            dest = target / "packages" / item
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
