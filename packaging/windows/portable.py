"""Entrypoint used only by the self-contained Windows distribution."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def verify(full=False):
    files = json.loads((ROOT / "manifest.json").read_bytes())["files"]
    for name, digest in files.items():
        path = ROOT / name
        if not full and name.startswith("runtime/"):
            continue
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Файл отсутствует или изменён: {name}")


if __name__ == "__main__":
    os.chdir(ROOT)
    for name in ("IMMUNORISK_WEB_DATA", "IMMUNORISK_USERS_DB", "IMMUNORISK_SECURE_COOKIE"):
        os.environ.pop(name, None)
    full = "--check-full" in sys.argv
    try:
        verify(full)
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Проверка сборки не пройдена. Распакуйте архив заново. {error}")
    if full:
        import run_web
        run_web.main()
    else:
        import runpy
        runpy.run_path(str(ROOT / "start_demo.py"), run_name="__main__")
