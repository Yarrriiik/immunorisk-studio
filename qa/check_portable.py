"""Verify the ZIP, then exercise the unpacked Windows launcher in a fresh directory."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
import zipfile


def check(archive, target):
    expected = archive.with_suffix(".zip.sha256").read_text().split()[0]
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Archive checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        manifest = json.loads(z.read("Immunorisk/manifest.json"))
        if (len(names) != len(set(names)) or
                set(names) != {"Immunorisk/" + key for key in [*manifest["files"], "manifest.json"]}):
            raise ValueError("Files outside manifest")
        for name in names:
            path = Path(name)
            if (not (target / path).resolve().is_relative_to(target)
                    or set(path.parts) & {".git", ".web-runtime", "private_data", "node_modules", ".venv"}
                    or path.suffix in {".parquet", ".xlsx", ".xls", ".db", ".sqlite", ".sqlite3", ".bundle"}
                    or path.name.startswith(("users_db", "history_export"))):
                raise ValueError(name)
        print("Extracting", len(names), "files, revision", manifest["revision"], flush=True)
        z.extractall(target)
    root = target / "Immunorisk"
    # Launch from the distributed BAT, not the developer interpreter.
    cmd = ["cmd.exe", "/d", "/c"]
    subprocess.run([*cmd, "Проверка.bat", "auto"], input=b"\r\n", cwd=root, check=True, timeout=360)
    damaged = root / "portable/ranges/sepsis-0.json"
    original = damaged.read_bytes()
    try:
        damaged.write_bytes(b"{}")
        guard = subprocess.run([*cmd, "Запуск.bat", "--no-browser"], cwd=root, capture_output=True, timeout=30)
        if not guard.returncode or damaged.name.encode() not in guard.stderr + guard.stdout:
            raise RuntimeError("Damaged reference not detected")
    finally:
        damaged.write_bytes(original)
    print("Corruption detected, launching restored copy", flush=True)
    with (target / "server.log").open("wb") as stream:
        server = subprocess.Popen([*cmd, "Запуск.bat", "--no-browser"], cwd=root,
                                  stdout=stream, stderr=subprocess.STDOUT)
        try:
            for _ in range(150):
                time.sleep(1)
                log = (target / "server.log").read_text(encoding="utf-8", errors="replace")
                if server.poll() is not None:
                    raise RuntimeError(log)
                port = re.search(r"http://127\.0\.0\.1:(\d+)/", log)
                if port:
                    try:
                        with urlopen(port[0] + "api/v1/cohorts", timeout=5) as r:
                            cohorts = json.load(r)
                        break
                    except OSError:
                        continue
            else:
                raise RuntimeError(log)
            if len(cohorts) != 4 or not all(c["available"] and c["versions"]["features"] for c in cohorts):
                raise RuntimeError("Some models unavailable")
            subprocess.run(["node", "qa/browser/check.mjs", port[1], str(target), "demo", "versions", "models"],
                           check=True, timeout=300)
        finally:
            if server.poll() is None:
                subprocess.run(["taskkill", "/pid", str(server.pid), "/t", "/f"], check=True)
            server.wait(timeout=15)


def cleanup(temp):
    # Windows can hold mapped DLLs briefly even after taskkill has returned.
    for attempt in range(10):
        try:
            temp.cleanup()
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(1)


if __name__ == "__main__":
    temp = tempfile.TemporaryDirectory(prefix="Студия QA ")
    try:
        check(Path(sys.argv[1]), Path(temp.name).resolve())
    finally:
        cleanup(temp)
