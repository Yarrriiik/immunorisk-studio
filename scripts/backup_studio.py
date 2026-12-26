"""Local-only recovery set. History may contain private data. Never publish this directory."""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backup(archive):
    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Commit tracked changes before backup")
    if checksum(archive) != archive.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("Invalid archive checksum")
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("Damaged archive")
    dest = Path.home() / "Immunorisk-Backups" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + head[:8])
    dest.mkdir(parents=True)
    bundle = dest / "private-history.bundle"
    git("bundle", "create", str(bundle), "--all")
    git("bundle", "verify", str(bundle))
    with tempfile.TemporaryDirectory() as test:
        git("clone", "--bare", "--quiet", str(bundle), test)
        if git("-C", test, "rev-parse", "HEAD") != head:
            raise ValueError("Restored HEAD differs")
        git("-C", test, "fsck", "--full", "--no-dangling")
    package = dest / archive.name
    shutil.copyfile(archive, package)
    if checksum(package) != checksum(archive):
        raise ValueError("Restored package differs")
    (dest / "SHA256.txt").write_text("".join(f"{checksum(f)}  {f.name}\n" for f in (bundle, package)),
                                    encoding="ascii")
    (dest / "PRIVATE.txt").write_text(
        "Личная копия. Не публикуйте и не пересылайте историю Git.\n"
        "Восстановление исходников в новую папку из этого каталога:\n"
        f"git clone -b {git('branch', '--show-current')} private-history.bundle Studio\n"
        f"Ожидаемый коммит: {head}\n"
        "ZIP запускается независимо. В нём модели и округлённые диапазоны.\n"
        "Копия не включает рабочую базу, черновики, локальные исходные таблицы и незакоммиченные файлы.\n",
        encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    backup(parser.parse_args().archive)
