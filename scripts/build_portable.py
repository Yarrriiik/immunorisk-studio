"""Build a closed-list Windows distribution without copying the developer workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

from scripts.portable_runtime import ROOT, make_runtime
from run_web import check_frontend
from src.web import domain, versions, input_quality

WIN = ROOT / "packaging/windows"


def launch(command, pause):
    return ("\r\n".join([
        "@echo off", "setlocal", "chcp 65001 >nul", 'cd /d "%~dp0"',
        'set "PYTHONHOME="', 'set "PYTHONPATH="',
        'set "PATH=%SystemRoot%\\System32;%SystemRoot%"',
        'if not exist "runtime\\python.exe" goto fail',
        f'"runtime\\python.exe" -B -X utf8 portable.py {command}',
        "if errorlevel 1 goto fail", "pause" if pause else "rem OK", "exit /b 0",
        ":fail", "echo Ошибка запуска. Полностью распакуйте архив в короткий путь, например C:\\IR.",
        'if "%~1"=="" pause', "exit /b 1", ""])).encode("utf-8")


def stage(target):
    check_frontend(ROOT / "frontend")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    selected = {"run_web.py", "auth_service.py", "report_generator.py", "src/indicators.py",
                "src/predict.py", "src/synthetic.py", "src/cohorts/targets.py",
                "src/pipeline/selection.py", "src/pipeline/discrepancies.py", "src/pipeline/feature_cleaning.py"}
    selected.update(f for f in tracked if f.startswith("src/web/") and f.endswith(".py"))
    dist = ROOT / "frontend/dist"
    for manifest, prefix in [("sources.json", "frontend/"), ("bundle.json", "frontend/dist/")]:
        selected.add("frontend/dist/" + manifest)
        for f in json.loads((dist / manifest).read_bytes()):
            if (not (ROOT / prefix / f).resolve().is_relative_to(ROOT / prefix)
                    or (prefix == "frontend/" and prefix+f not in tracked)
                    or (prefix == "frontend/dist/" and f != "index.html"
                        and not (f.startswith("assets/") and Path(f).suffix in (".js", ".css")))):
                raise ValueError(f"Unexpected frontend entry {f}")
            selected.add(prefix+f)
    for asset in ["manrope.ttf", "OFL.txt"]:
        selected.add("frontend/dist/assets/" + asset)
    for folder in ("models", "ranges"):
        (target / "portable" / folder).mkdir(parents=True, exist_ok=True)
    for cohort in domain.NAMES:
        art = ROOT / "artifacts"
        selected.update(f"artifacts/{cohort}/{f}" for f in ("model.cbm", "meta.json", "metrics.json", "schema.json"))
        selected.update(f"demo_cases/{cohort}_{v}.json" for v in ("minimal", "extended"))
        info, candidate = versions.resolve(cohort, domain.identity(cohort, art), domain.schema(cohort, art))
        if candidate is None:
            raise RuntimeError(f"{cohort}: {info['unavailable']}")
        payload = (versions.DIRECTORY / f"{cohort}.joblib").read_bytes()
        versions._load_verified(cohort, payload)
        (target / f"portable/models/{cohort}.joblib").write_bytes(payload)
        meta = json.loads((art / cohort / "meta.json").read_bytes())
        for experimental in (False, True):
            summary = input_quality.portable_ranges(cohort, meta, experimental)
            path = target / f"portable/ranges/{cohort}-{int(experimental)}.json"
            path.write_text(json.dumps(summary, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    for name in selected:
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise ValueError(name)
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / name)
    for name in ("start_demo.py", "portable.py", "Памятка.txt"):
        shutil.copyfile(WIN / name, target / name)
    (target / "Запуск.bat").write_bytes(launch("%1", False))
    (target / "Проверка.bat").write_bytes(launch("--check-full", True))


def package(target, archive):
    files = {}
    for path in target.rglob("*"):
        if path.is_file():
            name = path.relative_to(target).as_posix()
            if name == "manifest.json":
                continue
            if (set(Path(name).parts) & {".git", ".web-runtime", "private_data", "__pycache__", "node_modules"}
                    or path.suffix.lower() in {".parquet", ".xlsx", ".xls", ".db", ".sqlite", ".sqlite3", ".pyc"}
                    or path.name.startswith(("users_db", "history_export"))):
                raise RuntimeError(f"Unexpected file {name}")
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (target / "manifest.json").write_text(json.dumps({"revision": revision, "files": files}), encoding="utf8")
    subprocess.run([target / "runtime/python.exe", "-B", "-X", "utf8", "portable.py", "--check-full"],
                   cwd=target, check=True, env={**os.environ, "PATH": os.environ["SystemRoot"] + r"\System32"})
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name in sorted([*files, "manifest.json"]):
            z.write(target / name, "Immunorisk/" + name)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    build = ROOT / ".web-runtime" / args.archive.stem
    build.mkdir(parents=True)
    stage(build)
    make_runtime(build / "runtime")
    package(build, args.archive.resolve())
