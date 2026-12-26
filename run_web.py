"""Run the integrated, local-first web application from any current directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def check_frontend(frontend):
    dist = frontend / "dist"
    if not (dist / "index.html").is_file():
        raise ValueError("Интерфейс не собран. Отсутствует index.html.")
    try:
        expected = json.loads((dist / "sources.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Не удалось проверить версию интерфейса.") from exc
    files = [frontend / name for name in (
        "index.html", "package.json", "package-lock.json", "vite.config.ts", "tsconfig.json"
    )]
    for folder in ("src", "public"):
        files.extend(p for p in (frontend / folder).rglob("*") if p.is_file())
    actual = {p.relative_to(frontend).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in files if p.is_file()}
    if not actual or actual != expected:
        raise ValueError("Сборка интерфейса не соответствует исходным файлам.")

    try:
        bundle = json.loads((dist / "bundle.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Не удалось прочитать bundle.json.") from exc
    if not isinstance(bundle, dict) or "index.html" not in bundle:
        raise ValueError("В bundle.json отсутствует index.html.")
    for suffix in (".js", ".css"):
        if not any(name.endswith(suffix) for name in bundle):
            raise ValueError(f"В bundle.json отсутствует файл {suffix}.")
    # Vite copies public/ separately from the generated JS, CSS and HTML.
    public = {k.removeprefix("public/"): v for k, v in actual.items() if k.startswith("public/")}
    for name, checksum in {**bundle, **public}.items():
        path = (dist / name).resolve()
        if not path.is_relative_to(dist.resolve()) or not path.is_file():
            raise ValueError(f"Отсутствует файл сборки: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Повреждён файл сборки: {name}")


def check_examples(root, cohort, full=False):
    from src.predict import load_artifacts
    from src.synthetic import VARIANTS, read_example
    from src.web.domain import calculate, schema, Problem
    from src.web.models import Input

    artifacts = root / "artifacts"
    meta = load_artifacts(cohort, artifacts).meta
    contract = schema(cohort, artifacts)["contract_hash"]
    for variant in VARIANTS:
        values = read_example(root / "demo_cases", cohort, variant, meta)
        try:
            for mode in (("original", "experimental", "both") if full else ("original",)):
                result = calculate(Input(cohort=cohort, case_id="CHECK", contract_hash=contract,
                                         model_mode=mode, values=values), artifacts)
                if full:
                    verify_features(result, mode)
        except Problem as exc:
            raise ValueError(f"{cohort}_{variant}.json: {exc.message}") from exc


def verify_features(snapshot, mode):
    from src.web.exporting import export
    expected = 2 if mode == "both" else 1
    reports = snapshot["quality"].get("reports", [])
    checks = snapshot.get("stability", [])
    if len(reports) != expected or any(not r["reference_rows"] for r in reports):
        raise ValueError(f"{mode}: недоступны справочные диапазоны")
    if len(checks) != expected or any(c["status"] != "ready" for c in checks):
        raise ValueError(f"{mode}: проверка устойчивости не выполнена")
    if mode != "experimental" and not snapshot.get("explanation"):
        raise ValueError("Нет объяснения CatBoost")
    if mode != "original" and not snapshot.get("experiment", {}).get("explanation"):
        raise ValueError("Нет объяснения экспериментальной модели")
    record = {"kind": "baseline", "id": "CHECK", "snapshot": snapshot}
    for fmt in ("pdf", "json", "csv"):
        if not export(record, None, fmt)[0]:
            raise ValueError(f"Пустой экспорт {fmt}")


def main():
    parser = argparse.ArgumentParser(description="Immunorisk Studio — React + FastAPI")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--build", action="store_true", help="Build the frontend before starting")
    parser.add_argument("--check", action="store_true", help="Check all model artifacts and the frontend build")
    parser.add_argument("--check-full", action="store_true", help="Require all eight models and full reports")
    args = parser.parse_args()
    args.check = args.check or args.check_full
    os.chdir(ROOT)
    if args.build:
        npm = shutil.which("npm.cmd" if os.name=="nt" else "npm")
        if not npm and os.name=="nt":
            installed = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "nodejs" / "npm.cmd"
            if installed.is_file():
                npm = str(installed)
                os.environ["PATH"] = str(installed.parent)+os.pathsep+os.environ.get("PATH", "")
        if not npm:
            parser.error("Node.js/npm is not on PATH. Install Node.js 22.12+ or 24+.")
        subprocess.run([npm, "ci"], cwd=ROOT / "frontend", check=True)
        subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", check=True)
    try:
        check_frontend(ROOT / "frontend")
    except (OSError, ValueError) as exc:
        parser.error(f"{exc} Выполните python run_web.py --build")
    if not 1<=args.port<=65535:
        parser.error("Port must be between 1 and 65535.")
    try:
        from src.web.domain import identity, NAMES, Problem
        for cohort in NAMES:
            try:
                identity(cohort, ROOT / "artifacts")
                if args.check:
                    check_examples(ROOT, cohort, args.check_full)
            except (OSError, ValueError, Problem) as exc:
                parser.error(f"{cohort}: {exc}")
            print(f"Model {cohort}: ready")
        import uvicorn
    except ImportError:
        parser.error("Install web dependencies: python -m pip install -r requirements-web.txt")
    if args.check:
        if args.check_full:
            print("Full: 8 models, 8 examples, 24 predictions, ranges, explanations, stability, PDF/CSV/JSON ready.")
        else:
            print("Frontend: ready. All four models: ready. Eight examples: ready.")
            print("Only baseline predictions checked. Use --check-full to require all features.")
        return
    print(f"Open http://127.0.0.1:{args.port}/")
    uvicorn.run("src.web.app:create_app", factory=True, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
