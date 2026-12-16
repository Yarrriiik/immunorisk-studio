"""Run the integrated, local-first web application from any current directory."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Immunorisk Studio — React + FastAPI")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--build", action="store_true", help="Build the frontend before starting")
    parser.add_argument("--check", action="store_true", help="Check all model artifacts and the frontend build")
    args = parser.parse_args()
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
    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        parser.error("Frontend is not built. Run with --build or run npm ci and npm run build in frontend/.")
    if not 1<=args.port<=65535:
        parser.error("Port must be between 1 and 65535.")
    try:
        from src.web.domain import identity, NAMES
        for cohort in NAMES:
            identity(cohort, ROOT / "artifacts")
            print(f"Model {cohort}: ready")
        import uvicorn
    except ImportError:
        parser.error("Install web dependencies: python -m pip install -r requirements-web.txt")
    if args.check:
        print("Frontend: ready. All four models: ready.")
        return
    print(f"Open http://127.0.0.1:{args.port}/")
    uvicorn.run("src.web.app:create_app", factory=True, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
