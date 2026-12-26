"""Run browser QA only on a fresh, disposable loopback instance."""
import json
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from auth_service import hash_password
from run_web import check_frontend
from src.web.app import create_app


def main():
    check_frontend(ROOT / "frontend")
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        runtime = Path(tmp)
        users = runtime / "users.json"
        users.write_text(json.dumps({"qa_researcher": {
            "password_hash": hash_password("synthetic-qa-only"), "full_name": "QA"
        }}), encoding="utf-8")
        book = Workbook()
        book.active.append(["Возраст"])
        book.active.append([10])
        sheet = book.create_sheet("Данные")
        sheet.append(["Возраст", "Шкала Глазго"])
        sheet.append([0, 12])
        sheet.append([55, 14])
        book.save(runtime / "sample.xlsx")
        app = create_app(runtime=runtime, users_file=users)
        app.state.store.write_draft("user:qa_researcher", "sepsis", {
            "cohort": "sepsis", "case_id": "QA-OLD", "contract_hash": "f"*64,
            "revision": 0, "reference": {"sofa": 0}, "values": {"Возраст": 0, "Старый показатель QA": 12}
        }, 0)
        # Fail the first SQLite insert for a marked synthetic case only.
        store = app.state.store
        save_analysis = store._save_analysis
        failed_once = set()

        def save_with_fault(db, owner, analysis):
            case = analysis["snapshot"]["input"]["case_id"]
            inject = case.startswith("QA-RETRY-") or (
                case == "QA-SCENARIO" and analysis["kind"] == "scenario"
            )
            if inject and case not in failed_once:
                failed_once.add(case)
                raise sqlite3.OperationalError("simulated write failure")
            save_analysis(db, owner, analysis)

        store._save_analysis = save_with_fault
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(150):
                if server.started:
                    break
                time.sleep(.05)
            if not server.started:
                raise RuntimeError("QA server unavailable")
            return subprocess.call(["node", "qa/browser/check.mjs", str(port), tmp, *sys.argv[1:]], cwd=ROOT)
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    sys.exit(main())
