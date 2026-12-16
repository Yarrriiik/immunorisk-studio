"""Disposable loopback QA environment; never uses the real user database."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auth_service import hash_password
from src.web.app import create_app
import uvicorn
from starlette.responses import JSONResponse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--resilience-fixtures", action="store_true", help="Synthetic obsolete draft and one 503 after calculation commit; disposable QA only")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be 1..65535")
    base = ROOT / ".web-runtime" / "qa"
    base.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    users = runtime / "users.json"
    users.write_text(json.dumps({"qa_researcher": {
        "password_hash": hash_password("synthetic-qa-only"),
        "full_name": "QA · синтетические данные", "specialization": "Тестирование"
    }}, ensure_ascii=False), encoding="utf-8")
    print(f"QA runtime: {runtime}", flush=True)
    print(f"QA site: http://localhost:{args.port}/", flush=True)
    app = create_app(runtime=runtime, users_file=users)
    if args.resilience_fixtures:
        app.state.store.write_draft("user:qa_researcher", "sepsis", {
            "cohort": "sepsis", "case_id": "QA-MIGRATION-ONLY", "contract_hash": "f"*64,
            "revision": 0, "reference": {"sofa": 0}, "values": {"Возраст": 0, "Старый показатель QA": 12}
        }, 0)
        lost_once = False

        @app.middleware("http")
        async def synthetic_lost_response(request, call_next):
            nonlocal lost_once
            response = await call_next(request)
            if request.method == "POST" and request.url.path == "/api/v1/analyses" and response.status_code == 200 and not lost_once:
                lost_once = True
                headers = {name: value for name, value in response.headers.items() if name.lower() not in ("content-length", "content-type")}
                return JSONResponse({"code": "qa_lost_response", "message": "QA: ответ скрыт после записи расчёта. Проверьте восстановление.", "request_id": "qa-synthetic", "issues": []}, status_code=503, headers=headers)
            return response

        print("Synthetic faults enabled: obsolete QA draft; first calculation reply becomes 503 after commit", flush=True)
    uvicorn.run(app, host="127.0.0.1",
                port=args.port, access_log=False)


if __name__ == "__main__":
    main()
