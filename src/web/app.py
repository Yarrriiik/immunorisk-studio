"""Same-origin, loopback-first API and compiled React frontend."""
import json
import logging
import os
import secrets
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit
from fastapi import Depends, FastAPI, Request, Response, UploadFile, File, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from src.synthetic import VARIANTS, read_example
from auth_service import verify_password, hash_password
from .sensitivity import sweep
from .domain import ROOT, NAMES, Problem, schema, identity, normalize, calculate, utcnow
from .models import Input, Login, ScenarioInput, ScenarioSave, DraftWrite, ImportText, ImportSelection, ProfileUpdate, CohortName
from .storage import Store
from . import models as dto, versions
from .importing import MAX_BYTES, parse_text, parse_file, preview
from .exporting import export

log = logging.getLogger("immunorisk.web")
COOKIE = "immunorisk_session"



def create_app(runtime=None, artifacts=None, users_file=None, frontend=None):
    store = Store(runtime or os.getenv("IMMUNORISK_WEB_DATA", ROOT / ".web-runtime"))
    artifacts = Path(artifacts or ROOT / "artifacts")
    users_file = Path(users_file or os.getenv("IMMUNORISK_USERS_DB", ROOT / "users_db.local.json"))
    frontend = Path(frontend or ROOT / "frontend" / "dist")
    app = FastAPI(title="Immunorisk Studio", version="1.0.0", docs_url=None, redoc_url=None, openapi_url="/api/v1/openapi.json",
                  responses={code: {"model": dto.PublicError} for code in (401, 403, 404, 409, 410, 413, 422, 429, 500, 503)})
    app.state.store = store
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])
    dummy_hash = hash_password(secrets.token_urlsafe(32))

    def error_response(request, problem):
        return JSONResponse({"code": problem.code, "message": problem.message, "request_id": getattr(request.state, "request_id", secrets.token_hex(8)), "issues": problem.issues}, status_code=problem.status)

    @app.exception_handler(Problem)
    async def problem_handler(request, exc):
        return error_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request, exc):
        # Pydantic errors can contain passwords and patient values; never echo them.
        return error_response(request, Problem(422, "invalid_request", "Некорректный формат запроса. Проверьте поля и ограничения."))

    @app.middleware("http")
    async def security(request, call_next):
        request.state.request_id = secrets.token_hex(8)
        try:
            if request.method in ("POST", "PUT", "DELETE", "PATCH"):
                origin = request.headers.get("origin")
                if origin and origin != f"{request.url.scheme}://{request.url.netloc}":
                    raise Problem(403, "origin_denied", "Запрос с другого сайта запрещён.")
                if request.headers.get("sec-fetch-site") == "cross-site":
                    raise Problem(403, "origin_denied", "Запрос с другого сайта запрещён.")
                length = request.headers.get("content-length")
                if length is None or not length.isdigit():
                    raise Problem(411, "length_required", "Нужен Content-Length.")
                if int(length)>MAX_BYTES+100000:
                    raise Problem(413, "request_too_large", "Максимальный размер запроса — 2 МБ.")
                if request.url.path.startswith("/api/v1/") and request.url.path not in ("/api/v1/auth/login", "/api/v1/auth/demo"):
                    owner, session = store.session(request.cookies.get(COOKIE))
                    csrf = request.headers.get("x-csrf-token", "")
                    if not secrets.compare_digest(csrf, session["csrf_token"]):
                        raise Problem(403, "csrf_denied", "Сессия обновилась. Перезагрузите страницу.")
            response = await call_next(request)
        except Problem as exc:
            response = error_response(request, exc)
        except sqlite3.Error:
            log.exception("Storage unavailable; request %s", request.state.request_id)
            response = error_response(request, Problem(503, "storage_unavailable", "Хранилище недоступно. Данные остаются в форме; повторите запрос."))
        except Exception:
            log.exception("Unexpected failure; request %s", request.state.request_id)
            response = error_response(request, Problem(500, "internal_error", "Не удалось выполнить запрос. Повторите его."))
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def session(request: Request):
        return store.session(request.cookies.get(COOKIE))

    SessionDep = Annotated[tuple, Depends(session)]

    def set_cookie(response, token):
        response.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=os.getenv("IMMUNORISK_SECURE_COOKIE")=="1", max_age=7*86400, path="/")

    @app.get("/api/v1/health")
    def health():
        return {"status": "ok", "version": "1.0.0"}

    @app.get("/api/v1/cohorts", response_model=list[dto.Cohort])
    def cohorts():
        result = []
        for cohort, name in NAMES.items():
            try:
                s = schema(cohort, artifacts)
                try:
                    m = identity(cohort, artifacts)
                except Problem:
                    m = None
                meta = json.loads((artifacts / cohort / "meta.json").read_text(encoding="utf-8"))
                result.append({"versions": versions.resolve(cohort, m, s)[0], "cohort": cohort, "display_name": name, "task": meta["task"], "target_col": meta["target_col"], "feature_count": len(s["features"]), "available": m is not None, "model_id": m["id"] if m else None, "contract_hash": s["contract_hash"]})
            except Problem:
                continue
        return result

    @app.get("/api/v1/cohorts/{cohort}/schema", response_model=dto.CohortSchema)
    def cohort_schema(cohort: CohortName):
        return schema(cohort, artifacts)

    @app.get("/api/v1/examples", response_model=list[dto.Example])
    def examples(cohort: CohortName):
        s = schema(cohort, artifacts)
        meta = {"features": [f["name"] for f in s["features"]],
                "cat_features": [f["name"] for f in s["features"] if f["type"] == "categorical"]}
        result = []
        for variant in VARIANTS:
            try:
                values = read_example(ROOT / "demo_cases", cohort, variant, meta)
            except ValueError as exc:
                log.warning("%s", exc)
                continue
            result.append({"id": f"{cohort}-{variant}", "synthetic": True, "title": "Синтетический пример · " + ("основной" if variant=="minimal" else "расширенный"), "variant": variant,
                           "input": {"cohort": cohort, "case_id": f"DEMO-{cohort.upper()}-{variant.upper()}", "contract_hash": s["contract_hash"], "revision": 0, "reference": {"sofa": None}, "values": values}})
        return result

    @app.post("/api/v1/auth/demo", response_model=dto.Session)
    def demo(response: Response, request: Request):
        if request.client and request.client.host not in ("127.0.0.1", "::1", "testclient"):
            raise Problem(403, "local_only", "Синтетическая сессия доступна только локально.")
        owner = "demo:"+secrets.token_hex(16)
        token, result = store.create_session({"username": owner, "display_name": "Локальная лаборатория", "specialization": "Синтетические исследования"}, owner)
        set_cookie(response, token)
        return result

    @app.post("/api/v1/auth/login", response_model=dto.Session)
    def login(data: Login, response: Response, request: Request):
        store.throttle(request.client.host if request.client else "local")
        try:
            users = json.loads(users_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            users = {}
        user = users.get(data.username)
        verified = verify_password(data.password, user.get("password_hash", "") if isinstance(user, dict) else dummy_hash)
        if not verified or not user:
            raise Problem(401, "invalid_credentials", "Неверное имя пользователя или пароль.")
        token, result = store.create_session({"username": data.username, "display_name": user.get("full_name", data.username), "specialization": user.get("specialization")}, "user:"+data.username)
        set_cookie(response, token)
        return result

    @app.get("/api/v1/auth/session", response_model=dto.Session)
    def current_session(s: SessionDep):
        return s[1]

    @app.post("/api/v1/auth/logout", status_code=204)
    def logout(request: Request, response: Response, s: SessionDep):
        store.logout(request.cookies[COOKIE]); response.delete_cookie(COOKIE, path="/")

    @app.patch("/api/v1/profile", response_model=dto.User)
    def profile(data: ProfileUpdate, request: Request, s: SessionDep):
        return store.update_profile(s[0], data.model_dump(), s[1]["user"])

    @app.post("/api/v1/inputs/validate", response_model=dto.Validation)
    def validate(data: Input, s: SessionDep):
        return normalize(data, artifacts)

    @app.post("/api/v1/analyses", response_model=dto.Calculation)
    def analysis(data: Input, request: Request, s: SessionDep):
        def build():
            return {"id": secrets.token_hex(16), "kind": "baseline", "parent_id": None, "snapshot": calculate(data, artifacts)}
        return store.operation(s[0], "analysis", request.headers.get("idempotency-key"), data.model_dump(), build)

    @app.get("/api/v1/analyses", response_model=dto.AnalysisPage)
    def history(s: SessionDep, cohort: CohortName | None = None, q: str = Query(default="", max_length=100), cursor: str | None = None, start: datetime | None = None, end: datetime | None = None, limit: int = Query(default=20, ge=1, le=100)):
        def date_string(value):
            if value is None:
                return None
            if value.tzinfo is None:
                raise Problem(422, "timezone_required", "Дата фильтра должна содержать часовой пояс.")
            return value.astimezone(timezone.utc).isoformat()
        return store.analyses(s[0], cohort, q, cursor, date_string(start), date_string(end), limit)

    def operation_route(kind, parent_id):
        if kind == "scenario":
            if not parent_id:
                raise Problem(422, "parent_required", "Нужен исходный анализ сценария.")
            return "scenario:"+parent_id
        if parent_id:
            raise Problem(422, "invalid_operation", "Для исходного расчёта родитель не нужен.")
        return "analysis"

    @app.get("/api/v1/operations/{key}", response_model=dto.OperationStatus)
    def operation_status(key: str, s: SessionDep, kind: Literal["analysis", "scenario"] = "analysis", parent_id: str | None = None):
        return store.recover_operation(s[0], operation_route(kind, parent_id), key)

    @app.post("/api/v1/operations/{key}/retry", response_model=dto.OperationStatus)
    def operation_retry(key: str, s: SessionDep, kind: Literal["analysis", "scenario"] = "analysis", parent_id: str | None = None):
        return store.recover_operation(s[0], operation_route(kind, parent_id), key, retry=True)

    @app.get("/api/v1/analyses/{identifier}", response_model=dto.Analysis)
    def get_analysis(identifier: str, s: SessionDep):
        return store.get(s[0], "analysis", identifier)

    @app.post("/api/v1/analyses/{identifier}/sensitivity", response_model=dto.Sweep)
    def sensitivity(identifier: str, data: dto.SweepRequest, s: SessionDep):
        return sweep(store.get(s[0], "analysis", identifier)["snapshot"], data, artifacts)

    @app.post("/api/v1/analyses/{identifier}/scenarios/preview", response_model=dto.ScenarioPreview)
    def scenario(identifier: str, data: ScenarioInput, s: SessionDep):
        parent = store.get(s[0], "analysis", identifier)
        original = parent["snapshot"]
        if data.input.cohort != original["input"]["cohort"] or data.input.case_id != original["input"]["case_id"]:
            raise Problem(409, "scenario_mismatch", "Сценарий должен относиться к тому же кейсу и направлению.")
        if (data.input.model_mode != original["input"].get("model_mode", "original")
                or data.input.shared_only != original["input"].get("shared_only", False)):
            raise Problem(409, "model_changed", "Для сценария сохраните исходный режим расчёта.")
        snapshot = calculate(data.input, artifacts, original["model"])
        if snapshot.get("experiment", {}).get("id") != original.get("experiment", {}).get("id"):
            raise Problem(409, "model_changed", "Экспериментальная модель изменилась. Создайте новый анализ.")
        keys = set(original["input"]["values"]) | set(snapshot["input"]["values"])
        changed = sorted(k for k in keys if original["input"]["values"].get(k) != snapshot["input"]["values"].get(k))
        expires = datetime.now(timezone.utc)+timedelta(minutes=30)
        result = {"preview_id": secrets.token_hex(16), "parent_id": identifier, "snapshot": snapshot, "changed_features": changed, "expires_at": expires.isoformat()}
        store.put(s[0], "preview", {"id": result["preview_id"], **result}, data.input.cohort, expires.timestamp())
        return result

    @app.post("/api/v1/analyses/{identifier}/scenarios", response_model=dto.Calculation)
    def save_scenario(identifier: str, data: ScenarioSave, request: Request, s: SessionDep):
        def build():
            store.get(s[0], "analysis", identifier)
            result = store.get(s[0], "preview", data.preview_id)
            if result["parent_id"] != identifier:
                raise Problem(409, "preview_mismatch", "Предпросмотр относится к другому анализу.")
            return {"id": secrets.token_hex(16), "kind": "scenario", "parent_id": identifier, "snapshot": result["snapshot"]}
        return store.operation(s[0], "scenario:"+identifier, request.headers.get("idempotency-key"), data.model_dump(), build)

    @app.get("/api/v1/drafts/{cohort}", response_model=dto.Draft)
    def draft(cohort: CohortName, s: SessionDep):
        return store.draft(s[0], cohort)

    @app.put("/api/v1/drafts/{cohort}", response_model=dto.Draft)
    def save_draft(cohort: CohortName, data: DraftWrite, s: SessionDep):
        if data.input.cohort != cohort:
            raise Problem(422, "draft_mismatch", "Черновик относится к другому направлению.")
        schema(cohort, artifacts)  # Drafts may contain temporarily invalid field values.
        if data.input.contract_hash != schema(cohort, artifacts)["contract_hash"]:
            raise Problem(409, "contract_changed", "Схема черновика обновилась.")
        return store.write_draft(s[0], cohort, data.input.model_dump(), data.expected_version)

    @app.post("/api/v1/drafts/{cohort}/migrate", response_model=dto.Draft)
    def migrate_draft(cohort: CohortName, data: dto.DraftMigration, s: SessionDep):
        current = schema(cohort, artifacts)
        if data.input.cohort != cohort or data.source.cohort != cohort:
            raise Problem(422, "draft_mismatch", "Черновик относится к другому направлению.")
        if data.input.contract_hash != current["contract_hash"]:
            raise Problem(409, "contract_changed", "Схема снова обновилась. Перезагрузите страницу.")
        if data.source.contract_hash == current["contract_hash"]:
            raise Problem(409, "migration_not_needed", "Черновик уже соответствует текущей схеме.")
        names = {feature["name"] for feature in current["features"]}
        if not set(data.input.values).issubset(names):
            raise Problem(422, "unknown_features", "Сопоставьте поля с текущей схемой.")
        return store.migrate_draft(s[0], cohort, data.source.model_dump(), data.input.model_dump(), data.expected_version)

    @app.get("/api/v1/cases", response_model=dto.CasePage)
    def list_cases(cohort: CohortName, s: SessionDep, q: str = Query(default="", max_length=100), cursor: str | None = None, limit: int = Query(default=20, ge=1, le=100)):
        return store.cases(s[0], cohort, q, cursor, limit)

    @app.get("/api/v1/cases/{identifier}", response_model=dto.CaseDraft)
    def get_case(identifier: str, s: SessionDep):
        return store.case_draft(s[0], identifier)

    @app.post("/api/v1/cases", response_model=dto.Draft)
    def create_case(data: dto.CaseCreate, s: SessionDep):
        current = schema(data.input.cohort, artifacts)
        if data.input.contract_hash == current["contract_hash"] and not set(data.input.values).issubset({field["name"] for field in current["features"]}):
            raise Problem(422, "unknown_features", "Сопоставьте поля с текущей схемой.")
        return store.create_case(s[0], data.input.cohort, data.id, data.input.model_dump(), data.expected_version)

    @app.post("/api/v1/cases/{identifier}/select", response_model=dto.Draft)
    def select_case(identifier: str, cohort: CohortName, data: dto.CaseSelect, s: SessionDep):
        return store.select_case(s[0], cohort, identifier, data.expected_version)

    @app.get("/api/v1/drafts/{cohort}/archives", response_model=list[dto.DraftArchive])
    def draft_archives(cohort: CohortName, s: SessionDep):
        return store.draft_archives(s[0], cohort)

    @app.get("/api/v1/drafts/{cohort}/archives/{identifier}/export", response_model=dto.DraftArchive)
    def export_draft_archive(cohort: CohortName, identifier: str, s: SessionDep):
        archive = next((item for item in store.draft_archives(s[0], cohort) if item["id"] == identifier), None)
        if archive is None:
            raise Problem(404, "archive_not_found", "Архив не найден.")
        return JSONResponse(archive, headers={"Content-Disposition": f'attachment; filename="immunorisk-draft-{archive["id"]}.json"'})

    @app.post("/api/v1/imports/preview", response_model=dto.ImportPreview)
    def text_preview(data: ImportText, s: SessionDep):
        rows = parse_text(data.content, data.source)
        return preview(rows, data.row_index, data.cohort, data.contract_hash, artifacts, data.mapping)

    @app.post("/api/v1/imports/upload", response_model=dto.Upload)
    async def upload(s: SessionDep, file: UploadFile = File()):
        try:
            content = await file.read(MAX_BYTES+1)
            if len(content)>MAX_BYTES:
                raise Problem(413, "import_too_large", "Максимальный размер файла — 2 МБ.")
            sheets = parse_file(file.filename or "", content)
        finally:
            await file.close()
        expires = datetime.now(timezone.utc)+timedelta(minutes=30)
        identifier = store.put(s[0], "upload", {"sheets": sheets}, expires=expires.timestamp())
        return {"upload_id": identifier, "sheets": [{"name": name, "row_count": len(rows)} for name, rows in sheets.items()], "expires_at": expires.isoformat()}

    @app.post("/api/v1/imports/select", response_model=dto.ImportPreview)
    def selection(data: ImportSelection, s: SessionDep):
        source = store.get(s[0], "upload", data.upload_id)
        name = data.sheet or next(iter(source["sheets"]))
        if name not in source["sheets"]:
            raise Problem(422, "sheet_not_found", "Лист не найден.")
        return preview(source["sheets"][name], data.row_index, data.cohort, data.contract_hash, artifacts, data.mapping)

    @app.get("/api/v1/analyses/{identifier}/export")
    def export_record(identifier: str, s: SessionDep, format: Literal["json", "csv", "pdf"] = "json"):
        record = store.get(s[0], "analysis", identifier)
        parent = store.get(s[0], "analysis", record["parent_id"]) if record["parent_id"] else None
        content, mime = export(record, parent, format)
        return Response(content, media_type=mime, headers={"Content-Disposition": f'attachment; filename="immunorisk-{identifier}.{format}"'})

    if (frontend / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        if not (frontend / "index.html").is_file():
            return JSONResponse({"message": "Соберите frontend: npm ci && npm run build"}, status_code=503)
        return FileResponse(frontend / "index.html", headers={"Cache-Control": "no-cache"})

    return app
