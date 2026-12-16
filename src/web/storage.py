"""Owner-scoped SQLite persistence and a durable calculation recovery journal."""
import hashlib
import json
import logging
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from .domain import Problem, digest, utcnow


def _cleanup_saved_journal(journal: Path):
    # SQLite is authoritative after commit. A later lookup retries cleanup.
    try:
        journal.unlink(missing_ok=True)
    except OSError as exc:
        logging.getLogger(__name__).warning("Recovery journal cleanup deferred (errno %s)", exc.errno)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.journals = self.directory / "recovery"
        self.journals.mkdir(exist_ok=True)
        self.path = self.directory / "studio.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, owner TEXT, payload TEXT, expires REAL);
                CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, owner TEXT, kind TEXT, cohort TEXT, created TEXT, payload TEXT, expires REAL);
                CREATE INDEX IF NOT EXISTS documents_owner ON documents(owner,kind,created,id);
                CREATE TABLE IF NOT EXISTS operations(owner TEXT, route TEXT, key TEXT, request_hash TEXT, payload TEXT, PRIMARY KEY(owner,route,key));
                CREATE TABLE IF NOT EXISTS drafts(owner TEXT, cohort TEXT, version INTEGER, payload TEXT, updated TEXT, PRIMARY KEY(owner,cohort));
                CREATE TABLE IF NOT EXISTS draft_archives(id TEXT PRIMARY KEY, owner TEXT, cohort TEXT, version INTEGER, payload TEXT, created TEXT);
                CREATE TABLE IF NOT EXISTS case_drafts(id TEXT PRIMARY KEY, owner TEXT, cohort TEXT, payload TEXT, updated TEXT);
                CREATE INDEX IF NOT EXISTS case_drafts_owner ON case_drafts(owner,cohort,updated,id);
                CREATE TABLE IF NOT EXISTS active_cases(owner TEXT, cohort TEXT, id TEXT, PRIMARY KEY(owner,cohort));
                CREATE TABLE IF NOT EXISTS login_attempts(client TEXT, created REAL);
                CREATE TABLE IF NOT EXISTS profiles(owner TEXT PRIMARY KEY, payload TEXT);
                PRAGMA user_version=1;
            """)

    @contextmanager
    def connect(self, immediate=False):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        # SQLite lower() only folds ASCII; case identifiers can be Cyrillic.
        db.create_function("unicode_lower", 1, lambda value: str(value).casefold() if value is not None else "", deterministic=True)
        try:
            if immediate:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def create_session(self, user, owner=None):
        token = secrets.token_urlsafe(48)
        owner = owner or user["username"]
        with self.connect() as db:
            profile = db.execute("SELECT payload FROM profiles WHERE owner=?", (owner,)).fetchone()
            if profile:
                user = {**user, **json.loads(profile[0])}
            result = {"user": user, "csrf_token": secrets.token_urlsafe(32)}
            db.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
            db.execute("DELETE FROM documents WHERE expires IS NOT NULL AND expires < ?", (time.time(),))
            db.execute("INSERT INTO sessions VALUES (?,?,?,?)", (digest(token), owner, encode(result), time.time()+7*86400))
        return token, result

    def update_profile(self, owner, profile, user):
        user = {**user, **profile}
        with self.connect(immediate=True) as db:
            db.execute("INSERT INTO profiles VALUES(?,?) ON CONFLICT(owner) DO UPDATE SET payload=excluded.payload", (owner, encode(profile)))
            for row in db.execute("SELECT token,payload FROM sessions WHERE owner=?", (owner,)).fetchall():
                payload = json.loads(row["payload"]); payload["user"] = user
                db.execute("UPDATE sessions SET payload=? WHERE token=?", (encode(payload), row["token"]))
        return user

    def session(self, token):
        with self.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE token=? AND expires>?", (digest(token or ""), time.time())).fetchone()
        if not row:
            raise Problem(401, "session_required", "Откройте локальную сессию или войдите в аккаунт.")
        return row["owner"], json.loads(row["payload"])

    def logout(self, token):
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE token=?", (digest(token),))

    def throttle(self, client):
        with self.connect(immediate=True) as db:
            db.execute("DELETE FROM login_attempts WHERE created<?", (time.time()-300,))
            count = db.execute("SELECT COUNT(*) FROM login_attempts WHERE client=?", (client,)).fetchone()[0]
            if count >= 15:
                raise Problem(429, "login_throttled", "Слишком много попыток входа. Повторите через пять минут.")
            db.execute("INSERT INTO login_attempts VALUES (?,?)", (client, time.time()))

    def put(self, owner, kind, payload, cohort=None, expires=None):
        identifier = payload.get("id") or secrets.token_hex(16)
        with self.connect() as db:
            db.execute("DELETE FROM documents WHERE expires IS NOT NULL AND expires < ?", (time.time(),))
            db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?)", (identifier, owner, kind, cohort, utcnow(), encode(payload), expires))
        return identifier

    def get(self, owner, kind, identifier):
        with self.connect() as db:
            row = db.execute("SELECT payload,expires FROM documents WHERE owner=? AND kind=? AND id=?", (owner, kind, identifier)).fetchone()
        if not row:
            raise Problem(404, "record_not_found", "Запись не найдена.")
        if row["expires"] is not None and row["expires"] < time.time():
            raise Problem(410, "record_expired", "Срок хранения предпросмотра истёк. Создайте новый.")
        return json.loads(row["payload"])

    def analyses(self, owner, cohort, query, cursor, start, end, limit):
        clauses, args = ["owner=?", "kind='analysis'"], [owner]
        if cohort:
            clauses.append("cohort=?"); args.append(cohort)
        if cursor:
            # Stable keyset order; IDs are unique and are part of the cursor.
            try:
                date, identifier = cursor.split("|", 1)
            except ValueError:
                raise Problem(422, "invalid_cursor", "Некорректный курсор истории.")
            clauses.append("(created,id)<(?,?)"); args.extend((date, identifier))
        if start:
            clauses.append("created>=?"); args.append(start)
        if end:
            clauses.append("created<=?"); args.append(end)
        if query:
            # json_extract keeps the search restricted to the public case identifier.
            clauses.append("instr(unicode_lower(json_extract(payload,'$.snapshot.input.case_id')),unicode_lower(?))>0"); args.append(query)
        with self.connect() as db:
            rows = db.execute("SELECT * FROM documents WHERE " + " AND ".join(clauses) + " ORDER BY created DESC,id DESC LIMIT ?", (*args, limit+1)).fetchall()
        page = rows[:limit]
        return {"items": [json.loads(r["payload"]) for r in page], "next_cursor": f"{page[-1]['created']}|{page[-1]['id']}" if len(rows)>limit else None}

    def draft(self, owner, cohort):
        with self.connect(immediate=True) as db:
            row = db.execute("SELECT * FROM drafts WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
            if not row:
                raise Problem(404, "draft_not_found", "Черновик ещё не сохранён.")
            identifier = self._ensure_case(db, owner, cohort, row)
            return {"id": identifier, "input": json.loads(row["payload"]), "version": row["version"], "updated_at": row["updated"]}

    def _ensure_case(self, db, owner, cohort, row):
        active = db.execute("SELECT id FROM active_cases WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
        if active:
            return active[0]
        if row:
            identifier = secrets.token_hex(16)
            db.execute("INSERT INTO case_drafts VALUES(?,?,?,?,?)", (identifier, owner, cohort, row["payload"], row["updated"]))
            db.execute("INSERT INTO active_cases VALUES(?,?,?)", (owner, cohort, identifier))
            return identifier
        return None

    def _write_active(self, db, owner, cohort, inp, version, row, identifier=None):
        active = self._ensure_case(db, owner, cohort, row)
        identifier = identifier or active or secrets.token_hex(16)
        updated = utcnow()
        payload = encode(inp)
        db.execute("INSERT INTO case_drafts VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,updated=excluded.updated", (identifier, owner, cohort, payload, updated))
        db.execute("INSERT INTO active_cases VALUES(?,?,?) ON CONFLICT(owner,cohort) DO UPDATE SET id=excluded.id", (owner, cohort, identifier))
        db.execute("INSERT INTO drafts VALUES(?,?,?,?,?) ON CONFLICT(owner,cohort) DO UPDATE SET version=excluded.version,payload=excluded.payload,updated=excluded.updated", (owner, cohort, version+1, payload, updated))
        return {"id": identifier, "input": inp, "version": version+1, "updated_at": updated}

    def write_draft(self, owner, cohort, inp, expected):
        with self.connect(immediate=True) as db:
            row = db.execute("SELECT * FROM drafts WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
            version = row["version"] if row else 0
            if expected != version:
                raise Problem(409, "draft_conflict", "Черновик изменён в другой вкладке. Загрузите сохранённую версию.")
            return self._write_active(db, owner, cohort, inp, version, row)

    def case_draft(self, owner, identifier):
        with self.connect() as db:
            row = db.execute("SELECT * FROM case_drafts WHERE owner=? AND id=?", (owner, identifier)).fetchone()
            if not row:
                raise Problem(404, "case_not_found", "Кейс не найден.")
            return {"id": row["id"], "input": json.loads(row["payload"]), "updated_at": row["updated"]}

    def cases(self, owner, cohort, query, cursor, limit):
        with self.connect(immediate=True) as db:
            current = db.execute("SELECT * FROM drafts WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
            active = self._ensure_case(db, owner, cohort, current)
            clauses, args = ["owner=?", "cohort=?"], [owner, cohort]
            if query:
                clauses.append("instr(unicode_lower(json_extract(payload,'$.case_id')),unicode_lower(?))>0"); args.append(query)
            if cursor:
                try:
                    updated, identifier = cursor.split("|", 1)
                except ValueError:
                    raise Problem(422, "invalid_cursor", "Некорректный курсор кейсов.")
                clauses.append("(updated,id)<(?,?)"); args.extend((updated, identifier))
            rows = db.execute("SELECT * FROM case_drafts WHERE " + " AND ".join(clauses) + " ORDER BY updated DESC,id DESC LIMIT ?", (*args, limit+1)).fetchall()
            items = []
            for row in rows[:limit]:
                inp = json.loads(row["payload"])
                items.append({"id": row["id"], "case_id": inp["case_id"], "cohort": cohort, "updated_at": row["updated"],
                    "contract_hash": inp["contract_hash"], "field_count": len(inp["values"]),
                    "filled_count": sum(value is not None and str(value).strip() != "" for value in inp["values"].values())})
            return {"items": items, "active_id": active,
                "next_cursor": f"{rows[limit-1]['updated']}|{rows[limit-1]['id']}" if len(rows)>limit else None}

    def create_case(self, owner, cohort, identifier, inp, expected):
        with self.connect(immediate=True) as db:
            row = db.execute("SELECT * FROM drafts WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
            existing = db.execute("SELECT * FROM case_drafts WHERE id=?", (identifier,)).fetchone()
            if existing:
                active = db.execute("SELECT id FROM active_cases WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
                if existing["owner"] == owner and existing["cohort"] == cohort and json.loads(existing["payload"]) == inp and active and active[0] == identifier:
                    return {"id": identifier, "input": inp, "version": row["version"], "updated_at": row["updated"]}
                raise Problem(409, "case_conflict", "Попытка создания уже обработана. Проверьте список кейсов.")
            version = row["version"] if row else 0
            if expected != version:
                raise Problem(409, "draft_conflict", "Черновик изменён в другой вкладке. Загрузите сохранённую версию.")
            return self._write_active(db, owner, cohort, inp, version, row, identifier)

    def select_case(self, owner, cohort, identifier, expected):
        with self.connect(immediate=True) as db:
            target = db.execute("SELECT * FROM case_drafts WHERE owner=? AND cohort=? AND id=?", (owner, cohort, identifier)).fetchone()
            if not target:
                raise Problem(404, "case_not_found", "Кейс не найден.")
            row = db.execute("SELECT * FROM drafts WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
            version = row["version"] if row else 0
            if expected != version:
                raise Problem(409, "draft_conflict", "Черновик изменён в другой вкладке. Загрузите сохранённую версию.")
            return self._write_active(db, owner, cohort, json.loads(target["payload"]), version, row, identifier)

    def _save_analysis(self, db, owner, analysis):
        db.execute("INSERT INTO documents VALUES(?,?,?,?,?,?,NULL)", (analysis["id"], owner, "analysis", analysis["snapshot"]["input"]["cohort"], analysis["snapshot"]["created_at"], encode(analysis)))

    def migrate_draft(self, owner, cohort, source, inp, expected_version):
        with self.connect(immediate=True) as db:
            row = db.execute("SELECT * FROM drafts WHERE owner=? AND cohort=?", (owner, cohort)).fetchone()
            version = row["version"] if row else 0
            if version != expected_version:
                raise Problem(409, "draft_conflict", "Черновик изменён в другой вкладке. Загрузите сохранённую версию.")
            originals = [source]
            if row and json.loads(row["payload"]) != source:
                originals.append(json.loads(row["payload"]))
            created = utcnow()
            for original in originals:
                db.execute("INSERT INTO draft_archives VALUES(?,?,?,?,?,?)", (secrets.token_hex(16), owner, cohort, version, encode(original), created))
            return self._write_active(db, owner, cohort, inp, version, row)

    def draft_archives(self, owner, cohort):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM draft_archives WHERE owner=? AND cohort=? ORDER BY created DESC,id DESC", (owner, cohort)).fetchall()
            return [{"id": row["id"], "input": json.loads(row["payload"]), "version": row["version"], "created_at": row["created"]} for row in rows]

    def _commit_operation(self, db, owner, route, key, recovery):
        analysis = recovery["analysis"]
        result = {"persistence": "saved", "calculation_id": analysis["id"], "analysis": analysis}
        try:
            self._save_analysis(db, owner, analysis)
            db.execute("INSERT INTO operations VALUES(?,?,?,?,?)", (owner, route, key, recovery["request_hash"], encode(result)))
            db.commit()
        except sqlite3.Error:
            db.rollback()
            return self._pending_calculation(recovery)
        return result

    @staticmethod
    def _pending_calculation(recovery):
        from datetime import datetime, timezone
        return {"persistence": "pending_retry", "calculation_id": recovery["analysis"]["id"], "snapshot": recovery["analysis"]["snapshot"],
                "retry_until": datetime.fromtimestamp(recovery["retry_until"], timezone.utc).isoformat(),
                "message": "Расчёт выполнен. Повторите сохранение; модель не будет вызвана заново."}

    def recover_operation(self, owner, route, key, retry=False):
        if not key or len(key)>100:
            raise Problem(422, "invalid_operation", "Некорректный идентификатор операции.")
        journal = self.journals / (digest([owner, route, key])+".json")
        # Serialize with inference/commit so status never observes an intermediate write.
        with self.connect(immediate=True) as db:
            row = db.execute("SELECT payload FROM operations WHERE owner=? AND route=? AND key=?", (owner, route, key)).fetchone()
            if row:
                _cleanup_saved_journal(journal)
                return {"status": "saved", "calculation": json.loads(row["payload"])}
            if not journal.exists():
                return {"status": "not_found", "calculation": None}
            recovery = json.loads(journal.read_text(encoding="utf-8"))
            if recovery["retry_until"] < time.time():
                raise Problem(410, "calculation_expired", "Срок повторного сохранения истёк. Проверьте историю перед новым расчётом.")
            result = self._commit_operation(db, owner, route, key, recovery) if retry else self._pending_calculation(recovery)
        if result["persistence"] == "saved":
            _cleanup_saved_journal(journal)
        return {"status": result["persistence"], "calculation": result}

    def operation(self, owner, route, key, request, build):
        if not key or len(key)>100:
            raise Problem(422, "idempotency_required", "Нужен ключ операции (до 100 символов).")
        request_hash = digest(request)
        journal = self.journals / (digest([owner, route, key])+".json")
        # A transaction serializes duplicate requests across threads/processes.
        with self.connect(immediate=True) as db:
            row = db.execute("SELECT * FROM operations WHERE owner=? AND route=? AND key=?", (owner, route, key)).fetchone()
            if row:
                if row["request_hash"] != request_hash:
                    raise Problem(409, "idempotency_conflict", "Этот ключ уже использован с другими данными.")
                _cleanup_saved_journal(journal)
                return json.loads(row["payload"])
            if journal.exists():
                recovery = json.loads(journal.read_text(encoding="utf-8"))
                if recovery["request_hash"] != request_hash:
                    raise Problem(409, "idempotency_conflict", "Этот ключ уже использован с другими данными.")
                if recovery["retry_until"] < time.time():
                    raise Problem(410, "calculation_expired", "Срок повторного сохранения истёк.")
                analysis = recovery["analysis"]
            else:
                analysis = build()
                recovery = {"request_hash": request_hash, "analysis": analysis, "retry_until": time.time()+86400}
                temporary = journal.with_suffix(".tmp")
                with temporary.open("w", encoding="utf-8") as stream:
                    stream.write(encode(recovery)); stream.flush(); os.fsync(stream.fileno())
                temporary.replace(journal)
            result = self._commit_operation(db, owner, route, key, recovery)
        if result["persistence"] == "saved":
            _cleanup_saved_journal(journal)
        return result
