"""Capture synthetic real-model exports and local timings into QA evidence."""
import csv
import copy
import io
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from src.web.app import create_app


def main():
    output = ROOT / "qa" / "evidence" / "exports"
    output.mkdir(parents=True, exist_ok=True)
    measurements = []
    with tempfile.TemporaryDirectory() as runtime, TestClient(create_app(runtime=runtime, users_file=Path(runtime) / "users.json")) as client:
        client.headers["x-csrf-token"] = client.post("/api/v1/auth/demo").json()["csrf_token"]
        records = []
        for cohort in ("sepsis", "peritonitis", "ihd", "il2_postcovid"):
            inp = client.get("/api/v1/examples", params={"cohort": cohort}).json()[1]["input"]
            inp["case_id"] = "QA-<&>-" + cohort + "-" + "К" * 60
            inp["reference"]["sofa"] = 0
            start = time.perf_counter()
            response = client.post("/api/v1/analyses", json=inp, headers={"idempotency-key": cohort})
            elapsed = (time.perf_counter()-start)*1000
            assert response.status_code == 200, response.text
            record = response.json()["analysis"]
            measurements.append({"cohort": cohort, "request_ms": round(elapsed, 2), "feature_count": len(inp["values"]), "model_id": record["snapshot"]["model"]["id"]})
            records.append((cohort, record))
        base = records[0][1]
        inp = copy.deepcopy(base["snapshot"]["input"])
        inp["values"]["Возраст"] = 0
        preview = client.post(f"/api/v1/analyses/{base['id']}/scenarios/preview", json={"input": inp}).json()
        saved = client.post(f"/api/v1/analyses/{base['id']}/scenarios", json={"preview_id": preview["preview_id"]}, headers={"idempotency-key": "scenario"}).json()["analysis"]
        records.append(("sepsis-scenario", saved))
        for name, record in records:
            for fmt in ("json", "csv", "pdf"):
                response = client.get(f"/api/v1/analyses/{record['id']}/export", params={"format": fmt})
                assert response.status_code == 200, response.text
                (output / f"{name}.{fmt}").write_bytes(response.content)
                if fmt == "json":
                    assert response.json()["analysis"] == record
                    assert bool(response.json()["parent"]) == bool(record["parent_id"])
                if fmt == "csv":
                    rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
                    assert {r["analysis_id"] for r in rows} == ({record["id"], record["parent_id"]} if record["parent_id"] else {record["id"]})
                    assert any(r["section"] == "reference" and r["value"] == "0.0" for r in rows)
    (output.parent / "export-audit.json").write_text(json.dumps({"synthetic": True,
        "conditions": "Windows, local TestClient, sequential first request per cohort; includes hashing/loading/SQLite, not a load test",
        "measurements": measurements, "formats": ["json", "csv", "pdf"], "packages": len(records)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    main()
