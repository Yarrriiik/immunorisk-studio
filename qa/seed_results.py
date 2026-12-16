"""Seed four result/comparison examples only in the disposable QA environment."""
import copy
import json
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    evidence = []
    # Fixed local destination and synthetic account; never accepts a production URL.
    with httpx.Client(base_url="http://localhost:8768/api/v1", timeout=60) as client:
        response = client.post("/auth/login", json={"username": "qa_researcher", "password": "synthetic-qa-only"})
        response.raise_for_status()
        client.headers["x-csrf-token"] = response.json()["csrf_token"]
        for cohort in ("sepsis", "peritonitis", "ihd", "il2_postcovid"):
            response = client.get(f"/cohorts/{cohort}/schema")
            response.raise_for_status()
            schema = response.json()
            response = client.get("/examples", params={"cohort": cohort})
            response.raise_for_status()
            data = copy.deepcopy(response.json()[-1]["input"])
            data["case_id"] = f"QA-RESULTS-{cohort}"
            data["values"] = {**{f["name"]: None for f in schema["features"]}, **data["values"]}
            field = next(f["name"] for f in schema["features"] if f["type"] == "numeric")
            data["values"][field] = 0
            if cohort in ("sepsis", "peritonitis"):
                data["reference"] = {"sofa": 0}
            response = client.post("/analyses", json=data, headers={"idempotency-key": f"qa-results-{cohort}"})
            response.raise_for_status()
            baseline = response.json()["analysis"]
            candidate = copy.deepcopy(baseline["snapshot"]["input"])
            candidate["values"][field] = "65,5"
            response = client.post(f"/analyses/{baseline['id']}/scenarios/preview", json={"input": candidate})
            response.raise_for_status()
            preview = response.json()
            response = client.post(f"/analyses/{baseline['id']}/scenarios", json={"preview_id": preview["preview_id"]}, headers={"idempotency-key": f"qa-results-scenario-{cohort}"})
            response.raise_for_status()
            scenario = response.json()["analysis"]
            assert scenario["snapshot"]["input"]["values"][field] == 65.5
            response = client.get(f"/analyses/{baseline['id']}")
            response.raise_for_status()
            assert response.json() == baseline, "The baseline snapshot must stay immutable"
            evidence.append({"cohort": cohort, "baseline_id": baseline["id"], "scenario_id": scenario["id"], "changed_field": field, "baseline_prediction": baseline["snapshot"]["prediction"], "scenario_prediction": scenario["snapshot"]["prediction"], "normalized_changes": preview["changed_features"], "baseline_unchanged": True})
        client.post("/auth/logout").raise_for_status()
    path = ROOT / "qa/evidence/2026-10-08-results-api.json"
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
