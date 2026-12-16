"""Seed only the disposable QA server for pagination and XLSX UI checks."""
import json
from pathlib import Path
import httpx
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[1]


def main():
    # Deliberately fixed to the isolated hostname/port/account; no production option.
    with httpx.Client(base_url="http://localhost:8768/api/v1", timeout=30) as client:
        response = client.post("/auth/login", json={"username": "qa_researcher", "password": "synthetic-qa-only"})
        response.raise_for_status()
        client.headers["x-csrf-token"] = response.json()["csrf_token"]
        examples = {cohort: client.get("/examples", params={"cohort": cohort}).json()[0]["input"]
                    for cohort in ("sepsis", "peritonitis", "ihd", "il2_postcovid")}
        for index in range(23):
            data = examples[list(examples)[index % 4]].copy()
            data["case_id"] = f"ТЕСТ-Ёлка-QA-{index:02d}"
            response = client.post("/analyses", json=data, headers={"idempotency-key": f"qa-pagination-{index}"})
            response.raise_for_status()
        client.post("/auth/logout").raise_for_status()
    fixtures = ROOT / ".web-runtime" / "qa-fixtures"
    fixtures.mkdir(parents=True, exist_ok=True)
    book = Workbook()
    book.active.title = "Пустой"
    book.create_sheet("Заголовки").append(["Возраст"])
    sheet = book.create_sheet("Синтетические данные")
    sheet.append(["Возраст", "Шкала Глазго"])
    sheet.append([0, 12])
    sheet.append(["=1+1", 14])
    book.save(fixtures / "synthetic.xlsx")
    print("23 synthetic cases created; .web-runtime/qa-fixtures/synthetic.xlsx ready")


if __name__ == "__main__":
    main()
