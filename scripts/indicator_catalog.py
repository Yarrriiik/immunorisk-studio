"""Generate the public field inventory from model contracts, without patient data."""
import csv
from pathlib import Path

from src.indicators import CODES, IHD_FLAGS
from src.web.domain import NAMES, ROOT, schema


def catalog():
    for cohort in NAMES:
        fields = schema(cohort, ROOT / "artifacts")["features"]
        for index, field in enumerate(fields, 1):
            name = field["name"]
            if field["type"] == "categorical":
                status = "Категория"
            elif name in CODES or name in IHD_FLAGS or name == "Сопутствующая патология":
                status = "Числовой код"
            elif field["unit"]:
                status = "Указана"
            else:
                status = "Не подтверждена"
            profile = "8 и 24" if index <= 8 else "24" if index <= 24 else ""
            yield [cohort, index, name, field["type"], profile, status, field["unit"] or "", field["hint"] or ""]


def write_catalog(path: Path):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";", lineterminator="\n")
        writer.writerow(["Модель", "Позиция", "Название в схеме", "Тип", "Демопрофиль",
                         "Статус", "Единица", "Подсказка"])
        writer.writerows(catalog())


if __name__ == "__main__":
    write_catalog(ROOT / "docs" / "indicators.csv")
