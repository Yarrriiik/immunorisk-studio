'''
Запуск через: python -m src.predict_cli --cohort ihd --input templates/ihd_template.csv
'''

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.predict import PredictionError, predict_df

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--input", required=True, help="CSV, XLSX or JSON file")
    ap.add_argument("--output", help="Optional JSON result path")
    ap.add_argument(
        "--strict-missing", action="store_true",
        help="Fail if any model column is absent instead of filling it with NaN",
    )
    args = ap.parse_args()

    input_path = Path(args.input)
    if input_path.suffix.lower() == ".xlsx":
        df = pd.read_excel(input_path)
    elif input_path.suffix.lower() == ".json":
        raw = json.loads(input_path.read_text(encoding="utf-8-sig"))
        df = pd.DataFrame(raw if isinstance(raw, list) else [raw])
    else:
        df = pd.read_csv(input_path)

    try:
        result = predict_df(args.cohort, df, strict_missing=args.strict_missing)
    except PredictionError as exc:
        ap.error(str(exc))
    output = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()
