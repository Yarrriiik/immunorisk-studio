"""Recheck aggregate scale evidence locally. Never print individual observations."""
import argparse
from pathlib import Path

import pandas as pd

from src.indicators import PERCENT_SCALES


def comparisons(cohort, df):
    """Yield the field and the absolute error for each complete comparison."""
    if cohort in {"sepsis", "ihd"}:
        for name in PERCENT_SCALES[cohort]:
            suffix = name[-2:] if name[-2:] in (".1", ".2") else ""
            hb, mcv, mch = (
                ("HGB Гемоглобин", "MCV Средний объем эритроцитов", "MCH Среднее содержание гемоглобина в эритр.")
                if cohort == "sepsis" else ("гемоглобин", "MCV", "MCH")
            )
            expected = df[hb + suffix] * df[mcv + suffix] / df[mch + suffix] / 10
            yield name, (df[name] - expected).abs(), 0.5
    elif cohort == "il2_postcovid":
        for suffix in ("", "_2"):
            for name, absolute in [
                ("Гранулоциты", "Гранулоциты абс." + suffix),
                ("NK", "NK" + suffix + "_abs"),
                ("NK CD57+", "NK CD57+" + suffix + " abs"),
                ("NK CD8+", "NK CD8+" + suffix + " abs"),
            ]:
                base = "Общие лейкоциты" if name == "Гранулоциты" else "Лимфоциты, абс"
                expected = df[name + suffix] * df[base + suffix] / 100
                yield name + suffix, (df[absolute] - expected).abs(), 1e-8
    elif cohort == "peritonitis":
        for suffix, base, cd62, cd23 in [
            ("", "Нейтрофилы, абс", "Neutrophil_CD62L+_abs1", "Neutrophil_CD23+_abs1"),
            (".1", "Neutrophil_abs_2", "Neutrop62L+_abs", "Neutrophil_CD23+_abs2"),
            (".2", "Neutrophil_abs", "Neutrophil_CD62L+_abs3", None),
        ]:
            for marker, absolute in (("CD62L", cd62), ("CD23", cd23)):
                if absolute:
                    name = "Neutrophil_" + marker + "+" + suffix
                    yield name, (df[absolute] - df[name] * df[base] / 100).abs(), 1e-8
        # The first block mixes two denominators. Only rows which distinguish
        # the two formulas provide independent evidence for the CD3+ scale.
        simple = df["лимф."] * df["CD3+CD4+"] / 100
        direct = (df["CD3+CD4+abs"] - simple).abs()
        nested = (df["CD3+CD4+abs"] - simple * df["CD3+"] / 100).abs()
        yield "CD3+", nested[direct > 1e-8], 1e-8
        yield "CD3+CD4+", pd.concat([direct, nested], axis=1).min(axis=1), 1e-8
        repeated = df["лимф..1"] * df["CD3+CD4+.1"] / 100
        yield "CD3+CD4+.1", (df["CD3+CD4+abs.1"] - repeated).abs(), 1e-8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("private_data/prepared"))
    args = parser.parse_args()
    passed = True
    for cohort, names in PERCENT_SCALES.items():
        df = pd.read_parquet(args.data_dir / f"{cohort}.parquet")
        checked = set()
        for name, errors, tolerance in comparisons(cohort, df):
            checked.add(name)
            n = errors.count()
            matches = (errors <= tolerance).sum()
            # Regression guard for the reviewed files, not a medical cutoff.
            minimum = 0.95 if tolerance == 0.5 else 1.0
            ok = n >= 20 and matches >= minimum * n and df[name].dropna().between(0, 100).all()
            print(cohort, name, f"{matches}/{n}", "OK" if ok else "REVIEW")
            passed &= bool(ok)
        if checked != set(names):
            raise ValueError(f"{cohort}: inconsistent scale inventory")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
