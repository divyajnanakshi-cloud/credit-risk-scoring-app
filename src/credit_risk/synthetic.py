"""Generate a small synthetic dataset with the expected schema (for demos and tests only).

The numbers are random and carry no real-world meaning; use the real training
file to get meaningful models.

    python -m credit_risk.synthetic --rows 500 --out data/synthetic_credit.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EMPLOYMENT = ["Employed", "Self-Employed", "Unemployed"]
MARITAL = ["Single", "Married", "Divorced"]
EDUCATION = ["High School", "Bachelor", "Master", "PhD"]


def make_synthetic(n_rows: int = 500, seed: int = 0, with_target: bool = True) -> pd.DataFrame:
    """Return ``n_rows`` random applicants (plus a toy CREDIT_SCORE if ``with_target``)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "AGE": rng.integers(21, 70, n_rows),
        "INCOME": rng.integers(15_000, 150_000, n_rows),
        "EMPLOYMENT_STATUS": rng.choice(EMPLOYMENT, n_rows),
        "LOAN_AMOUNT": rng.integers(1_000, 60_000, n_rows),
        "LOAN_TERM": rng.choice([12, 24, 36, 48, 60], n_rows),
        "INTEREST_RATE": rng.uniform(3, 25, n_rows).round(2),
        "NUM_OF_DEPENDENTS": rng.integers(0, 5, n_rows),
        "MARITAL_STATUS": rng.choice(MARITAL, n_rows),
        "EDUCATION_LEVEL": rng.choice(EDUCATION, n_rows),
    })
    if with_target:
        score = (650 + 0.0015 * df["INCOME"] - 0.002 * df["LOAN_AMOUNT"]
                 - 4 * df["INTEREST_RATE"] - 8 * df["NUM_OF_DEPENDENTS"]
                 + 40 * (df["EMPLOYMENT_STATUS"] == "Employed")
                 + rng.normal(0, 15, n_rows))
        df["CREDIT_SCORE"] = score.clip(300, 900).round(0)
    return df


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-target", action="store_true", help="Omit CREDIT_SCORE (scoring input)")
    p.add_argument("--out", default="data/synthetic_credit.csv")
    a = p.parse_args(argv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    make_synthetic(a.rows, a.seed, not a.no_target).to_csv(a.out, index=False)
    print(f"Wrote {a.rows} synthetic rows to {a.out}")


if __name__ == "__main__":
    main()
