"""Post hoc minimum detectable difference (MDD) for the Diebold-Mariano comparisons.

Not part of the pre-specified protocol (CHANGES_v2.md); reported in report Section 4.4.1
as a sensitivity analysis. For each pair of models, d(t) = |e1(t)| - |e2(t)| on the same
origins; the standard error of mean(d) uses the same autocovariance (lags 0..h-1) as the
DM test. MDD at 80% power, two-sided alpha = 0.05: (1.96 + 0.84) * SE.

Usage: python -m src.mdd   ->  results/tables/mdd.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

PRED = Path("results/predictions.csv")
OUT = Path("results/tables/mdd.csv")
PAIRS = [("rf", "xgb"), ("ens", "rf"), ("rf", "lstm"), ("xgb", "lstm"),
         ("rf", "naive"), ("xgb", "naive"), ("lstm", "naive"), ("ens", "naive")]
Z = 1.96 + 0.84


def se_mean(d: np.ndarray, h: int) -> float:
    n = len(d)
    c = d - d.mean()
    v = c @ c / n + 2 * sum(c[k:] @ c[:-k] / n for k in range(1, h))
    return float(np.sqrt(max(v, 1e-12) / n))


def main() -> None:
    p = pd.read_csv(PRED)
    wide = p.pivot_table(index=["h", "origin"], columns="model", values="pred")
    actual = p.groupby(["h", "origin"])["actual"].first()
    wide["lstm"] = wide[[c for c in wide.columns if c.startswith("lstm_s")]].mean(axis=1)
    wide["ens"] = (wide["rf"] + wide["xgb"] + wide["lstm"]) / 3

    rows = []
    for h in sorted(wide.index.get_level_values("h").unique()):
        a = actual.loc[h].to_numpy()
        w = wide.loc[h]
        naive_mae = np.abs(a - w["naive"].to_numpy()).mean()
        for m1, m2 in PAIRS:
            d = np.abs(a - w[m1].to_numpy()) - np.abs(a - w[m2].to_numpy())
            se = se_mean(d, int(h))
            rows.append({
                "h": h, "comparison": f"{m1} vs {m2}", "n": len(d),
                "observed_diff_pct_naive_mae": round(100 * abs(d.mean()) / naive_mae, 1),
                "mdd_cases": round(Z * se, 1),
                "mdd_pct_naive_mae": round(100 * Z * se / naive_mae, 1),
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
