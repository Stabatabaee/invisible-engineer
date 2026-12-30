"""
Influence and weight diagnostics for the large-system two-phase estimate (paper Sections 3.6.1 and 4.2.2).

Each Phase 2 unit i in cell c carries the effective weight  e_i = W_c * w_i / sum_{j in s2 & c} w_j,
so the estimate is  N_rel = sum_i e_i y_i  (plus the (h, g) fallback for empty post-strata).
Reported against the frontier-model Phase 2 reference:
  - Kish effective sample size of e over Phase 2 units, overall and among positives
  - the share of N_rel carried by the single largest and the five largest positives
  - leave-one-out: N_rel and the hidden share with each positive removed (max change)
  (Weight trimming is not reported: effective weights are equal within a cell, so trimming that keeps
   cell totals changes nothing. The influence comes from small Phase 2 samples in large cells, which
   additional Phase 2 labeling in those cells would address.)
  - the estimate without the two large first-stage-negative cells (N|not_relevant, C|not_relevant),
    i.e. demand the screen can see, as a lower reference point

Writes analysis/results/weight_diagnostics/diagnostics_claude.json and leave_one_out_claude.csv.

    .venv/bin/python analysis/weight_diagnostics.py
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
ne = importlib.import_module("national_estimates")
OUT = ROOT / "analysis" / "results" / "weight_diagnostics"
BIG_NEG = ["N|not_relevant|-", "C|not_relevant|-"]


def effective(d, m):
    """Phase-2 units with effective weights; cells without a phase-2 unit borrow their (h, g) cell."""
    W = d.groupby("cell").weight.sum()
    m = m.copy()
    # phase-1 weight of post-strata with no phase-2 unit is spread over the (h, g) cell, as in impute()
    extra = d[~d.cell.isin(set(m.cell))].groupby("cell2").weight.sum()
    share2 = m.groupby("cell2").weight.transform("sum")
    m["e"] = m.cell.map(W) * m.weight / m.groupby("cell").weight.transform("sum") \
        + m.cell2.map(extra).fillna(0.0) * m.weight / share2
    return m


def estimate(m):
    tot = float(np.sum(m.e * m.y))
    hid = float(np.sum((m.e * m.y)[m.stratum != "K"]))
    return tot, (hid / tot if tot else np.nan)


def kish(e):
    return float(e.sum() ** 2 / np.sum(e ** 2)) if len(e) else 0.0


def run(reference):
    d = ne.load_phase1()
    ref = ne.load_phase2("y")
    m = effective(d, d.merge(ref, on="posting_id"))
    tot, hid = estimate(m)
    pos = m[m.y == 1].sort_values("e", ascending=False)
    loo = []
    for i in pos.index:
        t, h = estimate(m.drop(i))
        loo.append((pos.loc[i, "posting_id"], pos.loc[i, "cell"], float(pos.loc[i, "e"]), t, h))
    loo = pd.DataFrame(loo, columns=["posting_id", "cell", "e", "total_without", "hidden_without"])
    base_check = ne.totals(d, ne.impute(d, d.merge(ref, on="posting_id")))

    def recall(x):  # cascade recall against the reference, effective weights
        return float(np.sum(x.e * x.y * x.flag) / np.sum(x.e * x.y))
    res = {
        "reference": reference, "phase2_n": int(len(m)), "positives": int(m.y.sum()),
        "estimate": {"relevant": tot, "hidden_share": hid},
        "matches_published_estimator": bool(abs(base_check[0] - tot) < 1e-6 * max(tot, 1)),
        "kish_ess_all": kish(m.e), "kish_ess_positives": kish(pos.e),
        "largest_positive": {"posting_id": pos.posting_id.iloc[0], "cell": pos.cell.iloc[0],
                             "effective_weight": float(pos.e.iloc[0]),
                             "share_of_estimate": float(pos.e.iloc[0] / tot)},
        "top5_share_of_estimate": float(pos.e.head(5).sum() / tot),
        "leave_one_out": {"min_total": float(loo.total_without.min()), "max_total": float(loo.total_without.max()),
                          "min_hidden": float(loo.hidden_without.min()), "max_hidden": float(loo.hidden_without.max())},
        "cascade_recall": {"all": recall(m), "without_largest_positive": recall(m.drop(pos.index[0])),
                           "leave_one_out_min": min(recall(m.drop(i)) for i in pos.index),
                           "leave_one_out_max": max(recall(m.drop(i)) for i in pos.index)},
        "without_big_negative_cells": dict(zip(["relevant", "hidden_share"],
                                               estimate(m[~m.cell.isin(BIG_NEG)]))),
        "big_negative_cells": {c: {"n": int((m.cell == c).sum()), "positives": int(m.y[m.cell == c].sum()),
                                   "represented": float(d.weight[d.cell == c].sum())} for c in BIG_NEG},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"diagnostics_{reference}.json").write_text(json.dumps(res, indent=2))
    loo.to_csv(OUT / f"leave_one_out_{reference}.csv", index=False)
    print(json.dumps(res, indent=2))



if __name__ == "__main__":
    run("claude")
