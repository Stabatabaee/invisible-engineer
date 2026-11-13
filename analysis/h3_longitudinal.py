"""
H3 (robustness): over monthly runs, which system *flags* site-level collection
failures instead of failing silently?

Input: data/longitudinal/site_runs.csv (one row per site per monthly run, written
by agentic_pipeline/run_monthly.py).

Definitions (automated, applied identically to both systems):
  site-run failure   the site had live postings (A1 enumerated > 0, or the site was
                     reachable in an earlier month) but a system returned nothing
                     usable for it: B0 -> 0 jobs; A1 -> status not "ok".
  flagged            the system's own output marks the failure. A1 writes a status
                     per site (agent_failed / error / zero_results / ...). B0 has no
                     status output, so its failures are silent by construction.
Sites excluded on compliance grounds are reported separately, not as failures.

Writes analysis/results/h3_longitudinal.json, which evaluate.py adds to the Holm
correction alongside H1 and H2.
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]


def main():
    sr = pd.read_csv(ROOT / "data" / "longitudinal" / "site_runs.csv")
    sr = sr[sr.status != "excluded_compliance"].copy()
    reachable_before = set()
    rows = []
    for d, g in sr.sort_values("run_date").groupby("run_date"):
        for r in g.to_dict("records"):
            live = r["n_postings"] > 0 or r["hospital"] in reachable_before
            b0_fail = live and (pd.isna(r.get("b0_jobs")) or r["b0_jobs"] == 0)
            a1_fail = live and r["status"] != "ok"
            rows.append({"run_date": d, "hospital": r["hospital"], "b0_fail": b0_fail, "a1_fail": a1_fail,
                         "a1_flagged": a1_fail, "b0_flagged": False})
        reachable_before |= set(g.loc[g.n_postings > 0, "hospital"])
    t = pd.DataFrame(rows)
    fails = t[t.b0_fail | t.a1_fail]
    # flagged share among each system's own failures
    a1_share = fails.loc[fails.a1_fail, "a1_flagged"].mean() if fails.a1_fail.any() else float("nan")
    b0_share = 0.0 if fails.b0_fail.any() else float("nan")
    # paired sign test over failing site-runs:
    #   favors A1 -> B0 failed silently, while A1 either collected the site or flagged its failure
    #   favors B0 -> A1 failed silently (unflagged) while B0 collected the site
    a1_only = int(fails.b0_fail.sum())
    b0_only = int((fails.a1_fail & ~fails.a1_flagged & ~fails.b0_fail).sum())
    p = binomtest(a1_only, a1_only + b0_only, 0.5, alternative="greater").pvalue if a1_only + b0_only else 1.0
    out = {"estimate": f"B0 silent failures={int(fails.b0_fail.sum())}, A1 failures={int(fails.a1_fail.sum())} "
                       f"(flagged share {a1_share:.2f}); months={t.run_date.nunique()}",
           "ci": f"discordant site-runs favoring A1={a1_only}, favoring B0={b0_only}",
           "p_raw": float(p)}
    res = ROOT / "analysis" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "h3_longitudinal.json").write_text(json.dumps(out, indent=2))
    t.to_csv(res / "h3_site_runs_classified.csv", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
