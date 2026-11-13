"""
National estimates of hidden ISE demand (two-phase design).

Phase 1: the production cascade labels every posting in the national stratified sample
         (title strata K and N in full, C at 5%; weight w = 1 / inclusion probability):
         Gemma-4-12B on all; Qwen3.5-9B with reasoning re-checks Gemma's positives.
Phase 2: an independent frontier-model reference (two blind runs + adjudication, full codebook)
         on a subsample drawn within cells (title stratum h) x (Gemma label g), see
         national_phase2_sample.py. Inside Gemma-positive cells the second-opinion outcome v
         (confirmed / rejected) is used as a post-stratifier.
Estimator (double expansion, ratio within cells): for each phase-1 cell c = (h, g, v)
         N_rel,c = W_c * sum_{i in s2 & c} w_i y_i / sum_{i in s2 & c} w_i,   W_c = sum_{i in c} w_i
         falling back to the (h, g) cell when a post-stratum has no phase-2 unit.
         Hidden share = relevant postings outside stratum K (titles failing the TitleScan rule)
         / all relevant postings.
CIs:     bootstrap (2,000): phase-2 units resampled within (h, g) cells, and phase-1 units of the
         5% clinical-title stratum C resampled within hospital (strata K and N are censuses).
Zero cells: a sensitivity bound replaces the rate of every cell with no observed positive by its
         one-sided 95% upper limit 1 - 0.05^(1/n) (rule-of-three type), so the reader sees how much
         relevant demand could hide in large, rarely-positive cells.
Also:    accuracy of the deployed national cascade against the reference (two-phase weighted);
         region and system-type breakdowns by cell-rate imputation.

    .venv/bin/python analysis/national_estimates.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
NAT = ROOT / "data" / "national" / "2026-10-03"
VAL = NAT / "validation"
OUT = ROOT / "analysis" / "results" / "national"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000
PILOT_TYPE = {"Children’s Hospital of Philadelphia": "pediatric", "Northwell Health": "system",
              "New York-Presbyterian": "academic", "Memorial Sloan Kettering": "specialty",
              "NYU Langone Health": "academic", "Montefiore Medical Center": "academic",
              "Hackensack Meridian Health": "system", "Valley Health System": "community",
              "St. Joseph’s Wayne Hospital": "community", "Holy Name": "community"}


def load_phase1():
    s = pd.read_json(NAT / "sample.jsonl", lines=True).drop(columns=["description", "extra"], errors="ignore")
    g = pd.concat([pd.read_json(p, lines=True)[["posting_id", "ie_relevance", "role_category", "entry_level"]]
                   for p in sorted(NAT.glob("gemma_shard*.jsonl"))]).rename(columns={"ie_relevance": "gemma"})
    v = pd.concat([pd.read_json(p, lines=True)[["posting_id", "ie_relevance"]]
                   for p in sorted(NAT.glob("qwen9b_think_verify*.jsonl"))]) \
        .drop_duplicates("posting_id").rename(columns={"ie_relevance": "verify"})
    d = s.merge(g, on="posting_id", how="left").merge(v, on="posting_id", how="left")
    d["flag"] = (d.gemma.eq("relevant") & d.verify.eq("relevant")).astype(int)
    d["post"] = np.where(d.gemma.eq("relevant"),
                         np.where(d.verify.isna(), "pending", np.where(d.verify.eq("relevant"), "confirmed", "rejected")), "-")
    d["cell2"] = d.stratum + "|" + d.gemma.fillna("missing")
    d["cell"] = d.cell2 + "|" + d.post
    sites = {x["hospital"]: x for x in yaml.safe_load(open(ROOT / "agentic_pipeline/config/sites_us100.yaml"))["sites"]}
    d["region"] = d.hospital.map(lambda h: sites.get(h, {}).get("region") or "Northeast")
    d["type"] = d.hospital.map(lambda h: sites.get(h, {}).get("type") or PILOT_TYPE.get(h, "other"))
    return d


def load_phase2(label="y"):
    """label 'y': relevant only (main); 'y_bpos': relevant or borderline (sensitivity)."""
    p = VAL / "validation_reference.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p)
    return r[["posting_id", label]].rename(columns={label: "y"}).astype({"y": int})


def cell_rates(m, upper=False):
    """Weighted positive rate per phase-1 cell (with (h, g) fallback); m = phase-2 units."""
    def rate(x):
        if upper and x.y.sum() == 0:
            return 1 - 0.05 ** (1 / len(x))
        return float(np.sum(x.weight * x.y) / np.sum(x.weight))
    by_cell = {c: rate(x) for c, x in m.groupby("cell")}
    by_cell2 = {c: rate(x) for c, x in m.groupby("cell2")}
    return by_cell, by_cell2


def impute(d, m, upper=False):
    by_cell, by_cell2 = cell_rates(m, upper)
    return d.cell.map(by_cell).fillna(d.cell2.map(by_cell2)).fillna(0.0)


def totals(d, p):
    tot = float(np.sum(d.weight * p))
    hid = float(np.sum((d.weight * p)[d.stratum != "K"]))
    return tot, (hid / tot if tot else np.nan)


def cascade_accuracy(d, m):
    """Weighted precision / recall of the national cascade flag against the reference (two-phase weights)."""
    m = m[m.post != "pending"]
    w2 = m.weight * m.cell2.map(d.groupby("cell2").weight.sum() / m.groupby("cell2").weight.sum())
    tp = np.sum(w2 * (m.y == 1) * (m.flag == 1)); fp = np.sum(w2 * (m.y == 0) * (m.flag == 1))
    fn = np.sum(w2 * (m.y == 1) * (m.flag == 0))
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    return p, r, (2 * p * r / (p + r) if p and r else np.nan)


def main():
    import sys
    label = "y_bpos" if "--borderline-positive" in sys.argv else "y"
    suffix = "_bpos" if label == "y_bpos" else ""
    d = load_phase1()
    res = {"phase1": {"postings_sampled": len(d), "postings_represented": float(d.weight.sum()),
                      "gemma_relevant": int(d.gemma.eq("relevant").sum()),
                      "verified": int(d.verify.notna().sum()), "flagged": int(d.flag.sum()),
                      "flagged_weighted": float(d.weight[d.flag == 1].sum()),
                      "hidden_share_of_flagged": float(d.weight[(d.flag == 1) & (d.stratum != "K")].sum()
                                                       / d.weight[d.flag == 1].sum())}}
    ph2 = load_phase2(label)
    if ph2 is None:
        print(json.dumps(res, indent=2)); print("no phase-2 reference yet")
        return
    m = d.merge(ph2, on="posting_id")
    p = impute(d, m)
    tot, hid = totals(d, p)
    tot_u, hid_u = totals(d, impute(d, m, upper=True))
    rng = np.random.default_rng(0)
    boots, accb = [], []
    groups = [x for _, x in m.groupby("cell2")]
    kn = d[d.stratum != "C"]
    cgroups = [x for _, x in d[d.stratum == "C"].groupby("hospital")]
    for _ in range(N_BOOT):
        seed = lambda: int(rng.integers(1 << 31))
        mb = pd.concat([x.sample(len(x), replace=True, random_state=seed()) for x in groups])
        db = pd.concat([kn] + [x.sample(len(x), replace=True, random_state=seed()) for x in cgroups])
        boots.append(totals(db, impute(db, mb)))
        accb.append(cascade_accuracy(d, mb))
    boots, accb = np.array(boots), np.array(accb)
    prec, rec, f1 = cascade_accuracy(d, m)
    pending = int(d.post.eq("pending").sum())
    res["phase2"] = {"n": len(m), "positives": int(m.y.sum()),
                     "by_cell": m.groupby("cell").y.agg(["size", "sum"]).reset_index().values.tolist()}
    res["corrected"] = {"relevant_postings": tot, "relevant_ci": np.percentile(boots[:, 0], [2.5, 97.5]).tolist(),
                        "prevalence": tot / d.weight.sum(), "hidden_share": hid,
                        "hidden_share_ci": np.nanpercentile(boots[:, 1], [2.5, 97.5]).tolist(),
                        "hidden_share_lower95_one_sided": float(np.nanpercentile(boots[:, 1], 5)),
                        "zero_cell_upper_sensitivity": {"relevant_postings": tot_u, "hidden_share": hid_u}}
    res["cascade_vs_reference"] = {"pending_verification": pending, "precision": prec, "recall": rec, "f1": f1,
                                   "precision_ci": np.nanpercentile(accb[:, 0], [2.5, 97.5]).tolist(),
                                   "recall_ci": np.nanpercentile(accb[:, 1], [2.5, 97.5]).tolist()}
    # exact interval for zero/one-positive cells; screen recall (Gemma relevant or borderline) vs the reference
    from scipy.stats import beta
    cells = []
    for c, x in m.groupby("cell"):
        k, n = int(x.y.sum()), len(x)
        lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
        hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
        cells.append({"cell": c, "n": n, "positives": k, "cp_low": lo, "cp_high": hi,
                      "represented": float(d.weight[d.cell == c].sum())})
    pd.DataFrame(cells).to_csv(OUT / f"phase2_cells{suffix}.csv", index=False)
    w2 = m.weight * m.cell2.map(d.groupby("cell2").weight.sum() / m.groupby("cell2").weight.sum())
    screen = m.gemma.isin(["relevant", "borderline"])
    res["screen_recall_vs_reference"] = float(np.sum(w2 * screen * m.y) / np.sum(w2 * m.y))
    rc = m[m.y == 1].assign(w2=w2[m.y == 1])
    ref_roles = pd.read_csv(VAL / "validation_reference.csv")[["posting_id", "role_category"]].rename(columns={"role_category": "ref_role"})
    rc = rc.merge(ref_roles, on="posting_id")
    res["role_mix_weighted"] = (rc.groupby("ref_role").w2.sum() / rc.w2.sum()).sort_values(ascending=False).round(3).to_dict()
    # breakdowns by cell-rate imputation
    d["p"] = p
    rows = []
    for key in ("region", "type"):
        for k, g in d.groupby(key):
            t, h = totals(g, g.p)
            rows.append({"by": key, "group": k, "systems": g.hospital.nunique(), "postings": float(g.weight.sum()),
                         "relevant": t, "prevalence": t / g.weight.sum(), "hidden_share": h})
    pd.DataFrame(rows).to_csv(OUT / f"breakdowns{suffix}.csv", index=False)
    sys_rows = d.groupby("hospital").apply(lambda g: pd.Series({"postings": g.weight.sum(), "relevant": np.sum(g.weight * g.p)}),
                                           include_groups=False)
    sys_rows["per_1000"] = 1000 * sys_rows.relevant / sys_rows.postings
    sys_rows.sort_values("relevant", ascending=False).to_csv(OUT / f"by_system{suffix}.csv")
    full = sys_rows[sys_rows.postings >= 50]
    res["systems"] = {"n_full_scale": int(len(full)), "median_relevant_per_1000": float(full.per_1000.median()),
                      "iqr_relevant_per_1000": full.per_1000.quantile([0.25, 0.75]).tolist()}
    (OUT / f"national_estimates{suffix}.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
