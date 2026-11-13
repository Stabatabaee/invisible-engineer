"""
Evaluation of every system against a reference standard (RQ1, H1, H2, H4).

Reference (--reference):
    silver (default)  majority vote of the fixed 5-model panel (analysis/silver_standard.py).
                      Panel members are scored against the other four (leave-one-out,
                      ties excluded). Metrics mean "agreement with the model consensus".
    human             annotations_<A>.csv / adjudicated.csv, if human labels ever exist.

Inputs (all under data/gold_standard/<snapshot>/):
    sample_full.jsonl          sample with stratum, inclusion weight, b0_match
    silver_labels.csv          panel votes (silver_standard.py)
    annotations_<A>.csv        optional human labels
    predictions/*.jsonl        one file per system variant (classify_postings.py)

Outputs (analysis/results/eval_<snapshot>/):
    agreement.csv              Cohen's kappa between annotators
    system_metrics.csv         weighted precision / recall / F1 with bootstrap 95% CIs
    hidden_share.csv           H1: share of ISE-relevant postings without a B0 keyword
    mcnemar.csv                paired tests vs. the B0 rule baseline

Positive class: ie_relevance == "relevant" (main analysis). The sensitivity
analysis also counts "borderline" as positive (--borderline-positive).

    .venv/bin/python analysis/evaluate.py --snapshot 2026-10-02
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agentic_pipeline"))
from fetch_descriptions import UNAVAILABLE  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis"))
from silver_standard import PANEL, consensus  # noqa: E402
N_BOOT = 2000


def load_gold(gdir: Path, borderline_positive: bool, reference: str = "silver", unanimous_only: bool = False):
    sample = pd.read_json(gdir / "sample_full.jsonl", lines=True)
    ann = {p.stem.replace("annotations_", ""): pd.read_csv(p) for p in gdir.glob("annotations_*.csv")}
    agreement = []
    pos = ("relevant", "borderline") if borderline_positive else ("relevant",)
    if reference == "silver":
        votes = pd.read_csv(gdir / "silver_labels.csv")
        if unanimous_only:  # sensitivity: only postings all panel members agree on
            votes = votes[votes.n_relevant_votes.isin([0, len(PANEL)])]
        votes["y"] = consensus(votes, PANEL, pos)
        for m in PANEL:
            votes["y_loo__" + m] = consensus(votes, [x for x in PANEL if x != m], pos)
        ties = votes.y.isna().sum()
        print(f"[silver] reference = majority of {len(PANEL)}-model panel; {ties} ties excluded")
        keep = ["posting_id", "y"] + ["y_loo__" + m for m in PANEL]
        df = sample.merge(votes.loc[votes.y.notna(), keep], on="posting_id")
        ann = {k: v for k, v in ann.items() if k == "author"}  # only used for R9 flags
        return _drop_invalid(df, ann), pd.DataFrame(agreement)
    for a, b in combinations(sorted(ann), 2):
        m = ann[a].merge(ann[b], on="posting_id", suffixes=("_a", "_b"))
        for col in ("ie_relevance", "role_category"):
            agreement.append({"pair": f"{a}-{b}", "field": col, "n": len(m),
                              "kappa": cohen_kappa_score(m[f"{col}_a"], m[f"{col}_b"]),
                              "raw_agreement": (m[f"{col}_a"] == m[f"{col}_b"]).mean()})
    if (gdir / "adjudicated.csv").exists():
        gold = pd.read_csv(gdir / "adjudicated.csv")
    elif len(ann) >= 2:
        a, b = sorted(ann)[:2]
        m = ann[a].merge(ann[b], on="posting_id", suffixes=("_a", "_b"))
        m = m[m.ie_relevance_a == m.ie_relevance_b]
        gold = m.rename(columns={"ie_relevance_a": "ie_relevance"})[["posting_id", "ie_relevance"]]
        print(f"[note] no adjudicated.csv: using {len(gold)} postings where {a} and {b} agree")
    elif len(ann) == 1:
        gold = next(iter(ann.values()))
        print("[note] single annotator: PRELIMINARY results only")
    else:
        raise SystemExit("No human annotations found (use --reference silver).")
    gold = gold.assign(y=gold.ie_relevance.isin(pos).astype(int))
    df = sample.merge(gold[["posting_id", "y"]], on="posting_id")
    return _drop_invalid(df, ann), pd.DataFrame(agreement)


def _drop_invalid(df, ann):
    # Codebook rule R9: drop invalid (expired / unavailable) postings, as flagged by
    # any annotator or by the expired-page pattern used in fetch_descriptions.py.
    flagged = set()
    for a in ann.values():
        if "invalid_posting" in a:
            flagged |= set(a.loc[a.invalid_posting.astype(str).str.lower() == "true", "posting_id"])
    auto = df.description.fillna("").str[:3000].map(lambda t: bool(UNAVAILABLE.search(t)))
    flagged |= set(df.loc[auto, "posting_id"])
    if flagged:
        print(f"[R9] excluding {len(flagged & set(df.posting_id))} invalid postings")
    return df[~df.posting_id.isin(flagged)].reset_index(drop=True)


def weighted_prf(y, yhat, w):
    tp = np.sum(w * (y == 1) * (yhat == 1))
    fp = np.sum(w * (y == 0) * (yhat == 1))
    fn = np.sum(w * (y == 1) * (yhat == 0))
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f = 2 * p * r / (p + r) if p and r and not np.isnan(p + r) else np.nan
    return p, r, f


def boot_ci(df, ycol, w, fn, rng):
    """Stratified bootstrap (resample within sampling strata)."""
    stats = []
    groups = [g.index.values for _, g in df.groupby("stratum")]
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        d = df.loc[idx]
        stats.append(fn(d["y"].values, d[ycol].values, d[w].values))
    arr = np.array(stats, dtype=float)
    return np.nanpercentile(arr, 2.5, axis=0), np.nanpercentile(arr, 97.5, axis=0)


# ------------------------------------------------------------------ prespecified tests
A1 = "qwen3.6_35b-a3b__full"
LARGE = ("llama3.3_70b", "gpt-oss_120b")   # >= 70B parameters
H1_THRESHOLD, H2_NI_MARGIN, H4_MARGIN = 0.50, 0.10, 0.05


def _boot_idx(df, rng):
    return np.concatenate([rng.choice(g.index.values, len(g), replace=True)
                           for _, g in df.groupby("stratum")])


def _hidden_share(d):
    rel = d[d.y == 1]
    return np.sum(rel.weight * (~rel.b0_match.astype(bool))) / np.sum(rel.weight) if len(rel) else np.nan


def _holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def prespecified_tests(df, systems, out, reference="silver"):
    rng = np.random.default_rng(20261002)
    boots = [_boot_idx(df, rng) for _ in range(N_BOOT)]
    res = []

    # H1: hidden share > 0.50 (one-sided, bootstrap)
    hs = np.array([_hidden_share(df.loc[i]) for i in boots])
    res.append({"hypothesis": "H1", "estimate": _hidden_share(df),
                "ci": f"95% lower bound {np.nanpercentile(hs, 5):.3f}",
                "p_raw": float(np.nanmean(hs <= H1_THRESHOLD))})

    # H2: recall(A1) > recall(B0) AND precision(A1) - precision(B0) > -0.10 (intersection-union)
    if A1 in systems:
        def pr(d, col):
            p, r, _ = weighted_prf(d.y.values, d[col].values, d.weight.values)
            return p, r
        diffs = np.array([np.subtract(pr(df.loc[i], A1), pr(df.loc[i], "B0_rule")) for i in boots])
        p_rec = float(np.nanmean(diffs[:, 1] <= 0))
        p_ni = float(np.nanmean(diffs[:, 0] <= -H2_NI_MARGIN))
        est = np.subtract(pr(df, A1), pr(df, "B0_rule"))
        res.append({"hypothesis": "H2", "estimate": f"dRecall={est[1]:.3f}, dPrecision={est[0]:.3f}",
                    "ci": f"dRecall 95% CI [{np.nanpercentile(diffs[:, 1], 2.5):.3f}, {np.nanpercentile(diffs[:, 1], 97.5):.3f}]; "
                          f"dPrecision lower {np.nanpercentile(diffs[:, 0], 2.5):.3f}",
                    "p_raw": max(p_rec, p_ni)})

    # H4: best <=35B vs best >=70B, selected on half A, TOST on half B (margin 0.05, 90% CI)
    full = [k for k in systems if k.endswith("__full")]
    small = [k for k in full if not k.startswith(LARGE)]
    large = [k for k in full if k.startswith(LARGE)]
    # H4 is not testable against the silver standard: the >=70B models are panel members.
    if small and large and reference == "human":
        split = np.random.default_rng(1).random(len(df)) < 0.5
        a, b = df[split], df[~split].reset_index(drop=True)
        f1 = lambda d, c: weighted_prf(d.y.values, d[c].values, d.weight.values)[2]
        bs, bl = max(small, key=lambda c: f1(a, c)), max(large, key=lambda c: f1(a, c))
        rng_b = np.random.default_rng(4)
        d4 = np.array([f1(b.loc[i], bs) - f1(b.loc[i], bl) for i in (_boot_idx(b, rng_b) for _ in range(N_BOOT))])
        p_tost = max(float(np.nanmean(d4 <= -H4_MARGIN)), float(np.nanmean(d4 >= H4_MARGIN)))
        res.append({"hypothesis": "H4", "estimate": f"{bs} vs {bl}: dF1={f1(b, bs) - f1(b, bl):.3f}",
                    "ci": f"90% CI [{np.nanpercentile(d4, 5):.3f}, {np.nanpercentile(d4, 95):.3f}]",
                    "p_raw": p_tost})

    # H3 comes from the longitudinal study; included in Holm once its result file exists
    h3 = ROOT / "analysis" / "results" / "h3_longitudinal.json"
    if h3.exists():
        res.append({"hypothesis": "H3", **json.loads(h3.read_text())})

    t = pd.DataFrame(res)
    t["p_holm"] = _holm(t.p_raw.values)
    t["supported"] = t.p_holm < 0.05
    t.to_csv(out / "prespecified_tests.csv", index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--borderline-positive", action="store_true")
    ap.add_argument("--reference", choices=["silver", "human"], default="silver")
    ap.add_argument("--unanimous-only", action="store_true", help="sensitivity: unanimous panel votes only")
    ap.add_argument("--exclude-pilot", action="store_true",
                    help="sensitivity: drop the 100 postings used in the AI codebook pilot")
    args = ap.parse_args()

    gdir = ROOT / "data" / "gold_standard" / args.snapshot
    out = ROOT / "analysis" / "results" / (f"eval_{args.snapshot}_{args.reference}" + ("_bpos" if args.borderline_positive else "")
                                           + ("_nopilot" if args.exclude_pilot else "") + ("_unanimous" if args.unanimous_only else ""))
    out.mkdir(parents=True, exist_ok=True)
    df, agreement = load_gold(gdir, args.borderline_positive, args.reference, args.unanimous_only)
    if args.exclude_pilot:
        pilot = set(pd.read_csv(gdir / "PILOT_AI_codebook_labels_NOT_GOLD.csv").posting_id)
        df = df[~df.posting_id.isin(pilot)].reset_index(drop=True)
    agreement.to_csv(out / "agreement.csv", index=False)
    rng = np.random.default_rng(0)

    # systems: B0 keyword rule + every prediction file
    systems = {"B0_rule": df["b0_match"].astype(int)}
    for p in sorted((gdir / "predictions").glob("*.jsonl")):
        pr = pd.read_json(p, lines=True)[["posting_id", "ie_relevance"]]
        pos = {"relevant", "borderline"} if args.borderline_positive else {"relevant"}
        m = df[["posting_id"]].merge(pr, on="posting_id", how="left")
        systems[p.stem] = m.ie_relevance.isin(pos).astype(int).values

    rows, tests = [], []
    for name, yhat in systems.items():
        df[name] = np.asarray(yhat)
    for name in systems:
        # a panel member is scored against the other panel members only (leave-one-out)
        loo = "y_loo__" + name
        d = df if loo not in df else df[df[loo].notna()].assign(y=lambda x: x[loo]).reset_index(drop=True)
        p, r, f = weighted_prf(d.y.values, d[name].values, d.weight.values)
        lo, hi = boot_ci(d, name, "weight", weighted_prf, rng)
        rows.append({"system": name, "reference": "leave-one-out panel" if loo in df else args.reference,
                     "n": len(d), "precision": p, "recall": r, "f1": f,
                     "precision_ci": f"[{lo[0]:.3f}, {hi[0]:.3f}]",
                     "recall_ci": f"[{lo[1]:.3f}, {hi[1]:.3f}]", "f1_ci": f"[{lo[2]:.3f}, {hi[2]:.3f}]"})
        if name != "B0_rule":
            correct_a = (d[name] == d.y)
            correct_b = (d["B0_rule"] == d.y)
            table = pd.crosstab(correct_a, correct_b).reindex(index=[True, False], columns=[True, False], fill_value=0)
            res = mcnemar(table.values, exact=False, correction=True)
            tests.append({"system": name, "vs": "B0_rule", "statistic": res.statistic, "p_value": res.pvalue,
                          "n_discordant": int(table.loc[True, False] + table.loc[False, True])})
    pd.DataFrame(rows).to_csv(out / "system_metrics.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "mcnemar.csv", index=False)

    # H1: hidden share = weighted share of relevant postings with no B0 keyword
    rel = df[df.y == 1]
    hidden = np.sum(rel.weight * (~rel.b0_match)) / np.sum(rel.weight) if len(rel) else np.nan
    prev = np.sum(df.weight * df.y) / np.sum(df.weight)
    pd.DataFrame([{"n_relevant_in_sample": len(rel), "est_prevalence": prev,
                   "est_relevant_postings_in_population": np.sum(rel.weight),
                   "hidden_share": hidden}]).to_csv(out / "hidden_share.csv", index=False)

    prereg = prespecified_tests(df, systems, out, args.reference)
    print(agreement.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nH1 hidden share: {hidden:.3f} | estimated prevalence: {prev:.4f}")
    print("\nPlanned hypothesis tests (planned before analysis; NOT pre-registered):")
    print(prereg.to_string(index=False))


if __name__ == "__main__":
    main()
