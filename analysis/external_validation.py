"""
External validation with an independent frontier-model annotator (Claude).

300 postings (simple random subsample of the 1,686-posting sample) were labeled
by two independent Claude annotator runs following the codebook; 6 disagreements
were resolved by a third, independent Claude adjudicator. This is NOT human
validation: it is a cross-family check of the open-model consensus reference.

Outputs (analysis/results/external_validation/):
  agreement.csv     A-vs-B kappa; open-panel silver vs Claude reference
  systems.csv       every system scored against the Claude reference (weighted)
  h1.csv            hidden share under the Claude reference

    .venv/bin/python analysis/external_validation.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "data" / "gold_standard" / "2026-10-02"
V = G / "validation"
OUT = ROOT / "analysis" / "results" / "external_validation"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000

SYSTEMS = ["qwen3.6_35b-a3b__full", "gemma4_12b__full", "qwen3.5_9b__full_think", "gpt-oss_20b__full",
           "qwen3.6_35b-a3b__title_only", "BASE_B0plus_title", "BASE_B0_description", "BASE_embedding_logreg_cv"]


def wprf(y, yh, w):
    tp = np.sum(w * (y == 1) * (yh == 1)); fp = np.sum(w * (y == 0) * (yh == 1)); fn = np.sum(w * (y == 1) * (yh == 0))
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    return p, r, (2 * p * r / (p + r) if p and r else np.nan)


def ci(d, col, rng):
    groups = [g.index.values for _, g in d.groupby("stratum")]
    vals = []
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        vals.append(wprf(d.y.values[i], d[col].values[i], d.weight.values[i]))
    a = np.array(vals, dtype=float)
    return np.nanpercentile(a, 2.5, axis=0), np.nanpercentile(a, 97.5, axis=0)


def main():
    A = pd.concat([pd.read_csv(V / f"annotator_A_batch_{b}.csv") for b in (1, 2, 3)])
    B = pd.concat([pd.read_csv(V / f"annotator_B_batch_{b}.csv") for b in (1, 2, 3)])
    adj = pd.read_csv(V / "adjudication.csv").set_index("posting_id")
    m = A.merge(B, on="posting_id", suffixes=("_A", "_B"))
    m["claude"] = [adj.loc[p, "ie_relevance"] if a != b else a
                   for p, a, b in zip(m.posting_id, m.ie_relevance_A, m.ie_relevance_B)]
    m[["posting_id", "claude"]].to_csv(V / "claude_reference.csv", index=False)

    s = pd.read_json(G / "sample_full.jsonl", lines=True)
    sil = pd.read_csv(G / "silver_labels.csv")
    d = s.merge(m[["posting_id", "claude"]], on="posting_id").merge(
        sil[["posting_id", "silver", "n_relevant_votes"]], on="posting_id")
    d["y"] = d.claude.eq("relevant").astype(int)
    d["b0"] = d.b0_match.astype(int)
    d["silver_y"] = d.silver.fillna(0).astype(int)

    agree = [{"comparison": "Claude A vs Claude B (3-class)", "n": len(m),
              "kappa": cohen_kappa_score(m.ie_relevance_A, m.ie_relevance_B),
              "raw": float((m.ie_relevance_A == m.ie_relevance_B).mean())},
             {"comparison": "Open-model panel silver vs Claude reference (binary)", "n": len(d),
              "kappa": cohen_kappa_score(d.silver_y, d.y), "raw": float((d.silver_y == d.y).mean())}]
    p, r, f = wprf(d.y.values, d.silver_y.values, d.weight.values)
    agree[1].update(silver_precision=p, silver_recall=r, silver_f1=f)
    pd.DataFrame(agree).to_csv(OUT / "agreement.csv", index=False)

    rng = np.random.default_rng(20261005)
    rows = []
    for name, col in [("B0_rule", "b0"), ("silver_panel", "silver_y")] + [(n, n) for n in SYSTEMS]:
        if col not in d:
            pr = pd.read_json(G / "predictions" / f"{name}.jsonl", lines=True)
            d[col] = d[["posting_id"]].merge(pr[["posting_id", "ie_relevance"]], on="posting_id",
                                             how="left").ie_relevance.eq("relevant").astype(int).values
        p, r, f = wprf(d.y.values, d[col].values, d.weight.values)
        lo, hi = ci(d, col, rng)
        rows.append({"system": name, "precision": p, "recall": r, "f1": f,
                     "f1_ci": f"[{lo[2]:.2f}, {hi[2]:.2f}]", "recall_ci": f"[{lo[1]:.2f}, {hi[1]:.2f}]"})
    # production cascade: gemma AND qwen3.5-9B-think
    d["cascade"] = (d["gemma4_12b__full"] & d["qwen3.5_9b__full_think"]).astype(int)
    p, r, f = wprf(d.y.values, d.cascade.values, d.weight.values)
    lo, hi = ci(d, "cascade", rng)
    rows.append({"system": "gemma4_12b > qwen3.5_9b_think (cascade)", "precision": p, "recall": r, "f1": f,
                 "f1_ci": f"[{lo[2]:.2f}, {hi[2]:.2f}]", "recall_ci": f"[{lo[1]:.2f}, {hi[1]:.2f}]"})
    sysdf = pd.DataFrame(rows)
    sysdf.to_csv(OUT / "systems.csv", index=False)

    rel = d[d.y == 1]
    hs = float(np.sum(rel.weight * (1 - rel.b0)) / np.sum(rel.weight))
    boots = []
    groups = [g.index.values for _, g in d.groupby("stratum")]
    for _ in range(N_BOOT):
        i = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        x = d.iloc[i]; x = x[x.y == 1]
        boots.append(np.sum(x.weight * (1 - x.b0)) / np.sum(x.weight) if len(x) else np.nan)
    pd.DataFrame([{"n_relevant": len(rel), "hidden_share": hs,
                   "lower95_one_sided": float(np.nanpercentile(boots, 5))}]).to_csv(OUT / "h1.csv", index=False)

    print(pd.DataFrame(agree).round(3).to_string(index=False))
    print(sysdf.round(3).to_string(index=False))
    print(f"\nH1 under Claude reference: hidden share {hs:.3f} (one-sided lower 95% {np.nanpercentile(boots, 5):.3f}), "
          f"n relevant = {len(rel)}")


if __name__ == "__main__":
    main()
