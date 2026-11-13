"""
Cost-optimal classifier cascades (OR contribution).

Decision: which policy p to deploy for the monthly classification?
  single model m            : label = m(x);              cost = c_m
  two-stage AND cascade m1>m2: label = m1(x) AND m2(x),  cost = c_m1 + P(m1 = 1) * c_m2
(the second model only re-checks postings the first one flags, as in run_monthly.py)

Chance-constrained selection:
  min_p  E[cost_p]   s.t.   P( recall_p >= rho ) >= 1 - alpha
with recall estimated by inverse-probability-weighted, stratified bootstrap
(2,000 resamples) against the model-consensus reference. Cost is a hardware-
independent compute proxy: 2 x active parameters x tokens processed (FLOPs).
Out-of-sample check: select on a random half of the sample, evaluate on the other.

Candidates exclude the five reference-panel models (they define the reference).

    .venv/bin/python analysis/cascade_optimization.py
"""
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "data" / "gold_standard" / "2026-10-02"
OUT = ROOT / "analysis" / "results" / "cascade"
OUT.mkdir(parents=True, exist_ok=True)

# active parameters (billions) per model card; MoE models count active experts only
ACTIVE_B = {"olmo-3_7b-instruct": 7.3, "llama3.1_8b": 8.0, "qwen3.5_9b": 9.0, "gemma4_12b": 12.0,
            "phi4_14b": 14.7, "gpt-oss_20b": 3.6, "olmo-3.1_32b-instruct": 32.0, "qwen3.6_35b-a3b": 3.0}
CANDIDATES = ["olmo-3_7b-instruct__full", "llama3.1_8b__full", "qwen3.5_9b__full", "qwen3.5_9b__full_think",
              "gemma4_12b__full", "phi4_14b__full", "gpt-oss_20b__full", "gpt-oss_20b__full_think",
              "olmo-3.1_32b-instruct__full", "qwen3.6_35b-a3b__full", "qwen3.6_35b-a3b__full_think",
              "qwen3.6_35b-a3b__title_only"]
RHOS, ALPHA, N_BOOT = [0.80, 0.85, 0.90, 0.95], 0.05, 2000


def load():
    s = pd.read_json(G / "sample_full.jsonl", lines=True)
    v = pd.read_csv(G / "silver_labels.csv")[["posting_id", "silver"]]
    d = s.merge(v, on="posting_id")
    d = d[d.silver.notna()].reset_index(drop=True)
    yhat, cost = {}, {}
    for c in CANDIDATES:
        p = pd.read_json(G / "predictions" / f"{c}.jsonl", lines=True)
        m = d[["posting_id"]].merge(p, on="posting_id", how="left")
        yhat[c] = m.ie_relevance.eq("relevant").astype(int).values
        toks = (m.prompt_tokens.fillna(0) + m.completion_tokens.fillna(0)).values
        cost[c] = 2 * ACTIVE_B[c.split("__")[0]] * 1e9 * toks / 1e12  # TFLOPs per posting
    return d, yhat, cost


def policies(yhat, cost):
    pol = {c: (yhat[c], cost[c]) for c in CANDIDATES}
    for a, b in permutations(CANDIDATES, 2):
        if a.split("__")[0] == b.split("__")[0] and "title_only" not in a:
            continue  # same model twice adds little; allow title-only screener + same model
        pol[f"{a} > {b}"] = (yhat[a] & yhat[b], cost[a] + yhat[a] * cost[b])
    return pol


def metrics(y, yh, w, c):
    tp = np.sum(w * (y == 1) * (yh == 1)); fp = np.sum(w * (y == 0) * (yh == 1)); fn = np.sum(w * (y == 1) * (yh == 0))
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    return p, r, (2 * p * r / (p + r) if p and r else np.nan), np.sum(w * c) / np.sum(w)


def evaluate(d, pol, idx_sets):
    y, w = d.silver.values.astype(int), d.weight.values
    rows = []
    for name, (yh, c) in pol.items():
        p, r, f, ec = metrics(y, yh, w, c)
        boot_r = np.array([metrics(y[i], yh[i], w[i], c[i])[1] for i in idx_sets])
        rows.append({"policy": name, "precision": p, "recall": r, "f1": f, "tflops_per_posting": ec,
                     **{f"P(recall>={rho})": float(np.mean(boot_r >= rho)) for rho in RHOS}})
    return pd.DataFrame(rows)


def boot_indices(d, rng, n):
    groups = [g.index.values for _, g in d.groupby("stratum")]
    return [np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]) for _ in range(n)]


def select(t):
    out = []
    for rho in RHOS:
        ok = t[t[f"P(recall>={rho})"] >= 1 - ALPHA]
        best = ok.sort_values("tflops_per_posting").iloc[0] if len(ok) else None
        out.append({"rho": rho, "policy": None if best is None else best.policy,
                    "tflops": None if best is None else best.tflops_per_posting,
                    "recall": None if best is None else best.recall,
                    "precision": None if best is None else best.precision})
    return pd.DataFrame(out)


def pareto(t):
    t = t.sort_values("tflops_per_posting")
    front, best = [], -1
    for _, r in t.iterrows():
        if r.f1 > best:
            front.append(r.policy); best = r.f1
    return t.policy.isin(front)


def main():
    d, yhat, cost = load()
    pol = policies(yhat, cost)
    rng = np.random.default_rng(20261005)
    t = evaluate(d, pol, boot_indices(d, rng, N_BOOT))
    t["pareto"] = pareto(t)
    t.sort_values("tflops_per_posting").to_csv(OUT / "policies.csv", index=False)
    sel = select(t)
    sel.to_csv(OUT / "selected_full_sample.csv", index=False)

    # out-of-sample: choose on half A, report on half B (10 random splits)
    oos = []
    for seed in range(10):
        h = np.random.default_rng(seed).random(len(d)) < 0.5
        A, B = d[h].reset_index(drop=True), d[~h].reset_index(drop=True)
        polA = {k: (v[0][h], v[1][h]) for k, v in pol.items()}
        polB = {k: (v[0][~h], v[1][~h]) for k, v in pol.items()}
        tA = evaluate(A, polA, boot_indices(A, np.random.default_rng(seed), 500))
        for _, s in select(tA).iterrows():
            if not isinstance(s.policy, str):
                continue
            yh, c = polB[s.policy]
            p, r, f, ec = metrics(B.silver.values.astype(int), yh, B.weight.values, c)
            oos.append({"split": seed, "rho": s.rho, "policy": s.policy, "test_recall": r,
                        "test_precision": p, "test_f1": f, "test_tflops": ec})
    oos = pd.DataFrame(oos)
    oos.to_csv(OUT / "out_of_sample.csv", index=False)

    print("Pareto frontier (cost vs F1):")
    print(t[t.pareto][["policy", "tflops_per_posting", "precision", "recall", "f1"]].round(3).to_string(index=False))
    print("\nChance-constrained choice (alpha=0.05), full sample:")
    print(sel.round(3).to_string(index=False))
    print("\nOut-of-sample (choose on half A, test on half B; 10 splits):")
    print(oos.groupby("rho").agg(test_recall=("test_recall", "mean"), min_recall=("test_recall", "min"),
                                 test_f1=("test_f1", "mean"), tflops=("test_tflops", "mean"),
                                 most_common=("policy", lambda s: s.value_counts().index[0])).round(3).to_string())


if __name__ == "__main__":
    main()
