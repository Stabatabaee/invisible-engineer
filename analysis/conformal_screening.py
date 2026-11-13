"""
Recall-guaranteed screening with conformal risk control (Angelopoulos et al., ICLR 2024).

Problem with the bootstrap chance constraint (cascade_optimization.py): it selects and
evaluates on the same data, and out of sample it violated its recall target in up to
half of the splits. Conformal risk control (CRC) instead gives a finite-sample guarantee
    E[ FNR on a new relevant posting ] <= alpha
for a threshold calibrated on held-out data, assuming exchangeability between calibration
and test relevant postings (here: relevant postings drawn as in our stratified sample).

Score    s(x) = sum over a model set S of v_m(x), v = 1 (relevant), 0.5 (borderline), 0
Rule     flag x if s(x) >= lambda ; FNR(lambda) is non-decreasing in lambda (monotone loss)
CRC      lambda_hat = max{ lambda : (n R_n(lambda) + 1) / (n + 1) <= alpha }, R_n = miss rate
         on the n calibration positives (loss bounded by B = 1)
Objective (two-stage screening): every flagged posting goes to a verification stage costing
c2 per posting (default: the measured cost of Qwen3.5-9B with reasoning), so
    J(S) = cost(S) + c2 * flag_rate(S)        subject to the CRC recall guarantee.
The guarantee then reads: at least 1 - alpha of relevant postings (in expectation) reach
verification; none is discarded by the cheap screen beyond that budget.
Protocol (honest, 200 random splits of the sample into thirds):
  select : among model sets S (|S| <= 3, non-panel models), pick the S minimizing J on the
           SELECT third, with its CRC threshold calibrated on that third
  calib  : recompute lambda_hat for the chosen S on the CALIBRATION third
  test   : report FNR, weighted recall, weighted precision, and compute on the TEST third
The guarantee is marginal (in expectation over splits): mean test FNR should be <= alpha.

    .venv/bin/python analysis/conformal_screening.py
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "data" / "gold_standard" / "2026-10-02"
OUT = ROOT / "analysis" / "results" / "conformal"
OUT.mkdir(parents=True, exist_ok=True)

ACTIVE_B = {"olmo-3_7b-instruct": 7.3, "llama3.1_8b": 8.0, "qwen3.5_9b": 9.0, "gemma4_12b": 12.0,
            "phi4_14b": 14.7, "gpt-oss_20b": 3.6, "olmo-3.1_32b-instruct": 32.0, "qwen3.6_35b-a3b": 3.0}
CANDS = ["olmo-3_7b-instruct__full", "llama3.1_8b__full", "qwen3.5_9b__full", "qwen3.5_9b__full_think",
         "gemma4_12b__full", "phi4_14b__full", "gpt-oss_20b__full", "gpt-oss_20b__full_think",
         "olmo-3.1_32b-instruct__full", "qwen3.6_35b-a3b__full", "qwen3.6_35b-a3b__full_think"]
ALPHAS = (0.05, 0.10, 0.15)
N_SPLITS = 200
VOTE = {"relevant": 1.0, "borderline": 0.5}


def load():
    s = pd.read_json(G / "sample_full.jsonl", lines=True)
    v = pd.read_csv(G / "silver_labels.csv")[["posting_id", "silver"]]
    d = s.merge(v, on="posting_id")
    d = d[d.silver.notna()].reset_index(drop=True)
    votes, cost = {}, {}
    for c in CANDS:
        p = pd.read_json(G / "predictions" / f"{c}.jsonl", lines=True)
        m = d[["posting_id"]].merge(p, on="posting_id", how="left")
        votes[c] = m.ie_relevance.map(VOTE).fillna(0.0).values
        toks = (m.prompt_tokens.fillna(0) + m.completion_tokens.fillna(0)).values
        cost[c] = float(np.mean(2 * ACTIVE_B[c.split("__")[0]] * 1e9 * toks / 1e12))
    return d, votes, cost


def crc_lambda(scores_pos, alpha, grid):
    """Largest threshold whose CRC-adjusted miss rate on calibration positives is <= alpha."""
    n = len(scores_pos)
    best = grid[0]
    for lam in grid:  # grid ascending; miss rate non-decreasing in lambda
        risk = np.mean(scores_pos < lam) if n else 1.0
        if (n * risk + 1) / (n + 1) <= alpha:
            best = lam
        else:
            break
    return best


def wmetrics(y, flag, w):
    tp = np.sum(w * (y == 1) * flag); fp = np.sum(w * (y == 0) * flag); fn = np.sum(w * (y == 1) * (~flag))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return prec, rec


def main():
    d, votes, cost = load()
    y = d.silver.astype(int).values
    w = d.weight.values
    global C2
    C2 = cost["qwen3.5_9b__full_think"]  # verification stage cost per flagged posting
    print(f"verification cost c2 = {C2:.1f} TFLOPs per flagged posting; all-postings baseline = {C2:.1f}")
    sets = [S for k in (1, 2, 3) for S in combinations(CANDS, k)]
    score = {S: sum(votes[m] for m in S) for S in sets}
    scost = {S: sum(cost[m] for m in S) for S in sets}
    rows = []
    for split in range(N_SPLITS):
        rng = np.random.default_rng(split)
        part = rng.integers(0, 3, len(d))  # 0 select, 1 calibrate, 2 test
        sel, cal, te = part == 0, part == 1, part == 2
        for alpha in ALPHAS:
            # selection third: for each S, CRC threshold on its positives; keep sets whose
            # weighted recall on the select third clears 1 - alpha, then cheapest with best precision
            cand = []
            for S in sets:
                sc = score[S]
                grid = np.unique(np.concatenate([[0.0], sc]))
                lam = crc_lambda(sc[sel & (y == 1)], alpha, grid)
                if lam <= 0:
                    continue  # flags everything: no screening value
                flag_rate = np.sum(w[sel] * (sc[sel] >= lam)) / np.sum(w[sel])
                cand.append((scost[S] + C2 * flag_rate, S))
            if not cand:
                continue
            S = min(cand)[1]
            sc = score[S]
            grid = np.unique(np.concatenate([[0.0], sc]))
            lam = crc_lambda(sc[cal & (y == 1)], alpha, grid)
            flag = sc[te] >= lam
            fnr = float(np.mean(sc[te & (y == 1)] < lam))
            p, r = wmetrics(y[te], flag, w[te])
            fr = float(np.sum(w[te] * flag) / np.sum(w[te]))
            rows.append({"split": split, "alpha": alpha, "set": " + ".join(S), "lambda": lam,
                         "test_fnr": fnr, "test_weighted_recall": r, "test_weighted_precision": p,
                         "flag_rate": fr, "tflops": scost[S], "total_tflops": scost[S] + C2 * fr})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "splits.csv", index=False)
    summ = t.groupby("alpha").agg(splits=("split", "size"), mean_test_fnr=("test_fnr", "mean"),
                                  share_fnr_le_alpha=("test_fnr", lambda s: np.mean(s <= t.loc[s.index, "alpha"])),
                                  mean_weighted_recall=("test_weighted_recall", "mean"),
                                  mean_weighted_precision=("test_weighted_precision", "mean"),
                                  mean_flag_rate=("flag_rate", "mean"),
                                  mean_screen_tflops=("tflops", "mean"),
                                  mean_total_tflops=("total_tflops", "mean"),
                                  most_common_set=("set", lambda s: s.value_counts().index[0]))
    summ.to_csv(OUT / "summary.csv")
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())


if __name__ == "__main__" and "--price" not in __import__("sys").argv:
    main()


PRICE_SCORES = {  # fixed screening scores (sum of votes); Gemma-4-12B alone is the deployed screen
    "Gemma-4-12B (deployed screen)": ["gemma4_12b__full"],
    "Gemma-4-12B + gpt-oss-20B": ["gemma4_12b__full", "gpt-oss_20b__full"],
    "Gemma-4-12B + Qwen3.5-9B (r) + gpt-oss-20B": ["gemma4_12b__full", "qwen3.5_9b__full_think", "gpt-oss_20b__full"],
}


def price_of_guarantee(n_pos_grid=(20, 30, 50, 75, 100), alphas=(0.05, 0.10), reps=300):
    """How the cost of the recall guarantee falls with the number of labeled relevant postings,
    for FIXED screening scores (no data-driven selection). Calibrate CRC on n_pos random relevant
    postings, test on all remaining postings. Flag rate = weighted share of postings sent to the
    second stage; FNR = miss rate on the held-out relevant postings."""
    d, votes, cost = load()
    y = d.silver.astype(int).values; w = d.weight.values
    pos = np.where(y == 1)[0]
    rows = []
    for name, ms in PRICE_SCORES.items():
        sc = sum(votes[m] for m in ms)
        grid = np.unique(np.concatenate([[0.0], sc]))
        for n_pos in n_pos_grid:
            for alpha in alphas:
                for rep in range(reps):
                    rng = np.random.default_rng(1000 * n_pos + rep)
                    cp = rng.choice(pos, n_pos, replace=False)
                    test = np.setdiff1d(np.arange(len(d)), cp)
                    lam = crc_lambda(sc[cp], alpha, grid)
                    tp = test[y[test] == 1]
                    flag = sc[test] >= lam
                    rows.append({"score": name, "tflops": sum(cost[m] for m in ms), "n_pos": n_pos, "alpha": alpha,
                                 "lambda": lam, "test_fnr": float(np.mean(sc[tp] < lam)),
                                 "test_weighted_recall": float(np.sum(w[test] * flag * (y[test] == 1)) / np.sum(w[tp])),
                                 "flag_rate": float(np.sum(w[test] * flag) / np.sum(w[test]))})
    t = pd.DataFrame(rows)
    s = t.groupby(["score", "alpha", "n_pos"]).agg(tflops=("tflops", "first"), mean_test_fnr=("test_fnr", "mean"),
                                                   share_fnr_le_alpha=("test_fnr", lambda x: np.mean(x <= t.loc[x.index, "alpha"])),
                                                   mean_weighted_recall=("test_weighted_recall", "mean"),
                                                   mean_flag_rate=("flag_rate", "mean"),
                                                   p90_flag_rate=("flag_rate", lambda x: np.percentile(x, 90))).round(3)
    s.to_csv(OUT / "price_of_guarantee.csv")
    pd.set_option("display.width", 200)
    print(s.to_string())


if __name__ == "__main__" and "--price" in __import__("sys").argv:
    price_of_guarantee()
