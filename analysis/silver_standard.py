"""
Silver-standard reference labels from a fixed panel of open-weight models.

The study has no human annotators, so the reference label for each posting is
the majority vote of a PANEL of large models from different families, each
reading the full description. The panel is fixed in advance (below) and does
not include the primary agentic classifier (A1 = qwen3.6:35b-a3b).

When a panel member itself is evaluated, its reference is the vote of the
OTHER panel members (leave-one-out), with ties excluded. That avoids a model
being scored against a vote it took part in.

Optional: if the author spot-checks a random subset in the annotation app
(annotator ID "author"), validate_silver() reports how often the silver label
agrees with the author's, which bounds the error of every downstream number.

    .venv/bin/python analysis/silver_standard.py --snapshot 2026-10-02
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Fixed before any analysis: largest model of five different families, full description.
PANEL = [
    "gpt-oss_120b__full",          # OpenAI open weights, 120B
    "llama3.3_70b__full",          # Meta, 70B
    "gemma4_31b__full",            # Google, 31B
    "qwen3.6_27b__full",           # Alibaba (dense; A1 is the separate 35B MoE)
    "mistral-small3.2_24b__full",  # Mistral, 24B
]


def load_votes(gdir: Path) -> pd.DataFrame:
    votes = None
    for m in PANEL:
        p = gdir / "predictions" / f"{m}.jsonl"
        if not p.exists():
            raise SystemExit(f"missing panel predictions: {p.name} (model sweep still running?)")
        d = pd.read_json(p, lines=True)[["posting_id", "ie_relevance", "role_category"]]
        d = d.rename(columns={"ie_relevance": m, "role_category": m + "_cat"})
        votes = d if votes is None else votes.merge(d, on="posting_id", how="outer")
    return votes


def consensus(votes: pd.DataFrame, members: list[str], positive=("relevant",)) -> pd.Series:
    """1 = majority says positive, 0 = majority says not, NaN = tie."""
    rel = votes[members].isin(positive).sum(axis=1)
    n = votes[members].notna().sum(axis=1)
    out = pd.Series(np.where(rel * 2 > n, 1.0, np.where(rel * 2 < n, 0.0, np.nan)), index=votes.index)
    return out


def fleiss_kappa(votes: pd.DataFrame, members: list[str]) -> float:
    cats = ["relevant", "borderline", "not_relevant"]
    counts = np.stack([votes[members].eq(c).sum(axis=1).values for c in cats], axis=1).astype(float)
    counts = counts[counts.sum(axis=1) == len(members)]
    n = len(members)
    p_j = counts.sum(axis=0) / counts.sum()
    p_i = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))
    pe = (p_j ** 2).sum()
    return float((p_i.mean() - pe) / (1 - pe))


def build(gdir: Path) -> pd.DataFrame:
    votes = load_votes(gdir)
    votes["silver"] = consensus(votes, PANEL)
    votes["n_relevant_votes"] = votes[PANEL].eq("relevant").sum(axis=1)
    votes["unanimous"] = votes["n_relevant_votes"].isin([0, len(PANEL)])
    for m in PANEL:  # leave-one-out references for panel members
        votes["silver_loo__" + m] = consensus(votes, [x for x in PANEL if x != m])
    cats = votes[[m + "_cat" for m in PANEL]]
    votes["silver_category"] = cats.mode(axis=1)[0]
    return votes


def validate_silver(gdir: Path, silver: pd.DataFrame) -> pd.DataFrame | None:
    p = gdir / "annotations_author.csv"
    if not p.exists():
        return None
    a = pd.read_csv(p).merge(silver[["posting_id", "silver"]], on="posting_id")
    a = a[a.silver.notna()]
    y = a.ie_relevance.eq("relevant").astype(int)
    tp = ((a.silver == 1) & (y == 1)).sum()
    return pd.DataFrame([{
        "n_checked": len(a),
        "agreement": float((a.silver == y).mean()),
        "silver_precision": tp / max(1, (a.silver == 1).sum()),
        "silver_recall": tp / max(1, (y == 1).sum()),
    }])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    args = ap.parse_args()
    gdir = ROOT / "data" / "gold_standard" / args.snapshot
    s = build(gdir)
    s.to_csv(gdir / "silver_labels.csv", index=False)
    out = ROOT / "analysis" / "results" / f"silver_{args.snapshot}"
    out.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame([{
        "n": len(s), "silver_relevant": int((s.silver == 1).sum()), "ties": int(s.silver.isna().sum()),
        "unanimous_share": float(s.unanimous.mean()), "fleiss_kappa_3class": fleiss_kappa(s, PANEL)}])
    summ.to_csv(out / "panel_summary.csv", index=False)
    print(summ.to_string(index=False))
    v = validate_silver(gdir, s)
    if v is not None:
        v.to_csv(out / "author_validation.csv", index=False)
        print("\nAuthor spot-check:\n", v.to_string(index=False))


if __name__ == "__main__":
    main()
