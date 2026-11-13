"""
Phase-2 validation sample for the national hidden-demand estimate.

Phase 1 (national_classify.py) labeled every posting in the national stratified sample with
Gemma-4-12B. Phase 2 draws a subsample, stratified by title stratum (K, N, C) x Gemma label
(relevant / borderline / not relevant), for independent frontier-model annotation with the full
codebook (two blind runs + adjudication, as in the pilot's external validation). Allocation
over-samples the cells that drive the estimate (Gemma positives, and the large N and C
negative cells, where hidden relevant postings could sit). The second-opinion outcome is
applied afterwards as a post-stratifier inside the Gemma-positive cells.

Writes data/national/2026-10-03/validation/:
  validation_ids.csv   posting_id, phase-2 cell, cell size, phase-2 inclusion probability
  batch_<k>.md         postings in random order, blind to every model output

    .venv/bin/python analysis/national_phase2_sample.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAT = ROOT / "data" / "national" / "2026-10-03"
VAL = NAT / "validation"
ALLOC = {("K", "relevant"): 50, ("N", "relevant"): 120, ("C", "relevant"): 11,
         ("K", "borderline"): 10, ("N", "borderline"): 30, ("C", "borderline"): 5,
         ("K", "not_relevant"): 20, ("N", "not_relevant"): 40, ("C", "not_relevant"): 40}
BATCH = 80
MAX_DESC = 6000  # the classifiers saw the same truncation


def main():
    VAL.mkdir(parents=True, exist_ok=True)
    s = pd.read_json(NAT / "sample.jsonl", lines=True)
    g = pd.concat([pd.read_json(p, lines=True)[["posting_id", "ie_relevance"]]
                   for p in sorted(NAT.glob("gemma_shard*.jsonl"))]).rename(columns={"ie_relevance": "gemma"})
    d = s.merge(g, on="posting_id")
    rng = np.random.default_rng(20261006)
    parts = []
    for (h, lab), n in ALLOC.items():
        cell = d[(d.stratum == h) & (d.gemma == lab)]
        k = min(n, len(cell))
        take = cell.loc[rng.choice(cell.index, size=k, replace=False)]
        parts.append(take.assign(cell=f"{h}|{lab}", cell_size=len(cell), p2_prob=k / len(cell)))
    v = pd.concat(parts).sample(frac=1, random_state=7).reset_index(drop=True)
    v[["posting_id", "cell", "cell_size", "p2_prob", "stratum", "gemma"]].to_csv(VAL / "validation_ids.csv", index=False)
    for b in range(0, len(v), BATCH):
        chunk = v.iloc[b:b + BATCH]
        k = b // BATCH + 1
        out = [f"# National validation batch {k} ({len(chunk)} postings)\n"]
        for _, r in chunk.iterrows():
            desc = r.description.strip() if isinstance(r.description, str) else ""
            desc = desc[:MAX_DESC] + (" ...[truncated]" if len(desc) > MAX_DESC else "")
            out.append(f"## {r.posting_id}\nEmployer: {r.hospital}\nTitle: {r.title}\n"
                       f"Description: {desc or '(No description available. Judge from the title only.)'}\n")
        (VAL / f"batch_{k}.md").write_text("\n".join(out), encoding="utf-8")
    print(v.cell.value_counts().to_string(), "\ntotal", len(v), "in", -(-len(v) // BATCH), "batches")


if __name__ == "__main__":
    main()
