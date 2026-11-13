"""
Draw the stratified evaluation sample from a snapshot.

Design (stratified sampling with known inclusion probabilities, so every
population estimate - prevalence, the hidden share (H1), each system's recall -
is unbiased via Horvitz-Thompson weights):

  Stratum K  : titles matching the baseline (B0) keyword rule      -> census (all)
  Stratum N  : no B0 keyword, title has no clinical-role term      -> oversampled
  Stratum C  : no B0 keyword, title has a clinical-role term       -> undersampled

The clinical-term list is a transparent, prespecified rule that is independent
of both systems under evaluation. Within N and C, sampling is proportional by
hospital. Labelers never see the stratum or any model output.

    .venv/bin/python analysis/gold_standard_sample.py --snapshot 2026-10-02 --n-N 1200 --n-C 400
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Prespecified clinical-role terms (word-boundary matched; deliberately excludes
# ambiguous words like "clinical" alone, which appears in many ISE roles).
CLINICAL_TERMS = [
    r"nurse", r"rn", r"lpn", r"cna", r"np", r"aprn", r"crna", r"physician", r"md", r"do",
    r"surgeon", r"hospitalist", r"nocturnist", r"anesthesiologist", r"radiologist",
    r"psychiatrist", r"pharmacist", r"therapist", r"technologist", r"technician", r"tech",
    r"phlebotomist", r"phlebotomy", r"sonographer", r"paramedic", r"emt", r"midwife",
    r"dietitian", r"aide", r"assistant nurse", r"patient care", r"physician assistant",
    r"pa-c", r"app", r"medical assistant", r"dental", r"veterinar", r"fellow", r"resident",
    r"chaplain", r"social worker", r"lcsw", r"housekeep", r"environmental services",
    r"cook", r"food service", r"security officer", r"transporter",
]
CLINICAL_RE = re.compile(r"\b(" + "|".join(CLINICAL_TERMS) + r")\b", re.I)


def load_b0_rule():
    spec = importlib.util.spec_from_file_location("b0", ROOT / "titlescan" / "titlescan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # module only defines constants/functions; main() not run
    return mod.is_relevant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--n-N", type=int, default=1200)
    ap.add_argument("--n-C", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261002)
    args = ap.parse_args()

    snap = ROOT / "data" / "snapshots" / args.snapshot
    df = pd.DataFrame([json.loads(l) for l in open(snap / "postings.jsonl", encoding="utf-8")])
    df = df.drop_duplicates("url").reset_index(drop=True)
    df["posting_id"] = [f"P{args.snapshot.replace('-', '')}_{i:05d}" for i in range(len(df))]

    b0 = load_b0_rule()
    df["b0_match"] = df["title"].map(b0)
    df["clinical_hint"] = df["title"].map(lambda t: bool(CLINICAL_RE.search(str(t))))
    df["stratum"] = np.where(df.b0_match, "K", np.where(df.clinical_hint, "C", "N"))

    rng = np.random.default_rng(args.seed)
    parts = [df[df.stratum == "K"].assign(incl_prob=1.0)]
    for s, n in (("N", args.n_N), ("C", args.n_C)):
        pop = df[df.stratum == s]
        n = min(n, len(pop))
        # proportional allocation by hospital (largest-remainder rounding)
        share = pop.hospital.value_counts() / len(pop) * n
        alloc = np.floor(share).astype(int)
        alloc[(share - alloc).sort_values(ascending=False).index[: n - alloc.sum()]] += 1
        for h, k in alloc.items():
            grp = pop[pop.hospital == h]
            idx = rng.choice(grp.index, size=min(k, len(grp)), replace=False)
            parts.append(df.loc[idx].assign(incl_prob=len(idx) / len(grp)))
    sample = pd.concat(parts)
    sample["weight"] = 1.0 / sample["incl_prob"]
    sample = sample.sample(frac=1, random_state=args.seed).reset_index(drop=True)  # blind order

    out_dir = ROOT / "data" / "gold_standard" / args.snapshot
    out_dir.mkdir(parents=True, exist_ok=True)
    df[["posting_id", "hospital", "title", "url", "stratum"]].to_csv(out_dir / "population.csv", index=False)
    sample.to_json(out_dir / "sample_full.jsonl", orient="records", lines=True, force_ascii=False)
    print(df.stratum.value_counts().rename("population").to_frame()
          .join(sample.stratum.value_counts().rename("sampled")).to_string())
    print(f"\nSample size: {len(sample)}  ->  {out_dir}")


if __name__ == "__main__":
    main()
