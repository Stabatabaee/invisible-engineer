"""
National hidden-demand study: stratified classification of the 3 Oct 2026 national snapshot.

Design (same strata as the pilot, known inclusion probabilities):
  K  title passes the TitleScan keyword rule      -> all
  N  no keyword, no clinical-role title term      -> all
  C  clinical-role title                          -> 5% sample, proportional by hospital
Steps (each resumable):
  sample   -> data/national/2026-10-03/sample.jsonl  (with stratum, weight)
  describe -> fetch missing descriptions (robots-compliant, per-host politeness)
  classify -> production cascade: Gemma-4-12B on all; Qwen3.5-9B (reasoning) re-checks
              Gemma's positives; shards run on two GPU servers in parallel
Outputs feed analysis/national_estimates.py.

    .venv/bin/python agentic_pipeline/national_classify.py sample
    .venv/bin/python agentic_pipeline/national_classify.py describe
    .venv/bin/python agentic_pipeline/national_classify.py classify --shard 0 --of 2 --url http://127.0.0.1:11434
    .venv/bin/python agentic_pipeline/national_classify.py classify --shard 1 --of 2 --url http://127.0.0.1:11435
    .venv/bin/python agentic_pipeline/national_classify.py verify --url http://127.0.0.1:11434
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis"))

SNAP = ROOT / "data" / "snapshots_national" / "2026-10-03"
NAT = ROOT / "data" / "national" / "2026-10-03"
SAMPLE = NAT / "sample.jsonl"
C_RATE = 0.05
EXCLUDE = {"Emory Healthcare"}  # wrong-employer rescue, excluded post hoc


def cmd_sample():
    from gold_standard_sample import CLINICAL_RE, load_b0_rule
    d = pd.DataFrame([json.loads(l) for l in open(SNAP / "postings.jsonl", encoding="utf-8")]).drop_duplicates("url")
    d = d[~d.hospital.isin(EXCLUDE)].reset_index(drop=True)
    b0 = load_b0_rule()
    d["b0_match"] = d.title.map(b0)
    d["stratum"] = np.where(d.b0_match, "K", np.where(d.title.map(lambda t: bool(CLINICAL_RE.search(str(t)))), "C", "N"))
    rng = np.random.default_rng(20261003)
    parts = [d[d.stratum.isin(["K", "N"])].assign(incl_prob=1.0)]
    for h, g in d[d.stratum == "C"].groupby("hospital"):
        k = max(1, int(round(C_RATE * len(g))))
        idx = rng.choice(g.index, size=min(k, len(g)), replace=False)
        parts.append(d.loc[idx].assign(incl_prob=len(idx) / len(g)))
    s = pd.concat(parts)
    s["weight"] = 1 / s.incl_prob
    s["posting_id"] = [f"N{i:06d}" for i in range(len(s))]
    NAT.mkdir(parents=True, exist_ok=True)
    s.to_json(SAMPLE, orient="records", lines=True, force_ascii=False)
    print(s.stratum.value_counts().to_dict(), "total", len(s), "-> represents", int(s.weight.sum()), "postings")


def cmd_describe():
    subprocess.run([str(ROOT / ".venv/bin/python"), str(HERE / "fetch_descriptions.py"), str(SAMPLE),
                    "--sites", str(HERE / "config" / "sites_us100.yaml")], check=True)


def classify_rows(rows, model, think, out_path, tag, also_done=()):
    from ise_agents.classifier import RelevanceClassifier
    from ise_agents.llm import LocalLLM
    done = set()
    for p in [out_path, *also_done]:
        if p.exists():
            done |= {json.loads(l)["posting_id"] for l in open(p)}
    clf = RelevanceClassifier(LocalLLM(model, log_path=NAT / "llm_calls" / f"{tag}.jsonl",
                                       num_ctx=16384 if think else 8192), think=think)
    t0, n = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as f:
        for r in rows:
            if r["posting_id"] in done:
                continue
            try:
                out = clf.classify(r["title"], r["hospital"], r.get("description"), tag=r["posting_id"])
            except Exception as e:
                print(f"skip {r['posting_id']}: {type(e).__name__}", flush=True)
                continue
            out["posting_id"] = r["posting_id"]
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()  # each line on disk at once, so a stopped worker loses nothing
            n += 1
            if n % 500 == 0:
                print(f"{tag}: {n} ({(time.time() - t0) / n:.2f}s each)", flush=True)
    print(f"{tag}: finished {n}")


def cmd_classify(shard, of):
    rows = [json.loads(l) for l in open(SAMPLE, encoding="utf-8")]
    rows = [r for i, r in enumerate(rows) if i % of == shard]
    classify_rows(rows, "gemma4:12b", False, NAT / f"gemma_shard{shard}.jsonl", f"gemma_shard{shard}")


def verify_files():
    """All second-opinion outputs: the unsharded first pass plus any shard files."""
    return sorted(NAT.glob("qwen9b_think_verify*.jsonl"))


def cmd_verify(shard=0, of=1):
    pos = set()
    for p in NAT.glob("gemma_shard*.jsonl"):
        pos |= {json.loads(l)["posting_id"] for l in open(p) if json.loads(l).get("ie_relevance") == "relevant"}
    rows = [json.loads(l) for l in open(SAMPLE, encoding="utf-8")]
    rows = [r for r in rows if r["posting_id"] in pos]
    rows = [r for i, r in enumerate(rows) if i % of == shard]
    print(f"verifying {len(rows)} Gemma positives (shard {shard}/{of})")
    name = "qwen9b_think_verify" if of == 1 else f"qwen9b_think_verify_s{shard}"
    out = NAT / f"{name}.jsonl"
    classify_rows(rows, "qwen3.5:9b", True, out, name, also_done=[p for p in verify_files() if p != out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "describe", "classify", "verify"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--url")
    a = ap.parse_args()
    if a.url:
        os.environ["OLLAMA_URL"] = a.url
    {"sample": cmd_sample, "describe": cmd_describe, "verify": lambda: cmd_verify(a.shard, a.of),
     "classify": lambda: cmd_classify(a.shard, a.of)}[a.step]()


if __name__ == "__main__":
    main()
