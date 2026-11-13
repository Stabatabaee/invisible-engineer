"""
Step 3: run the Relevance Classifier over a postings file with one model.

Writes one prediction file per (model, mode) so every system variant in the
evaluation is a separate, resumable run:
    <postings_dir>/predictions/<model>__<mode>.jsonl

Modes:
    full        title + description, reasoning off       (A1 classifier)
    full_think  title + description, reasoning on        (ablation)
    title_only  title only, reasoning off                 (B1: LLM on titles)

    .venv/bin/python agentic_pipeline/classify_postings.py \
        data/gold_standard/2026-10-02/sample_full.jsonl --model qwen3.6:35b-a3b --mode full
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ise_agents.classifier import RelevanceClassifier  # noqa: E402
from ise_agents.llm import OLLAMA_URL, LocalLLM  # noqa: E402

MODES = {"full": (False, True), "full_think": (True, True), "title_only": (False, False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("postings")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=MODES, default="full")
    ap.add_argument("--repeat", type=int, default=0, help="repeat index (non-determinism study)")
    args = ap.parse_args()

    think, use_desc = MODES[args.mode]
    src = Path(args.postings)
    out_dir = src.parent / "predictions"
    out_dir.mkdir(exist_ok=True)
    tag = f"{args.model.replace(':', '_')}__{args.mode}" + (f"__r{args.repeat}" if args.repeat else "")
    out = out_dir / f"{tag}.jsonl"
    done = {json.loads(l)["posting_id"] for l in open(out)} if out.exists() else set()

    llm = LocalLLM(args.model, log_path=out_dir / "llm_calls" / f"{tag}.jsonl",
                   seed=42 + args.repeat, num_ctx=8192 if not think else 16384)
    clf = RelevanceClassifier(llm, think=think)
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for r in rows:
            if r["posting_id"] in done:
                continue
            pred = clf.classify(r["title"], r["hospital"], r.get("description") if use_desc else None,
                                tag=r["posting_id"])
            pred.update(posting_id=r["posting_id"], mode=args.mode, repeat=args.repeat,
                        digest=llm.digest)
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                print(f"{tag}: {n} done, {(time.time() - t0) / n:.2f}s/posting", flush=True)
    requests.post(f"{OLLAMA_URL}/api/generate", json={"model": args.model, "keep_alive": 0}, timeout=60)
    print(f"{tag}: finished {n} new predictions in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
