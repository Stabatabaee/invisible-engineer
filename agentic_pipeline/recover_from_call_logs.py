"""
Recover classification records from the per-call LLM logs (llm_calls/<tag>.jsonl) for postings
whose output line was lost when a worker was stopped before flushing its file buffer.
A recovered record is identical to what classify_rows would have written: the parsed JSON plus
model, prompt_tokens, completion_tokens, seconds, posting_id.

    .venv/bin/python agentic_pipeline/recover_from_call_logs.py data/national/2026-10-03 qwen9b_think_verify
"""
import json
import sys
from pathlib import Path


def main(nat, prefix):
    nat = Path(nat)
    outs = sorted(nat.glob(f"{prefix}*.jsonl"))
    done = {json.loads(l)["posting_id"] for p in outs for l in open(p)}
    total = 0
    for log in sorted((nat / "llm_calls").glob(f"{prefix}*.jsonl")):
        out = nat / log.name  # same name as the output file of that worker
        rec = []
        for l in open(log):
            r = json.loads(l)
            pid = r["tag"]
            if pid in done or not r.get("parsed_ok"):
                continue
            try:
                parsed = json.loads(r["content"])
            except (json.JSONDecodeError, TypeError):
                continue
            parsed.update({"model": r["model"], "prompt_tokens": r.get("prompt_tokens"),
                           "completion_tokens": r.get("completion_tokens"),
                           "seconds": round(float(r.get("seconds") or 0), 2), "posting_id": pid})
            rec.append(parsed); done.add(pid)
        if rec:
            with open(out, "a", encoding="utf-8") as f:
                for x in rec:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"{log.name}: recovered {len(rec)}")
        total += len(rec)
    print("recovered", total, "| now done:", len(done))


if __name__ == "__main__":
    main(*sys.argv[1:3])
