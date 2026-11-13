"""
Step 1 of a run: enumerate ALL postings on every site that has a tier-1
adapter, and write a dated snapshot (no keyword pre-filter, no LLM yet).

    .venv/bin/python agentic_pipeline/enumerate_sites.py [--sites config/sites_pilot.yaml]

Output: data/snapshots/<YYYY-MM-DD>/postings.jsonl  and  site_status.csv
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ise_agents.adapters import make_adapter  # noqa: E402
from ise_agents.compliance import RobotsPolicy  # noqa: E402
from ise_agents.llm import LocalLLM  # noqa: E402
from ise_agents.navigator import Navigator  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=str(HERE / "config" / "sites_pilot.yaml"))
    ap.add_argument("--only", nargs="*", help="hospital name substrings to run")
    ap.add_argument("--agent-model", default="qwen3.6:35b-a3b", help="model for Navigator/Verifier")
    ap.add_argument("--out-root", default=str(ROOT / "data" / "snapshots"), help="snapshot parent directory")
    args = ap.parse_args()

    sites = yaml.safe_load(open(args.sites))["sites"]
    if args.only:
        sites = [s for s in sites if any(o.lower() in s["hospital"].lower() for o in args.only)]

    snap = Path(args.out_root) / date.today().isoformat()
    snap.mkdir(parents=True, exist_ok=True)
    robots = RobotsPolicy()
    status = []
    nav = Navigator(LocalLLM(args.agent_model, log_path=snap / "agent_llm_calls.jsonl"),
                    robots, HERE / "config" / "learned_adapters")

    with open(snap / "postings.jsonl", "a", encoding="utf-8") as f:
        for s in sites:
            t0 = time.time()
            row = {"hospital": s["hospital"], "adapter": s.get("adapter", "navigator"),
                   "n_postings": 0, "status": None, "error": None}
            adapter = make_adapter(s, robots)
            if s.get("adapter") == "excluded":
                row["status"] = "excluded_compliance"
            elif adapter is None:
                recs, info = nav.enumerate(s["hospital"], s["listing_url"], homepage=s.get("homepage"))
                for r in recs:
                    f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
                row.update(n_postings=len(recs), recipe=info.get("recipe_source"),
                           agent_calls=info.get("agent_calls"), error=info.get("error"),
                           status="ok" if recs else "agent_failed")
                with open(snap / "navigator_traces.jsonl", "a", encoding="utf-8") as tf:
                    tf.write(json.dumps(info, ensure_ascii=False, default=str) + "\n")
            else:
                try:
                    recs = adapter.enumerate()
                    for r in recs:
                        f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
                    row.update(n_postings=len(recs), status="ok" if recs else "zero_results")
                except Exception as e:
                    row.update(status="error", error=f"{type(e).__name__}: {str(e)[:200]}")
            row["seconds"] = round(time.time() - t0, 1)
            print(row, flush=True)
            status.append(row)

    out = snap / "site_status.csv"
    df = pd.DataFrame(status)
    if out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("hospital", keep="last")
    df.to_csv(out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
