"""
Step 2: fetch the full description for each posting in a file (e.g. the gold
sample), using the adapter that enumerated it. Resumable: postings already
fetched are skipped. Robots rules and politeness delays apply to every request.

    .venv/bin/python agentic_pipeline/fetch_descriptions.py data/gold_standard/2026-10-02/sample_full.jsonl
"""
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ise_agents.adapters import BaseAdapter, JobRecord, make_adapter  # noqa: E402
from ise_agents.compliance import RobotsPolicy  # noqa: E402

HERE = Path(__file__).resolve().parent
MIN_CHARS = 200  # shorter descriptions (e.g. m-cloud stubs) are re-fetched from the job page
# Pages that are served for expired postings (sitemaps can lag behind the live job board).
UNAVAILABLE = re.compile(r"(not available at this time|no longer (available|accepting)|job (has been )?(closed|filled)|"
                         r"position (has been )?(filled|closed)|page (not found|cannot be found))", re.I)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("postings")
    ap.add_argument("--sites", default=str(HERE / "config" / "sites_pilot.yaml"))
    args = ap.parse_args()
    path = Path(args.postings)
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    sites = {s["hospital"]: s for s in yaml.safe_load(open(args.sites))["sites"]}
    robots = RobotsPolicy()
    fields = set(JobRecord.__dataclass_fields__)

    # One worker per hospital: sites are fetched in parallel, but each site still
    # gets at most one request per politeness interval (RobotsPolicy.wait is per host).
    todo: dict[str, list[dict]] = {}
    for row in rows:
        if len(row.get("description") or "") < MIN_CHARS:
            todo.setdefault(row["hospital"], []).append(row)
    lock = threading.Lock()
    done = [0]

    def work(h, items):
        adapter = make_adapter(sites[h], robots) or BaseAdapter(h, sites[h]["listing_url"], robots)
        for row in items:
            rec = JobRecord(**{k: v for k, v in row.items() if k in fields})
            try:
                desc = adapter.fetch_description(rec)
                row.update(description=desc, title=rec.title, posted=rec.posted,
                           desc_status="unavailable" if UNAVAILABLE.search(desc[:3000]) else "ok")
            except Exception as e:
                row["desc_status"] = f"error: {type(e).__name__}: {str(e)[:150]}"
            with lock:
                done[0] += 1
                if done[0] % 50 == 0:
                    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                    encoding="utf-8")
                    print(f"{time.strftime('%H:%M:%S')} fetched {done[0]}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, len(todo))) as ex:
        list(ex.map(lambda kv: work(*kv), todo.items()))

    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    ok = sum(len(r.get("description") or "") >= MIN_CHARS for r in rows)
    unavailable = sum(r.get("desc_status") == "unavailable" for r in rows)
    print(f"done: {ok}/{len(rows)} postings have a description of >= {MIN_CHARS} chars; "
          f"{unavailable} flagged unavailable")


if __name__ == "__main__":
    main()
