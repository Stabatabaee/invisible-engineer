"""
Rescue pass for systems where agentic discovery failed (no extra LLM calls).

The Navigator's trace often passes the right platform even when it cannot read
the job list (e.g., results render after the page summary is taken, or the agent
lands on a Workday login page). This pass scans every URL the agent visited or
saw in its page summaries for known platforms, tests the deterministic adapter
on it, and records the outcome in the discovery log (recipe = "rescued").
Bot-protected or robots-disallowed pages are still never fetched.

    .venv/bin/python agentic_pipeline/rescue_sites.py
"""
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from discover_sites import LOG, fingerprint, write_config  # noqa: E402
from ise_agents.adapters import make_adapter  # noqa: E402
from ise_agents.compliance import RobotsPolicy  # noqa: E402
from ise_agents.llm import LocalLLM  # noqa: E402
from ise_agents.verifier import Verifier  # noqa: E402

CALLS = HERE / "runs" / "discovery_llm_calls.jsonl"
URL_RE = re.compile(r"https?://[^\s|\"'<>)]+")


def candidate_urls(calls: list[dict]) -> list[str]:
    urls = []
    for c in calls:
        for m in c["messages"]:
            urls += URL_RE.findall(m["content"])
        urls += URL_RE.findall(c.get("content", ""))
    keep = [u.rstrip(".,;") for u in urls
            if re.search(r"myworkdayjobs\.com|job-search-results|/search-results|/jobs/?$|/search-jobs", u)]
    return list(dict.fromkeys(keep))  # unique, in order


def WorkdaySample(adapter, n=30):
    """First page(s) of a Workday site as JobRecords, for the employer check."""
    api, public = adapter._api_base()
    posts = adapter.post(f"{api}/jobs", json={"appliedFacets": {}, "limit": 20, "offset": 0,
                                              "searchText": ""}).json().get("jobPostings", [])
    from ise_agents.adapters import JobRecord
    return [JobRecord(hospital=adapter.hospital, source="workday", title=j.get("title", ""),
                      url=public + j["externalPath"], location=j.get("locationsText")) for j in posts[:n]]


def try_site(hospital: str, urls: list[str], robots: RobotsPolicy, verifier: Verifier) -> dict | None:
    for u in urls:
        if not robots.allowed(u):
            continue
        fp = fingerprint(u, [u], robots)
        if not fp:
            continue
        site = {"hospital": hospital, **fp}
        try:
            adapter = make_adapter(site, robots)
            if fp["adapter"] == "workday":  # probe page 1 only
                api, _ = adapter._api_base()
                n = adapter.post(f"{api}/jobs", json={"appliedFacets": {}, "limit": 20, "offset": 0,
                                                      "searchText": ""}).json().get("total", 0)
            else:
                n = len(adapter.enumerate())
        except Exception as e:
            print(f"  {hospital}: {fp['adapter']} at {u[:80]} failed: {type(e).__name__}")
            continue
        if n:
            # employer check: a fingerprinted platform may belong to a neighbouring employer
            # (e.g. another health system's Workday tenant seen in the trace)
            try:
                sample = adapter.enumerate()[:30] if fp["adapter"] != "workday" else \
                    WorkdaySample(adapter)
            except Exception:
                sample = []
            v = verifier.check(hospital, u, sample) if sample else {"ok": False, "issues": ["no_sample"]}
            if not v["ok"]:
                print(f"  {hospital}: rejected by Verifier ({', '.join(v['issues'])})")
                continue
            return {**fp, "sample_postings": n, "rescued_from": u}
    return None


def main():
    log = list({e["hospital"]: e for e in map(json.loads, open(LOG))}.values())
    calls = [json.loads(l) for l in open(CALLS)]
    by_sys = {}
    for c in calls:
        by_sys.setdefault(c["tag"].split(":", 1)[1], []).append(c)
    robots = RobotsPolicy()
    verifier = Verifier(LocalLLM("qwen3.6:35b-a3b"))
    rescued = 0
    for e in log:
        if e["result"] != "agent_failed":
            continue
        urls = candidate_urls(by_sys.get(e["hospital"], []))
        hit = try_site(e["hospital"], urls, robots, verifier) if urls else None
        print(f"{e['hospital']}: {len(urls)} candidate URLs -> {hit['adapter'] if hit else 'no rescue'}", flush=True)
        if hit:
            rescued += 1
            new = {**e, "result": "ok", "recipe": "rescued", "adapter": hit["adapter"], "ats": hit["ats"],
                   "listing_url": hit["listing_url"], "sample_postings": hit["sample_postings"],
                   "rescued_from": hit["rescued_from"]}
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(new, ensure_ascii=False) + "\n")
    print(f"\nrescued {rescued} systems")
    write_config()


if __name__ == "__main__":
    main()
