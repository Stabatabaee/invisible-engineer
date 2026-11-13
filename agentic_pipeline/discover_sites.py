"""
Site discovery from a homepage only (scale-up to ~100 U.S. health systems).

For each system in config/us_health_systems_seed.csv:
  1. Navigator (agentic) starts at the HOMEPAGE, finds the job list, and learns a
     recipe; the Verifier checks a 3-page sample.
  2. Fingerprint the job list's platform. Known platforms are switched to the
     deterministic adapters (complete and cheaper):
        Workday  -> links/URL on *.myworkdayjobs.com
        Phenom   -> page embeds `phApp.ddo` with eagerLoadRefineSearch
        m-cloud  -> page calls m-cloud.io job search
     Anything else keeps the learned Navigator recipe.
  3. Write config/sites_us100.yaml and a discovery log (the paper's scale-up table).

    .venv/bin/python agentic_pipeline/discover_sites.py [--limit N]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
import yaml
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ise_agents.compliance import RobotsPolicy  # noqa: E402
from ise_agents.llm import LocalLLM  # noqa: E402
from ise_agents.navigator import Navigator  # noqa: E402

OUT_YAML = HERE / "config" / "sites_us100.yaml"
LOG = HERE / "runs" / "discovery_log.jsonl"


def fingerprint(url: str, job_urls: list[str], robots: RobotsPolicy) -> dict:
    """Return {'adapter': ..., 'listing_url': ...} for a known platform, else {}."""
    wd = next((u for u in [url] + job_urls if "myworkdayjobs.com" in u), None)
    if wd:
        p = urlparse(wd)
        parts = [s for s in p.path.split("/") if s and not re.fullmatch(r"[a-z]{2}-[A-Z]{2}", s)]
        if parts:
            return {"adapter": "workday", "ats": "workday",
                    "listing_url": f"{p.scheme}://{p.netloc}/en-US/{parts[0]}"}
    if not robots.allowed(url):
        return {}
    mcloud, html = [], ""
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True)
        pg = b.new_page(user_agent=robots.user_agent)
        pg.on("request", lambda r: mcloud.append(r.url) if "m-cloud.io/api/job" in r.url else None)
        try:
            pg.goto(url, wait_until="networkidle", timeout=60000)
            html = pg.content()
        except Exception:
            pass
        b.close()
    if "phApp.ddo" in html and "eagerLoadRefineSearch" in html:
        p = urlparse(url.split("?")[0])
        path = re.sub(r"/(search-results|jobs|home|job)(/.*)?$", "", p.path.rstrip("/"))  # path only, never the host
        return {"adapter": "phenom", "ats": "phenom", "listing_url": f"{p.scheme}://{p.netloc}{path}/search-results"}
    if mcloud:
        return {"adapter": "cws_mcloud", "ats": "wordpress_jobsearch", "listing_url": url.split("?")[0]}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default="qwen3.6:35b-a3b")
    args = ap.parse_args()
    seed = pd.read_csv(HERE / "config" / "us_health_systems_seed.csv")
    if args.limit:
        seed = seed.head(args.limit)
    done = set()
    if LOG.exists():
        done = {e["hospital"] for e in map(json.loads, open(LOG))
                if e["result"] in ("ok", "excluded_compliance")}  # failed systems are retried

    robots = RobotsPolicy()
    nav = Navigator(LocalLLM(args.model, log_path=HERE / "runs" / "discovery_llm_calls.jsonl"),
                    robots, HERE / "config" / "learned_adapters", max_pages=3)
    for s in seed.to_dict("records"):
        if s["hospital"] in done:
            continue
        t0 = time.time()
        entry = {"hospital": s["hospital"], "homepage": s["homepage"], "region": s["region"], "type": s["type"]}
        if not robots.allowed(s["homepage"]):
            entry.update(result="excluded_compliance", note="homepage disallowed by robots.txt")
        else:
            # homepage first; then the conventional careers subdomains (no bot-protection bypass:
            # a start point that blocks automated browsers is simply skipped)
            root = ".".join(urlparse(s["homepage"]).netloc.split(".")[-2:])
            starts = [s["homepage"], f"https://jobs.{root}", f"https://careers.{root}"]
            recs, info, tried = [], {}, []
            for start in starts:
                try:
                    requests.head(start, timeout=10, allow_redirects=True)
                except Exception:
                    continue  # subdomain does not exist
                tried.append(start)
                recs, info = nav.enumerate(s["hospital"], start)
                if recs:
                    break
            entry["start_points_tried"] = tried
            entry.update(agent_calls=info.get("agent_calls"), recipe=info.get("recipe_source"),
                         error=info.get("error"), sample_postings=len(recs),
                         trace=[t.get("url") for t in info.get("trace", [])],
                         verifier=[v.get("issues") for v in info.get("verifications", [])])
            if recs:
                cache = HERE / "config" / "learned_adapters" / (re.sub(r"\W+", "_", s["hospital"]) + ".json")
                start = json.loads(cache.read_text())["start_url"] if cache.exists() else s["homepage"]
                fp = fingerprint(start, [r.url for r in recs[:20]], robots)
                entry.update(result="ok", listing_url=fp.get("listing_url", start),
                             adapter=fp.get("adapter", "navigator"), ats=fp.get("ats", "unknown"))
            else:
                entry.update(result="agent_failed")
        entry["seconds"] = round(time.time() - t0, 1)
        print({k: entry.get(k) for k in ("hospital", "result", "adapter", "sample_postings", "seconds")}, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    write_config()


def write_config():
    """Scaled-up site config = pilot sites + the latest discovery result per system."""
    log = list({e["hospital"]: e for e in map(json.loads, open(LOG))}.values())  # latest entry per system
    sites = yaml.safe_load(open(HERE / "config" / "sites_pilot.yaml"))["sites"]
    for e in log:
        site = {"hospital": e["hospital"], "homepage": e["homepage"], "region": e["region"], "type": e["type"],
                "listing_url": e.get("listing_url", e["homepage"]), "ats": e.get("ats", "unknown")}
        if e["result"] == "excluded_compliance":
            site["adapter"] = "excluded"
        elif e.get("adapter") and e["adapter"] != "navigator":
            site["adapter"] = e["adapter"]
        elif e["result"] != "ok":
            site["note"] = f"discovery {e['result']}; Navigator retries from homepage each run"
            site["listing_url"] = e["homepage"]
        sites.append(site)
    OUT_YAML.write_text(yaml.safe_dump({"sites": sites}, allow_unicode=True, sort_keys=False))
    d = pd.DataFrame(log)
    print(d.groupby("result").size().to_string())
    print(d.get("adapter", pd.Series(dtype=str)).value_counts().to_string())


if __name__ == "__main__":
    main()
