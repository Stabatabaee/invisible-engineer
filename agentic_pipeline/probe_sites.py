"""
Site profiling: open each career site's (empty-keyword) search page in a real
browser and record the JSON data feeds the page itself loads. This tells us
which ATS each site uses and whether a structured job feed exists, which in
turn decides between a deterministic adapter and the agentic Navigator.

    .venv/bin/python agentic_pipeline/probe_sites.py
"""
import json
import sys
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ise_agents.compliance import RobotsPolicy  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "site_probe.json"


def main():
    sites = yaml.safe_load(open(HERE / "config" / "sites_pilot.yaml"))["sites"]
    robots = RobotsPolicy()
    report = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for s in sites:
            url = s["listing_url"]
            entry = {"hospital": s["hospital"], "url": url,
                     "robots_allowed": robots.allowed(url), "feeds": []}
            if not entry["robots_allowed"]:
                print(f"SKIP (robots.txt) {s['hospital']}")
                report.append(entry)
                continue
            page = browser.new_page(user_agent=robots.user_agent)
            feeds = []

            def on_response(resp, feeds=feeds):
                ct = resp.headers.get("content-type", "")
                if "json" not in ct or resp.request.resource_type not in ("xhr", "fetch"):
                    return
                try:
                    body = resp.text()
                except Exception:
                    return
                feeds.append({"url": resp.url[:300], "method": resp.request.method,
                              "post_data": (resp.request.post_data or "")[:500],
                              "bytes": len(body), "head": body[:400]})

            page.on("response", on_response)
            try:
                page.goto(url, wait_until="networkidle", timeout=60000)
            except Exception as e:
                entry["error"] = str(e)[:200]
            entry["title"] = page.title() if not entry.get("error") else None
            entry["final_url"] = page.url
            entry["n_anchors"] = page.locator("a").count()
            entry["feeds"] = sorted(feeds, key=lambda f: -f["bytes"])[:6]
            print(f"{s['hospital']}: anchors={entry['n_anchors']} json_feeds={len(feeds)} "
                  f"largest={[f['url'][:90] for f in entry['feeds'][:2]]}")
            page.close()
            report.append(entry)
        browser.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
