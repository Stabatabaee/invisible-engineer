"""
Extraction-completeness audit: for every site whose platform reports its own total
(Workday 'total', Phenom 'totalHits', m-cloud 'totalHits'), compare the number of
postings we enumerated with the site's self-reported total on the same day.
Navigator/sitemap sites have no machine-readable total and are reported separately.

    .venv/bin/python analysis/extraction_audit.py [snapshot_dir]
"""
import json, re, sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agentic_pipeline"))
from ise_agents.adapters import MCloudAdapter, PhenomAdapter, WorkdayAdapter  # noqa: E402
from ise_agents.compliance import RobotsPolicy  # noqa: E402

snap = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "snapshots_national" / "2026-10-03"
sites = {s["hospital"]: s for s in yaml.safe_load(open(ROOT / "agentic_pipeline/config/sites_us100.yaml"))["sites"]}
got = pd.DataFrame([json.loads(l) for l in open(snap / "postings.jsonl", encoding="utf-8")]).drop_duplicates("url")
counts = got.groupby("hospital").size()
robots = RobotsPolicy()
rows = []
for h, n in counts.items():
    s = sites.get(h, {})
    kind, total = s.get("adapter", "navigator"), None
    try:
        if kind == "workday":
            a = WorkdayAdapter(h, s["listing_url"], robots); api, _ = a._api_base()
            total = a.post(f"{api}/jobs", json={"appliedFacets": {}, "limit": 1, "offset": 0, "searchText": ""}).json().get("total")
            if total == 2000:  # capped: sum the largest facet instead
                fac = a.post(f"{api}/jobs", json={"appliedFacets": {}, "limit": 1, "offset": 0, "searchText": ""}).json().get("facets", [])
                usable = [f for f in fac if f.get("values")]
                total = max((sum(v.get("count", 0) for v in f["values"]) for f in usable), default=total) if usable else total
        elif kind == "phenom":
            a = PhenomAdapter(h, s["listing_url"], robots)
            base = s["listing_url"].split("?")[0]
            total = a._ddo(a.get(f"{base}?from=0&s=1").text)["eagerLoadRefineSearch"].get("totalHits")
        elif kind == "cws_mcloud":
            a = MCloudAdapter(h, s["listing_url"], robots); q = a._discover_query()
            q.update({"pageSize": 1, "offset": 0} if not a._legacy else {"Limit": 1, "offset": 1, "callback": "cb"})
            from urllib.parse import urlencode
            total = a._jsonp(a._api + "?" + urlencode(q, doseq=True)).get("totalHits")
    except Exception as e:
        total = f"error: {type(e).__name__}"
    rows.append({"hospital": h, "adapter": kind, "enumerated": int(n), "site_total": total})
t = pd.DataFrame(rows)
num = t[pd.to_numeric(t.site_total, errors="coerce").notna()].copy()
num["site_total"] = num.site_total.astype(float)
num["completeness"] = (num.enumerated / num.site_total).clip(upper=None)
out = ROOT / "analysis" / "results" / "extraction_audit.csv"
t.merge(num[["hospital", "completeness"]], on="hospital", how="left").to_csv(out, index=False)
print(num.groupby("adapter").agg(sites=("hospital", "size"), enumerated=("enumerated", "sum"),
                                 site_total=("site_total", "sum"),
                                 median_completeness=("completeness", "median"),
                                 min_completeness=("completeness", "min")).round(3).to_string())
print("\nsites below 95% completeness:\n", num[num.completeness < 0.95][["hospital", "adapter", "enumerated", "site_total", "completeness"]].round(3).to_string(index=False))
print("\nno machine-readable total:", t[~t.hospital.isin(num.hospital)].groupby("adapter").size().to_dict())
