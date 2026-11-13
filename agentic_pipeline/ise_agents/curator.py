"""
Curator: turns a classified snapshot into the monthly outputs.

- Keeps a persistent seen-store keyed by (hospital, requisition id or URL), taken
  as the UNION over all months, so a posting that disappears and comes back is
  not announced as new again (fixes the production tracker's reset bug).
- Writes a text list of newly observed relevant postings (numbered, title +
  hospital + URL), an Excel file of all currently open ISE-relevant postings, and a run report.
"""
from __future__ import annotations

import calendar
import json
import re
from datetime import date
from pathlib import Path

import pandas as pd


def posting_key(r: dict) -> str:
    """Stable identity of a posting: hospital + canonical URL. (Requisition ids parsed
    from URLs are not reliable: on TalentBrew sitemaps the first number is the company id.)"""
    return f"{r['hospital']}|{r['url'].split('?')[0].split('#')[0].rstrip('/').lower()}"


def tidy_title(t: str) -> str:
    t = re.sub(r"\s+Jobs in .+ at .+$", "", t or "")      # TalentBrew page-title suffix
    t = re.sub(r"\s+", " ", t).strip()
    return t.title() if t.isupper() else t


class Curator:
    def __init__(self, store_dir: Path):
        self.store_dir = store_dir
        store_dir.mkdir(parents=True, exist_ok=True)
        self.seen_path = store_dir / "seen_relevant.jsonl"
        self.seen = {}
        if self.seen_path.exists():
            for line in open(self.seen_path, encoding="utf-8"):
                r = json.loads(line)
                self.seen[r["key"]] = r

    def curate(self, postings: pd.DataFrame, run_date: date, out_dir: Path,
               site_status: pd.DataFrame | None = None, include_borderline: bool = False) -> dict:
        """postings: one row per posting with columns hospital, title, url, req_id and
        the classifier output ie_relevance (+ role_category, entry_level)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        keep = {"relevant", "borderline"} if include_borderline else {"relevant"}
        rel = postings[postings.ie_relevance.isin(keep)].copy()
        rel["key"] = [posting_key(r) for r in rel.to_dict("records")]
        rel = rel.drop_duplicates("key")
        rel["title"] = rel.title.map(tidy_title)
        rel["is_new"] = ~rel.key.isin(self.seen)

        # union seen-store: never forget a posting once announced
        with open(self.seen_path, "a", encoding="utf-8") as f:
            for r in rel[rel.is_new].to_dict("records"):
                rec = {"key": r["key"], "first_seen": run_date.isoformat(), "hospital": r["hospital"],
                       "title": r["title"], "url": r["url"]}
                self.seen[r["key"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        stamp = run_date.strftime("%Y_%m_%d")
        cols = [c for c in ["hospital", "title", "url", "location", "role_category", "entry_level",
                            "ie_explicit", "rationale", "is_new"] if c in rel]
        rel.sort_values(["hospital", "title"])[cols].to_excel(out_dir / f"ise_jobs_ALL_{stamp}.xlsx", index=False)

        new = rel[rel.is_new].sort_values(["hospital", "title"]).reset_index(drop=True)
        month = f"{calendar.month_name[run_date.month]} {run_date.year}"
        txt = out_dir / f"new_relevant_postings_{stamp}.txt"
        with open(txt, "w", encoding="utf-8") as f:
            f.write(f"New ISE-relevant postings, {month}:\n\n\n")
            for i, r in new.iterrows():
                f.write(f"{i + 1}.     {r['title']}, {r['hospital']}:\n\n{r['url']}\n\n\n")

        report = {"run_date": run_date.isoformat(), "postings_classified": int(len(postings)),
                  "relevant_open": int(len(rel)), "relevant_new": int(len(new)),
                  "by_hospital": rel.hospital.value_counts().to_dict(),
                  "new_postings_list": str(txt)}
        if site_status is not None:
            report["sites"] = site_status.to_dict("records")
            report["sites_not_ok"] = site_status[site_status.status != "ok"][["hospital", "status"]].to_dict("records")
        (out_dir / f"run_report_{stamp}.json").write_text(json.dumps(report, indent=2, default=str))
        return report
