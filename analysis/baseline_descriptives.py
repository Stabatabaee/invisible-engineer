"""
Descriptive statistics of the existing rule-based (Playwright) pipeline outputs.

Reads TitleScan's monthly outputs in data/titlescan_outputs/ READ-ONLY and writes summary
tables to analysis/results/. These numbers describe the baseline system for the
paper (Section: Baseline system and motivating evidence).

Run from the project root:
    .venv/bin/python paper_agentic_job_extraction/analysis/baseline_descriptives.py
"""
from pathlib import Path
import re
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parents[1]
TRACKER_OUT = PAPER_DIR / "data" / "titlescan_outputs"
RES_DIR = PAPER_DIR / "analysis" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

# Sites configured in titlescan/titlescan.py (13 health systems).
CONFIGURED_SITES = [
    "Children’s Hospital of Philadelphia", "Northwell Health", "New York-Presbyterian",
    "Memorial Sloan Kettering", "NYU Langone Health", "Montefiore Medical Center",
    "Hackensack Meridian Health", "Holy Name", "New Bridge Medical Center",
    "Valley Health System", "St. Joseph’s Wayne Hospital", "Englewood Hospital",
    "St. Mary’s Hospital for Children",
]

# BAD_TERMS from the baseline, checked as substrings exactly as the baseline does.
BASELINE_BAD_TERMS = [
    "nurse", "rn", "registered nurse", "clinical nurse", "nursing assistant",
    "physician", "provider", "phlebotomy", "laboratory", "lab scientist",
    "medical laboratory", "technologist", "technician", "rehabilitation aide",
    "behavior analyst", "billing compliance", "care coordinator",
    "clinical supply chain coordinator", "supply chain coordinator",
    "supply chain associate", "account representative", "patient engagement trainer",
    "medical director", "research assistant", "postdoctoral", "staff scientist",
    "scientist i", "scientist ii", "animal research", "cafeteria", "security",
    "driver", "food", "pharmacy technician", "wayfinding", "signage",
]

# Ordinary IE/analytics titles that the substring filter would wrongly reject.
PROBE_TITLES = [
    "Data Governance Analyst", "Internal Audit Analyst", "Intern - Data Analytics",
    "Modernization Project Manager", "External Reporting Analyst",
    "Provider Data Analyst", "Information Security Analyst",
    "Laboratory Operations Data Analyst", "Eastern Region Operations Analyst",
]


def run_date(path):
    m = re.search(r"(\d{4}_\d{2}_\d{2})", path.name)
    return m.group(1) if m else None


def main():
    all_files = sorted(TRACKER_OUT.glob("hospital_jobs_ALL_*.xlsx"))
    runs = []
    per_site = []
    for fp in all_files:
        d = pd.read_excel(fp)
        date = run_date(fp)
        new_fp = TRACKER_OUT / fp.name.replace("_ALL_", "_NEW_")
        n_new = len(pd.read_excel(new_fp)) if new_fp.exists() else None
        sites_hit = d["hospital"].nunique() if "hospital" in d else 0
        runs.append({"run_date": date, "n_jobs": len(d), "n_new": n_new,
                     "sites_with_results": sites_hit,
                     "schema_columns": len(d.columns)})
        if "hospital" in d:
            vc = d["hospital"].value_counts()
            for site in CONFIGURED_SITES:
                per_site.append({"run_date": date, "hospital": site,
                                 "n_jobs": int(vc.get(site, 0))})

    runs_df = pd.DataFrame(runs)
    site_df = pd.DataFrame(per_site).pivot(index="hospital", columns="run_date", values="n_jobs")
    runs_df.to_csv(RES_DIR / "baseline_runs.csv", index=False)
    site_df.to_csv(RES_DIR / "baseline_jobs_by_site.csv")

    # Sites that returned zero results in every run (silent failures or true zero).
    never = site_df[(site_df.fillna(0) == 0).all(axis=1)].index.tolist()

    # Filter false-negative probe.
    probe = [{"title": t,
              "rejected_by": [b for b in BASELINE_BAD_TERMS if b in t.lower()]}
             for t in PROBE_TITLES]
    probe_df = pd.DataFrame(probe)
    probe_df["rejected"] = probe_df["rejected_by"].str.len() > 0
    probe_df.to_csv(RES_DIR / "baseline_filter_probe.csv", index=False)

    print("Runs:\n", runs_df.to_string(index=False))
    print("\nJobs by site:\n", site_df.fillna(0).astype(int).to_string())
    print("\nSites with zero results in every run:", never)
    print("\nFilter probe:\n", probe_df.to_string(index=False))


if __name__ == "__main__":
    main()
