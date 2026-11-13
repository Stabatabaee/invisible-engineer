# Data

Runs write here. Nothing in this folder is committed, because posting text belongs to the employers' career sites and is shared only where a site's terms allow it.

| Folder | Written by | Contents |
|---|---|---|
| `snapshots/<date>/` | `enumerate_sites.py` | All postings enumerated on that date (regional systems), site status, agent traces |
| `snapshots_national/<date>/` | `enumerate_sites.py --sites config/sites_us100.yaml` | The same for the 83 large health systems |
| `gold_standard/<date>/` | `analysis/gold_standard_sample.py`, `fetch_descriptions.py`, `classify_postings.py` | Stratified regional evaluation sample, descriptions, per-model predictions, reference labels |
| `national/` | `national_classify.py`, `national_phase2_sample.py` | Phase 1 classifications and the Phase 2 sample of the large-system analysis |
| `longitudinal/` | `run_monthly.py` | Monthly runs: description and label cache, curated lists, TitleScan shadow runs, per-site outcomes |
| `titlescan_outputs/` | `titlescan/titlescan.py` | TitleScan run outputs read by `analysis/baseline_descriptives.py` |

Model predictions and posting identifiers (employer and canonical URL) will be added with the paper's publication.
