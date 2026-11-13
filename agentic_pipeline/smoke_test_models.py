"""
Smoke test: can every locally installed model run the Relevance Classifier
and return valid JSON? Also records speed per model.

The cases below are hand-written sanity checks, NOT evaluation data. Paper
results come only from the full evaluation sample.

    .venv/bin/python agentic_pipeline/smoke_test_models.py [model ...]
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ise_agents.llm import LocalLLM, OLLAMA_URL  # noqa: E402
from ise_agents.classifier import RelevanceClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "agentic_pipeline" / "runs" / "smoke_test_llm_calls.jsonl"
OUT = ROOT / "analysis" / "results" / "smoke_test_models.csv"

# (title, description, expected) - expected is our sanity expectation only.
CASES = [
    ("Performance Improvement Specialist",
     "Lead Lean and Six Sigma projects to reduce emergency department length of stay; "
     "build process maps and control charts; facilitate kaizen events with clinical teams.",
     "relevant"),
    ("Coordinator, Perioperative Services",
     "Develop OR block schedule utilization reports, model case-volume scenarios, and "
     "recommend block reallocation to surgical leadership. Bachelor's in industrial "
     "engineering, operations research or related field.",
     "relevant"),
    ("Data Governance Analyst",
     "Define data quality rules and metadata standards for enterprise analytics; partner "
     "with BI teams on dashboards for operational leaders.",
     "relevant"),
    ("Registered Nurse - Med/Surg",
     "Provide direct patient care, administer medications, and document assessments.",
     "not_relevant"),
    ("Phlebotomy Technician", "Perform venipuncture and specimen labeling.", "not_relevant"),
    ("Senior Software Engineer",
     "Build React front-end features for the patient portal mobile app.",
     "not_relevant"),
]


def installed_models():
    return [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()["models"]]


def unload(model):
    requests.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


THINK = False  # reasoning off (gpt-oss: "low"); set True to compare


def main():
    models = sys.argv[1:] or sorted(installed_models())
    rows = []
    for m in models:
        print(f"\n== {m}")
        t_load = time.time()
        clf = RelevanceClassifier(LocalLLM(m, log_path=LOG, num_ctx=8192), think=THINK)
        for i, (title, desc, exp) in enumerate(CASES):
            try:
                out = clf.classify(title, "Example Health System", desc, tag=f"smoke:{i}")
            except Exception as e:
                out = {"ie_relevance": None, "error": str(e)[:200]}
            ok = out.get("ie_relevance") == exp
            print(f"  [{'ok' if ok else '--'}] {title[:40]:40s} -> {out.get('ie_relevance')} "
                  f"({out.get('seconds')}s)")
            rows.append({"model": m, "think": THINK, "case": i, "title": title, "expected": exp,
                         "predicted": out.get("ie_relevance"),
                         "role_category": out.get("role_category"),
                         "ie_explicit": out.get("ie_explicit"),
                         "valid_json": out.get("ie_relevance") is not None,
                         "seconds": out.get("seconds"),
                         "completion_tokens": out.get("completion_tokens"),
                         "first_call_incl_load": i == 0})
        print(f"  total {time.time() - t_load:.1f}s")
        unload(m)

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    summ = df.groupby("model").agg(
        valid_json=("valid_json", "mean"),
        agrees_with_sanity=("predicted", lambda s: (s == df.loc[s.index, "expected"]).mean()),
        median_sec_per_call=("seconds", lambda s: s[~df.loc[s.index, "first_call_incl_load"]].median()),
    )
    print("\n", summ.to_string())


if __name__ == "__main__":
    main()
