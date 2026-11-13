"""
Stronger non-LLM baselines (defined before looking at their results).

B0+   improved keyword rule on the TITLE: word-boundary matching (fixes the
      TitleScan's substring bug, e.g. "rn" in "internal") and a broader ISE
      vocabulary taken from the codebook's role categories.
B0d   the same vocabulary applied to the full DESCRIPTION (relevant if >= 2
      distinct ISE terms and no clinical-role title term), i.e. keywords given the
      same information the LLMs get.
EMB   nomic-embed-text embeddings of title + description, logistic regression,
      5-fold stratified cross-validation (out-of-fold predictions). This baseline
      is *trained* on the reference labels, so it is a strong, favourable baseline.

Writes predictions in the same format as classify_postings.py so evaluate.py
scores them with identical metrics.

    .venv/bin/python analysis/baselines.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "data" / "gold_standard" / "2026-10-02"
PRED = G / "predictions"
EMB_URL = "http://127.0.0.1:11437/api/embed"

# ISE vocabulary per codebook role category (fixed a priori)
ISE_TERMS = [
    # process / performance / quality improvement
    "process improvement", "performance improvement", "quality improvement", "continuous improvement",
    "lean", "six sigma", "kaizen", "value stream", "pdsa", "quality analyst",
    # operations & capacity
    "operations analyst", "operations manager", "capacity", "patient flow", "throughput", "scheduling analyst",
    "staffing analyst", "workforce", "productivity", "utilization", "efficiency",
    # data analytics / decision support
    "data analyst", "data scientist", "analytics", "business intelligence", "decision support", "reporting analyst",
    "dashboard", "informatics",
    # financial / revenue cycle analytics
    "financial analyst", "finance analyst", "revenue cycle analyst", "budget analyst", "cost analyst",
    # supply chain
    "supply chain", "procurement", "sourcing", "materials management", "logistics", "inventory",
    # project / program management
    "project manager", "program manager", "project coordinator", "pmo", "transformation",
    # clinical / health IT systems analysis
    "systems analyst", "application analyst", "applications analyst", "epic analyst", "epic", "ehr", "clarity",
    # strategy & planning / management engineering / ISE explicit
    "strategic planning", "strategy", "management engineer", "industrial engineer", "systems engineer",
    "industrial engineering", "systems engineering", "operations research", "simulation", "optimization",
]
CLINICAL = re.compile(r"\b(nurse|rn|lpn|physician|md|np|aprn|crna|therapist|technologist|technician|tech|"
                      r"phlebotom\w*|sonographer|paramedic|emt|aide|medical assistant|pharmacist|dietitian|"
                      r"psychiatrist|psychologist|surgeon|hospitalist|resident|fellow|social worker|lcsw)\b", re.I)
TERM_RE = {t: re.compile(r"\b" + re.escape(t) + r"\b", re.I) for t in ISE_TERMS}


def b0_plus(title: str) -> bool:
    t = str(title)
    return any(r.search(t) for r in TERM_RE.values()) and not CLINICAL.search(t)


def b0_desc(title: str, desc: str) -> bool:
    if CLINICAL.search(str(title)):
        return False
    text = f"{title} {desc or ''}"
    return sum(1 for r in TERM_RE.values() if r.search(text)) >= 2


def embed(texts, batch=32):
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(EMB_URL, json={"model": "nomic-embed-text",
                                         "input": [f"classification: {t}" for t in texts[i:i + batch]]},
                          timeout=600)
        r.raise_for_status()
        out += r.json()["embeddings"]
    return np.array(out)


def write(name, ids, labels):
    with open(PRED / f"{name}.jsonl", "w") as f:
        for pid, y in zip(ids, labels):
            f.write(json.dumps({"posting_id": pid, "ie_relevance": "relevant" if y else "not_relevant"}) + "\n")


def main():
    s = pd.read_json(G / "sample_full.jsonl", lines=True)
    s["description"] = s.description.fillna("")
    write("BASE_B0plus_title", s.posting_id, s.title.map(b0_plus))
    write("BASE_B0_description", s.posting_id, [b0_desc(t, d) for t, d in zip(s.title, s.description)])

    silver = pd.read_csv(G / "silver_labels.csv")[["posting_id", "silver"]]
    d = s.merge(silver, on="posting_id")
    d = d[d.silver.notna()].reset_index(drop=True)
    cache = G / "embeddings_nomic.npy"
    if cache.exists():
        X = np.load(cache)
    else:
        X = embed([f"{t}. {re.sub(r'\\s+', ' ', x)[:3000]}" for t, x in zip(d.title, d.description)])
        np.save(cache, X)
    y = d.silver.astype(int).values
    oof = np.zeros(len(d), dtype=int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        clf.fit(X[tr], y[tr], sample_weight=d.weight.values[tr])
        oof[te] = clf.predict(X[te])
    write("BASE_embedding_logreg_cv", d.posting_id, oof)
    print("baselines written:", [p.name for p in PRED.glob("BASE_*.jsonl")])


if __name__ == "__main__":
    main()
