"""
Verifier agent: checks a site's extraction before it is accepted.

1. Employer & content check (LLM): do the sampled records look like job postings
   OF THIS employer? Catches navigation drift, e.g. the agent following an ATS
   vendor's own corporate careers link and returning the vendor's jobs.
2. Volume plausibility (rule): a site that returned many postings before and
   returns zero or a fraction now is flagged instead of silently accepted.

Verdicts are recorded per site per run; they are the data for RQ2
("detected vs. silent failures").
"""
from __future__ import annotations

import random

from .llm import LocalLLM

SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "are_job_postings": {"type": "boolean"},
        "belong_to_employer": {"type": "boolean"},
    },
    "required": ["rationale", "are_job_postings", "belong_to_employer"],
}

SYSTEM = """You audit the output of a web extraction agent. You get the name of a hospital \
or health system, the URL where extraction started, and a sample of extracted records \
(title | location | url). Decide:
- are_job_postings: are these individual job postings (not menu items, news, \
categories, or locations)?
- belong_to_employer: are they postings of THIS employer? Postings hosted on an \
applicant-tracking domain are fine if the URL or titles indicate this employer. Postings \
of a different company (e.g., the software vendor that runs the career site) are NOT.
Answer in JSON."""

UI_NOISE = ["Save for Later", "Apply Now", "Learn More", "View Job", "Save Job"]


def clean_title(t: str) -> str:
    for w in UI_NOISE:
        t = t.replace(w, " ")
    return " ".join(t.split()).strip()


class Verifier:
    def __init__(self, llm: LocalLLM, sample_size: int = 10, min_ratio_vs_history: float = 0.3):
        self.llm = llm
        self.sample_size = sample_size
        self.min_ratio = min_ratio_vs_history

    def check(self, hospital: str, start_url: str, records: list, history: list[int] | None = None) -> dict:
        verdict = {"hospital": hospital, "n": len(records), "ok": True, "issues": []}
        if not records:
            verdict.update(ok=False)
            verdict["issues"].append("zero_results")
            return verdict

        if history:
            ref = sorted(history)[len(history) // 2]
            if ref > 0 and len(records) < self.min_ratio * ref:
                verdict["ok"] = False
                verdict["issues"].append(f"volume_drop: {len(records)} vs median {ref}")

        rng = random.Random(0)
        sample = rng.sample(records, min(self.sample_size, len(records)))
        lines = "\n".join(f"- {clean_title(r.title)[:100]} | {r.location or ''} | {r.url[:140]}" for r in sample)
        res = self.llm.chat(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": f"Employer: {hospital}\nStarted at: {start_url}\n\nSample:\n{lines}"}],
            schema=SCHEMA, think=False, tag=f"verify:{hospital}")
        d = res.parsed or {}
        verdict["llm"] = d
        if not d.get("are_job_postings", False):
            verdict["ok"] = False
            verdict["issues"].append("not_job_postings")
        if not d.get("belong_to_employer", False):
            verdict["ok"] = False
            verdict["issues"].append("wrong_employer")
        return verdict
