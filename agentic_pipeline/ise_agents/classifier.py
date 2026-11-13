"""
Relevance Classifier agent.

Labels a job posting for relevance to industrial and systems engineering (ISE),
following the same rules as the study codebook
(codebook/codebook.md), so labels from different models are comparable.

The system prompt used in the study contained one further context sentence, omitted
here for anonymity (Supplement S5); it contains no labeling rule.
"""
from __future__ import annotations

from .llm import LocalLLM

ROLE_CATEGORIES = [
    "process_performance_quality_improvement",
    "operations_capacity_analytics",
    "data_analytics_bi_decision_support",
    "financial_revenue_cycle_analytics",
    "supply_chain_logistics",
    "project_program_management",
    "clinical_health_it_systems_analysis",
    "strategy_planning",
    "management_engineering",
    "other_ise",
    "not_ise",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "ie_relevance": {"type": "string", "enum": ["relevant", "borderline", "not_relevant"]},
        "role_category": {"type": "string", "enum": ROLE_CATEGORIES},
        "ie_explicit": {"type": "boolean"},
        "entry_level": {"type": "boolean"},
    },
    "required": ["rationale", "ie_relevance", "role_category", "ie_explicit", "entry_level"],
}

SYSTEM_PROMPT = """You are an expert in industrial and systems engineering (ISE) careers in \
hospitals and health systems.

Label rules:
- ie_relevance = "relevant" if the CORE duties apply ISE methods to health-system \
operations: process/performance/quality improvement, Lean or Six Sigma, operations or \
capacity analysis (patient flow, scheduling, staffing), optimization or simulation, \
data analytics or business intelligence for decision support, quality and performance \
measurement, supply chain or logistics analysis, project or program management of \
operational change, health IT / clinical systems analysis (e.g., Epic analyst), \
workforce or productivity analysis, strategic planning analysis, management engineering.
- "borderline" if ISE methods are present but secondary (e.g., a coordinator who mainly \
schedules meetings but also prepares some reports).
- "not_relevant" for direct patient care, clinical or bench research, physicians, nurses, \
therapists, technicians, pure software development without operations content, \
facilities trades, food service, security, and similar.
- Judge by the DUTIES, not by keywords in the title. Titles in hospitals often hide ISE \
work (e.g., "Specialist", "Coordinator", "Consultant").
- role_category: the single best category; use "not_ise" when not_relevant.
- ie_explicit = true only if the text explicitly names industrial engineering, systems \
engineering, management engineering, or IISE (e.g., as an accepted degree).
- entry_level = true if open to students, interns, new graduates, or 0-2 years of experience.
- rationale: one or two sentences citing the duties that drove your decision.
Answer only with the JSON object."""


def build_user_message(title: str, employer: str, description: str | None,
                       max_desc_chars: int = 6000) -> str:
    desc = (description or "").strip()
    if not desc:
        desc = "(No description available. Judge from the title only.)"
    elif len(desc) > max_desc_chars:
        desc = desc[:max_desc_chars] + " ...[truncated]"
    return f"Employer: {employer}\nJob title: {title}\n\nJob description:\n{desc}"


class RelevanceClassifier:
    def __init__(self, llm: LocalLLM, think: bool | str | None = None):
        self.llm = llm
        self.think = think

    def classify(self, title: str, employer: str, description: str | None = None,
                 tag: str = "") -> dict:
        res = self.llm.chat(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": build_user_message(title, employer, description)}],
            schema=SCHEMA, think=self.think, tag=tag or "classify")
        out = dict(res.parsed or {"ie_relevance": None, "parse_error": res.content[:500]})
        out.update({"model": res.model, "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens, "seconds": round(res.seconds, 2)})
        return out
