"""
Skills extraction and mapping to the IISE Body of Knowledge (ISEBoK, 14 knowledge areas).

For each ISE-relevant posting, an open-weight model extracts the skills, tools, methods,
accepted degree fields, and minimum experience it asks for, and maps every skill to one
ISEBoK knowledge area or to "outside ISEBoK" (e.g., EHR build certification, clinical
knowledge). Output feeds analysis/skills_analysis.py (demand by knowledge area, curriculum
gaps).

    .venv/bin/python agentic_pipeline/skills_extract.py <postings.jsonl> <ids.txt> <out.jsonl> [--url URL]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ISEBOK = ["Work Design & Measurement", "Operations Research & Analysis", "Engineering Economic Analysis",
          "Facilities Engineering & Energy Management", "Quality & Reliability Engineering",
          "Ergonomics & Human Factors", "Operations Engineering & Management", "Supply Chain Management",
          "Engineering Management", "Safety", "Information Engineering", "Design & Manufacturing Engineering",
          "Product Design & Development", "System Design & Engineering", "Outside ISEBoK"]

SCHEMA = {
    "type": "object",
    "properties": {
        "skills": {"type": "array", "maxItems": 12, "items": {
            "type": "object",
            "properties": {"skill": {"type": "string"},
                           "knowledge_area": {"type": "string", "enum": ISEBOK},
                           "required": {"type": "boolean"}},
            "required": ["skill", "knowledge_area", "required"]}},
        "tools": {"type": "array", "maxItems": 12, "items": {"type": "string"}},
        "methods": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "degree_fields": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "min_years_experience": {"type": ["number", "null"]},
    },
    "required": ["skills", "tools", "methods", "degree_fields", "min_years_experience"],
}

SYSTEM = ("You analyze hospital job postings for a study of industrial and systems engineering (ISE) "
          "skills. From the posting, extract: up to 12 distinct SKILLS the job requires or prefers "
          "(capabilities, e.g. 'process mapping', 'capacity planning', 'SQL reporting', 'Epic Cadence build', "
          "'budget variance analysis'), each mapped to the single best knowledge area of the IISE Body of "
          "Knowledge (or 'Outside ISEBoK' for clinical, EHR-vendor, legal, or other non-ISE skills), and whether "
          "it is required (true) or only preferred (false); named TOOLS/software (e.g. Excel, Tableau, Power BI, "
          "SQL, Python, Epic, Workday); named METHODS (e.g. Lean, Six Sigma, PDSA, simulation, forecasting); "
          "accepted DEGREE fields; and the minimum years of experience (null if not stated). Use only what "
          "the text says; do not invent. Answer in JSON. Knowledge areas: " + "; ".join(ISEBOK[:-1]) + ".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("postings"); ap.add_argument("ids"); ap.add_argument("out")
    ap.add_argument("--url"); ap.add_argument("--model", default="qwen3.6:27b")
    a = ap.parse_args()
    if a.url:
        os.environ["OLLAMA_URL"] = a.url
    from ise_agents.llm import LocalLLM
    ids = {l.strip() for l in open(a.ids) if l.strip()}
    rows = [r for r in map(json.loads, open(a.postings, encoding="utf-8")) if r["posting_id"] in ids]
    out = Path(a.out)
    done = {json.loads(l)["posting_id"] for l in open(out)} if out.exists() else set()
    llm = LocalLLM(a.model, log_path=out.with_suffix(".calls.jsonl"), num_ctx=8192)
    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f:
        for r in rows:
            if r["posting_id"] in done:
                continue
            desc = (r.get("description") or "")[:6000]
            try:
                res = llm.chat([{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": f"Employer: {r['hospital']}\nTitle: {r['title']}\n\n{desc}"}],
                               schema=SCHEMA, think=False, tag=r["posting_id"])
            except Exception as e:
                print(f"skip {r['posting_id']}: {type(e).__name__}", flush=True)
                continue
            rec = {"posting_id": r["posting_id"], "model": a.model, **(res.parsed or {"parse_error": True})}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 100 == 0:
                print(f"{n} done ({(time.time() - t0) / n:.1f}s each)", flush=True)
    print("finished", n)


if __name__ == "__main__":
    main()
