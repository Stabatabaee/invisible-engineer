"""
What do health systems ask ISE-relevant hires to know? (RQ5: skills mapped to the IISE Body of Knowledge)

Input   skills extracted by agentic_pipeline/skills_extract.py (Qwen3.6-27B, JSON-schema constrained)
        pilot    : data/national/2026-10-03/skills_pilot.jsonl     (silver-relevant evaluation postings)
        national : data/national/2026-10-03/skills_national_s*.jsonl (cascade-confirmed national postings,
                   weighted by sampling weight x estimated probability of relevance from phase 2)
        contrast : 150 non-clinical postings that the classifier judged not ISE-relevant (baseline)
Quality An independent audit (S8) found the extractor invents content for postings with no text and
        occasionally invents degree fields, so (1) postings with < 200 characters of description are
        excluded, and (2) an ISE or engineering degree counts only if the posting TEXT names it
        (TEXT_ISE / TEXT_ENG below), not merely the extraction.
Weights Horvitz-Thompson sampling weights from the stratified samples, so shares describe the
        population of relevant postings, not the sample.
Outputs analysis/results/skills/
        knowledge_areas.csv  share of postings asking for >= 1 skill in each ISEBoK area (+ required-only)
        tools.csv, methods.csv, degrees.csv  share of postings naming each canonical item
        outside_isebok.csv   what the "Outside ISEBoK" skills are (curriculum-gap themes)
        experience.csv       minimum years of experience
        summary.json         headline numbers for the manuscript
String normalization is rule-based (regex -> canonical label) and listed below for audit.

    .venv/bin/python analysis/skills_analysis.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
NAT = ROOT / "data" / "national" / "2026-10-03"
OUT = ROOT / "analysis" / "results" / "skills"
OUT.mkdir(parents=True, exist_ok=True)

KA = ["Work Design & Measurement", "Operations Research & Analysis", "Engineering Economic Analysis",
      "Facilities Engineering & Energy Management", "Quality & Reliability Engineering",
      "Ergonomics & Human Factors", "Operations Engineering & Management", "Supply Chain Management",
      "Engineering Management", "Safety", "Information Engineering", "Design & Manufacturing Engineering",
      "Product Design & Development", "System Design & Engineering", "Outside ISEBoK"]

TOOLS = [("Epic (any module)", r"\bepic\b"), ("Excel", r"excel"), ("PowerPoint", r"powerpoint"),
         ("Word", r"\bword\b"), ("Microsoft Office (suite)", r"office|microsoft 365|\bms 365"),
         ("SQL", r"\bsql\b"), ("Tableau", r"tableau"), ("Power BI", r"power ?bi"), ("Visio", r"visio"),
         ("Python", r"python"), ("R", r"^r$|\br (programming|language|studio)|rstudio"),
         ("SAS", r"\bsas\b"), ("SPSS", r"spss"), ("Access", r"\baccess\b"),
         ("Workday", r"workday"), ("PeopleSoft", r"peoplesoft"), ("Lawson / Infor", r"lawson|infor\b"),
         ("ServiceNow", r"servicenow"), ("Qlik", r"qlik"), ("Alteryx", r"alteryx"),
         ("Smartsheet", r"smartsheet"), ("MS Project", r"(ms|microsoft) project"),
         ("Google Workspace", r"google"), ("Cerner / Oracle Health", r"cerner|oracle health"),
         ("Simulation software", r"arena|simul8|anylogic|flexsim|simio"),
         ("Statistical software (Minitab, JMP)", r"minitab|\bjmp\b")]

METHODS = [("Lean", r"\blean\b|kaizen|value stream|5s\b|gemba"),
           ("Six Sigma / DMAIC", r"six sigma|6 ?sigma|dmaic|green belt|black belt"),
           ("PDSA / PDCA", r"pdsa|pdca|plan.do"),
           ("Process / continuous / performance improvement", r"(process|continuous|performance|quality) improvement"),
           ("Process mapping / workflow analysis", r"process map|workflow|flowchart|swim ?lane"),
           ("Root cause analysis", r"root cause|rca\b|fishbone|5 whys"),
           ("FMEA / risk assessment", r"fmea|failure mode|risk (assess|manag)"),
           ("Project management", r"project management|pmp|project planning"),
           ("Change management", r"change management"),
           ("Agile / Scrum", r"agile|scrum|kanban"),
           ("Statistical analysis / SPC", r"statistic|regression|spc|control chart|hypothesis"),
           ("Forecasting / predictive modeling", r"forecast|predictive|time series|machine learning"),
           ("Simulation", r"simulation"), ("Optimization", r"optimi[sz]ation|linear program"),
           ("Capacity planning / scheduling", r"capacity|scheduling|staffing model|throughput|patient flow"),
           ("Benchmarking / KPIs", r"benchmark|kpi|metric|dashboard"),
           ("Data analysis / visualization", r"data analy|visuali[sz]|reporting"),
           ("Cost / financial analysis", r"cost|financial|budget|variance|roi\b"),
           ("Time study / work measurement", r"time (and motion )?stud|work measurement|productivity standard"),
           ("Quality assurance / auditing", r"quality assurance|\bqa\b|audit"),
           ("Gap, needs and trend analysis", r"gap analysis|needs assessment|trend analysis"),
           ("Strategic / business planning", r"strategic|business plan"),
           ("Process design / standardization / automation", r"process (design|standardi|automation)"),
           ("Systems development (SDLC, requirements, testing)", r"sdlc|life ?cycle|requirement|testing|waterfall|test plan")]

DEGREES = [("Unspecified / any / related field", r"implied|typically|any field|not (explicitly )?stated|not specified"),
           ("Industrial / systems engineering", r"industrial (and |& |/)?(systems )?engineer|systems engineering|\bise\b|operations research"),
           ("Engineering (other or unspecified)", r"engineer"),
           ("Healthcare administration / public health", r"health ?care admin|health admin|public health|healthcare management|mha\b|health services|health"),
           ("Business / management / finance", r"business|management|finance|accounting|economics|mba\b|supply chain|public admin"),
           ("Computer science / IT / informatics", r"computer|information|informatics|\bit\b|software"),
           ("Mathematics / statistics / data science", r"math|statistic|data science|analytics|quantitative"),
           ("Nursing / clinical", r"nurs|clinical|pharm|medic|\brn\b|respiratory|radiolog|lab"),
           ("Unspecified / any / related field", r"related|any|equivalent|bachelor|master|degree|diploma|\bged\b|\bba\b|\bbs\b")]

TEXT_ISE = re.compile(r"industrial (and |& |/)?(?:systems )?engineer|systems engineering|operations research", re.I)
TEXT_ENG = re.compile(r"engineering", re.I)
MIN_DESC = 200

# generic, non-technical skills (audit: these were forced into knowledge areas); excluded from the
# "technical" shares so that the Body-of-Knowledge mapping is not inflated by soft skills
SOFT = re.compile(r"problem.solv|critical think|analytical think|time management|attention to detail|detail.orient|"
                  r"communicat|interpersonal|teamwork|team player|collaborat|adaptab|flexib|organi[sz]ation(al)? skill|"
                  r"multitask|multi-task|prioriti|self.motivat|customer service|professionalism|work independently|"
                  r"continuous learning|written|verbal|listening|relationship", re.I)
TECH_EXCLUDE = {"Engineering Management", "Outside ISEBoK"}  # technical areas: the other 13 Body-of-Knowledge areas

OUTSIDE = [("EHR / health IT vendor systems", r"epic|cerner|\behr\b|\bemr\b|cadence|willow|beaker|clarity|cogito|meditech|oracle health|build"),
           ("Clinical knowledge / care delivery", r"clinic|patient care|nurs|medical|pharm|care delivery|diagnos|treatment|terminolog"),
           ("Regulatory, compliance, billing and coding", r"regulat|complian|hipaa|joint commission|cms\b|billing|coding|revenue cycle|reimburse|insurance|claims|accredit|audit|legal|policy"),
           ("Communication, customer service and interpersonal", r"communicat|customer|interpersonal|written|verbal|relationship|presentation|team|collaborat|service"),
           ("Administrative / clerical", r"administrat|clerical|data entry|scheduling appointment|filing|typing|office"),
           ("Human resources / recruiting / training", r"human resource|recruit|hiring|training|educat|teach|onboard"),
           ("Finance / accounting", r"financ|account|budget|payroll"),
           ("Healthcare domain and operations knowledge", r"health|hospital|surgical|trauma|organ|cardio|medication|tissue|patient|prior auth|revenue|instrument|\bed\b")]


def first_match(text, rules):
    t = str(text).lower()
    for lab, pat in rules:
        if re.search(pat, t):
            return lab
    return None


def load(which):
    if which == "pilot":
        sk = pd.read_json(NAT / "skills_pilot.jsonl", lines=True)
        meta = pd.read_json(ROOT / "data/gold_standard/2026-10-02/sample_full.jsonl", lines=True)
    else:
        files = sorted(p for p in NAT.glob("skills_national_s*.jsonl") if not p.name.endswith(".calls.jsonl"))
        if not files:
            return None
        sk = pd.concat([pd.read_json(p, lines=True) for p in files]).drop_duplicates("posting_id")
        meta = pd.read_json(NAT / "sample.jsonl", lines=True)
    if which == "contrast":
        files = sorted(p for p in NAT.glob("skills_contrast_s*.jsonl") if not p.name.endswith(".calls.jsonl"))
        if not files:
            return None
        sk = pd.concat([pd.read_json(p, lines=True) for p in files]).drop_duplicates("posting_id")
        meta = pd.read_json(NAT / "sample.jsonl", lines=True)
    sk = sk[~sk.get("parse_error", pd.Series(False, index=sk.index)).fillna(False).astype(bool)]
    d = sk.merge(meta[["posting_id", "hospital", "title", "weight", "stratum", "b0_match", "description"]], on="posting_id", how="left")
    d = d[d.description.fillna("").str.len() >= MIN_DESC]
    if which == "national":
        # relevance weighting: a confirmed posting counts by its estimated probability of being relevant
        # under the frontier-model reference (phase-2 rate of its cell; national_estimates.py)
        sys.path.insert(0, str(ROOT / "analysis"))
        import national_estimates as ne
        p1 = ne.load_phase1(); ref = ne.load_phase2("y")
        p1["p_rel"] = ne.impute(p1, p1.merge(ref, on="posting_id"))
        d = d.merge(p1[["posting_id", "p_rel"]], on="posting_id", how="left")
        d["weight_sampling"] = d.weight
        d["weight"] = d.weight * d.p_rel
        sites = {x["hospital"]: x for x in yaml.safe_load(open(ROOT / "agentic_pipeline/config/sites_us100.yaml"))["sites"]}
        d["region"] = d.hospital.map(lambda h: sites.get(h, {}).get("region", "Northeast (pilot)"))
    return d.reset_index(drop=True)


def wshare(d, mask):
    return float(d.weight[mask].sum() / d.weight.sum())


def item_table(d, col, rules):
    hits = {lab: np.zeros(len(d), bool) for lab, _ in rules}
    other = np.zeros(len(d), bool)
    for i, items in enumerate(d[col]):
        for x in items or []:
            lab = first_match(x, rules)
            if lab:
                hits[lab][i] = True
            else:
                other[i] = True
    rows = [{"item": lab, "share_postings": wshare(d, m), "n_postings": int(m.sum())} for lab, m in hits.items()]
    rows.append({"item": "(other)", "share_postings": wshare(d, other), "n_postings": int(other.sum())})
    return pd.DataFrame(rows).sort_values("share_postings", ascending=False), hits


def analyze(which):
    d = load(which)
    if d is None or d.empty:
        return None
    n = len(d)
    # knowledge areas: share of postings asking for >= 1 skill in the area (any / required only)
    ka_rows = []
    mentions = pd.Series([s["knowledge_area"] for sk in d.skills for s in sk]).value_counts()
    for k in KA:
        anym = np.array([any(s["knowledge_area"] == k for s in sk) for sk in d.skills])
        reqm = np.array([any(s["knowledge_area"] == k and s.get("required") for s in sk) for sk in d.skills])
        ka_rows.append({"knowledge_area": k, "share_postings": wshare(d, anym), "share_postings_required": wshare(d, reqm),
                        "share_skill_mentions": float(mentions.get(k, 0) / mentions.sum()), "n_postings": int(anym.sum())})
    ka = pd.DataFrame(ka_rows).sort_values("share_postings", ascending=False)
    tools, _ = item_table(d, "tools", TOOLS)
    methods, _ = item_table(d, "methods", METHODS)
    degrees, dh = item_table(d, "degree_fields", DEGREES)
    txt = d.description.fillna("")
    dh["Industrial / systems engineering"] &= txt.str.contains(TEXT_ISE).values
    dh["Engineering (other or unspecified)"] &= txt.str.contains(TEXT_ENG).values
    for lab in ("Industrial / systems engineering", "Engineering (other or unspecified)"):
        degrees.loc[degrees.item == lab, ["share_postings", "n_postings"]] = [wshare(d, dh[lab]), int(dh[lab].sum())]
    degrees = degrees.sort_values("share_postings", ascending=False)
    # outside-ISEBoK themes (share of outside-ISEBoK skill mentions)
    out_sk = [s["skill"] for sk in d.skills for s in sk if s["knowledge_area"] == "Outside ISEBoK"]
    themes = pd.Series([first_match(x, OUTSIDE) or "(other)" for x in out_sk]).value_counts(normalize=True)
    outside = themes.rename_axis("theme").reset_index(name="share_outside_mentions")
    yrs = d.min_years_experience
    exp = pd.DataFrame([{"stated": float(d.weight[yrs.notna()].sum() / d.weight.sum()),
                         "median_years": float(yrs.median()), "share_le_2": wshare(d, yrs.le(2).values),
                         "share_ge_5": wshare(d, yrs.ge(5).values)}])
    any_degree = np.array([len(x or []) > 0 for x in d.degree_fields])
    ise_deg = dh["Industrial / systems engineering"]
    eng_any = ise_deg | dh["Engineering (other or unspecified)"]
    isebok_core = np.array([any(s["knowledge_area"] in KA[:-1] for s in sk) for sk in d.skills])
    tech = [[s for s in sk if not SOFT.search(s["skill"])] for sk in d.skills]
    tech_any = np.array([any(s["knowledge_area"] in KA[:-1] for s in sk) for sk in tech])
    tech_core = np.array([any(s["knowledge_area"] not in TECH_EXCLUDE for s in sk) for sk in tech])
    tech_core_req = np.array([any(s["knowledge_area"] not in TECH_EXCLUDE and s.get("required") for s in sk) for sk in tech])
    n_core_areas = np.array([len({s["knowledge_area"] for s in sk} - TECH_EXCLUDE) for sk in tech])
    soft_share = float(np.mean([bool(SOFT.search(s["skill"])) for sk in d.skills for s in sk]))
    inside = np.array([np.mean([s["knowledge_area"] != "Outside ISEBoK" for s in sk]) if sk else np.nan for sk in tech])
    okin = ~np.isnan(inside)
    summ = {"postings": n, "postings_weighted": float(d.weight.sum()),
            "share_with_any_isebok_skill": wshare(d, isebok_core),
            "share_with_technical_isebok_skill_excl_soft": wshare(d, tech_any),
            "share_with_core_technical_area_excl_EM_soft": wshare(d, tech_core),
            "share_with_required_core_technical_area": wshare(d, tech_core_req),
            "share_with_2plus_core_technical_areas": wshare(d, n_core_areas >= 2),
            "soft_skill_share_of_mentions": soft_share,
            "mean_share_of_technical_skills_inside_isebok": float(np.average(inside[okin], weights=d.weight.values[okin])),
            "mean_core_technical_areas": float(np.average(n_core_areas, weights=d.weight.values)),
            "share_with_3plus_core_technical_areas": wshare(d, n_core_areas >= 3),
            "share_naming_a_degree_field": wshare(d, any_degree),
            "share_accepting_ise_degree": wshare(d, ise_deg),
            "share_accepting_any_engineering_degree": wshare(d, eng_any),
            "share_ise_degree_among_naming_a_field": float(d.weight[ise_deg].sum() / d.weight[any_degree].sum()) if any_degree.any() else np.nan,
            "outside_isebok_share_of_skill_mentions": float(mentions.get("Outside ISEBoK", 0) / mentions.sum()),
            "mean_skills_per_posting": float(np.mean([len(s) for s in d.skills])),
            "top_knowledge_areas": ka.head(5)[["knowledge_area", "share_postings"]].round(3).values.tolist(),
            "top_tools": tools.head(6)[["item", "share_postings"]].round(3).values.tolist(),
            "top_methods": methods.head(6)[["item", "share_postings"]].round(3).values.tolist()}
    for name, t in [("knowledge_areas", ka), ("tools", tools), ("methods", methods), ("degrees", degrees),
                    ("outside_isebok", outside), ("experience", exp)]:
        t.to_csv(OUT / f"{name}_{which}.csv", index=False)
    if which == "national" and "region" in d:
        reg = []
        for r, g in d.groupby("region"):
            reg.append({"region": r, "postings": len(g), **{k: wshare(g, np.array([any(s["knowledge_area"] == k for s in sk) for sk in g.skills]))
                                                           for k in KA}})
        pd.DataFrame(reg).to_csv(OUT / "knowledge_areas_by_region.csv", index=False)
    return summ, ka, tools, methods, degrees, outside


def main():
    pd.set_option("display.width", 200)
    res = {}
    for which in ("pilot", "national", "contrast"):
        r = analyze(which)
        if r is None:
            print(f"[{which}] no skills file yet")
            continue
        summ, ka, tools, methods, degrees, outside = r
        res[which] = summ
        print(f"\n===== {which}: {summ['postings']} postings =====")
        print(json.dumps({k: v for k, v in summ.items() if not k.startswith("top_")}, indent=1))
        for name, t in [("knowledge areas", ka), ("tools", tools.head(12)), ("methods", methods.head(12)),
                        ("degrees", degrees), ("outside ISEBoK themes", outside)]:
            print(f"--- {name}\n" + t.round(3).to_string(index=False))
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
