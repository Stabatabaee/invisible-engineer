"""
Build the online supplement (manuscript/supplement.tex) directly from result files,
so every number in it is reproducible.

S1 codebook (decision rules)   S2 discovery outcome per health system
S3 SPC simulation results      S4 model inventory     S5 classifier prompt
S6 national phase-2 design      S7 recall guarantee (conformal risk control)
S8 skills extraction: prompt, normalization rules, audit

    .venv/bin/python analysis/make_supplement.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agentic_pipeline"))
from ise_agents.classifier import SYSTEM_PROMPT  # noqa: E402

OUT = ROOT / "manuscript" / "supplement.tex"
OUT.parent.mkdir(parents=True, exist_ok=True)


def tex(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s.replace("’", "'")


def codebook_rules():
    md = (ROOT / "data" / "gold_standard" / "codebook.md").read_text()
    rows = re.findall(r"^\| (R\d+) \| (.+?) \| (.+?) \|$", md, re.M)
    body = "\n".join(f"{r} & {tex(sit).replace('*', '')} & {tex(lab).replace('`', '').replace('*', '')} \\\\" for r, sit, lab in rows)
    return body


def discovery_table():
    log = list({e["hospital"]: e for e in map(json.loads, open(ROOT / "agentic_pipeline/runs/discovery_log.jsonl"))}.values())
    snap = ROOT / "data" / "snapshots_national" / "2026-10-03"
    counts = pd.DataFrame([json.loads(l) for l in open(snap / "postings.jsonl", encoding="utf-8")]) \
        .drop_duplicates("url").groupby("hospital").size()
    rows = []
    for e in sorted(log, key=lambda e: (e["region"], e["hospital"])):
        how = {"ok": "agent", "agent_failed": "not reached", "excluded_compliance": "excluded (compliance)"}[e["result"]]
        if e.get("recipe") == "rescued":
            how = "rescue pass"
        if e.get("recipe") == "rescue_rejected_posthoc":
            how = "rejected (wrong employer)"
        plat = e.get("adapter") or "--"
        plat = "learned recipe" if plat == "navigator" else plat
        n = 0 if e.get("recipe") == "rescue_rejected_posthoc" else int(counts.get(e["hospital"], 0))
        if how == "not reached" and n > 0:
            how = "reached on retry$^{\\dagger}$"
        rows.append(f"{tex(e['hospital'])} & {e['region']} & {e['type']} & {how} & {tex(plat)} & {n:,} \\\\")
    return "\n".join(rows)


def spc_table():
    t = pd.read_csv(ROOT / "analysis/results/spc/spc_results.csv")
    out = []
    for (cv, det), g in t.groupby(["cv", "detector"], sort=False):
        fa = g[g.scenario == "in_control"].false_alarms_per_site_year.item()
        vals = []
        for sc in ("collapse", "major_50", "partial_25"):
            r = g[g.scenario == sc].iloc[0]
            delay = "--" if pd.isna(r.mean_delay_months) else f"{r.mean_delay_months:.1f}"
            vals.append(f"{r.p_detect_3m:.2f} ({delay})")
        out.append(f"{cv:.0%} & {det.title()} & {fa:.3f} & " + " & ".join(vals) + r" \\")
    return "\n".join(out).replace("%", r"\%")


def phase2_table():
    sys.path.insert(0, str(ROOT / "analysis"))
    import national_estimates as ne
    d = ne.load_phase1()
    ref = pd.read_csv(ne.VAL / "validation_reference.csv")
    m = d.merge(ref, on="posting_id")
    names = {"relevant": "relevant", "borderline": "borderline", "not_relevant": "not relevant"}
    post = {"confirmed": "confirmed", "rejected": "rejected", "pending": "no answer", "-": "--"}
    cells = pd.read_csv(ROOT / "analysis/results/national/phase2_cells.csv")
    cpi = {r.cell: (r.cp_low, r.cp_high) for r in cells.itertuples()}
    rows = []
    for c, g in d.groupby("cell"):
        h, lab, v = c.split("|")
        mm = m[m.cell == c]
        cp = cpi.get(c)
        ci = f"{cp[0]:.3f}--{cp[1]:.3f}" if cp is not None else "--"
        rows.append(f"{h} & {names.get(lab, lab)} & {post[v]} & {len(g):,} & {g.weight.sum():,.0f} & {len(mm)} & "
                    f"{int(mm.y.sum())} & {ci} & {int(mm.y_bpos.sum())} \\\\")
    return "\n".join(rows)


def conformal_tables():
    a = pd.read_csv(ROOT / "analysis/results/conformal/summary.csv")
    sel = "\n".join(f"{r.alpha:.2f} & {r.mean_test_fnr:.3f} & {r.share_fnr_le_alpha:.2f} & {r.mean_weighted_recall:.3f} & "
                     f"{r.mean_weighted_precision:.3f} & {r.mean_flag_rate:.3f} & {r.mean_total_tflops:.0f} \\\\" for r in a.itertuples())
    b = pd.read_csv(ROOT / "analysis/results/conformal/price_of_guarantee.csv")
    price = "\n".join(f"{tex(r.score)} & {r.tflops:.0f} & {r.alpha:.2f} & {r.n_pos} & {r.mean_test_fnr:.3f} & "
                       f"{r.share_fnr_le_alpha:.2f} & {r.mean_flag_rate:.3f} & {r.p90_flag_rate:.3f} \\\\" for r in b.itertuples())
    return sel, price


def skills_rules():
    sys.path.insert(0, str(ROOT / "analysis"))
    import skills_analysis as sa
    out = []
    for name, rules in (("Tools", sa.TOOLS), ("Methods", sa.METHODS), ("Degree fields", sa.DEGREES), ("Outside-Body-of-Knowledge themes", sa.OUTSIDE)):
        for lab, pat in rules:
            out.append(f"{name} & {tex(lab)} & \\texttt{{{tex(pat)}}} \\\\")
    out.append(f"Generic skills (excluded from technical measures) & -- & \\texttt{{{tex(sa.SOFT.pattern)}}} \\\\")
    return "\n".join(out)


def skills_audit():
    p = ROOT / "data/national/2026-10-03/validation/skills_audit.csv"
    if not p.exists():
        return "The audit file was not available when this supplement was built."
    a = pd.read_csv(p)
    yes = lambda c: a[c].astype(str).str.lower().eq("true")
    t, e = yes("names_ise_degree_text"), yes("names_ise_degree_extracted")
    return (f"An independent frontier-model auditor checked 60 randomly drawn national extractions against the posting text: "
            f"{a.skills_supported.sum() / a.skills_extracted.sum():.1%} of {a.skills_extracted.sum():,} extracted skills were supported by the text; "
            f"{a.ka_correct.sum() / a.ka_judged.sum():.1%} of supported skills were mapped to a defensible knowledge area; "
            f"{a.tools_supported.sum() / max(a.tools_extracted.sum(), 1):.1%} of {a.tools_extracted.sum()} extracted tools were supported; "
            f"degree fields matched the text in {yes('degrees_correct').mean():.0%} of postings and minimum experience in {yes('years_correct').mean():.0%}. "
            f"An ISE degree was named in the text of {int(t.sum())} postings and in the extraction of {int(e.sum())} "
            f"(both: {int((t & e).sum())}); degrees are therefore counted only when named in the posting text, and "
            f"postings with under 200 characters of text are excluded.").replace("%", r"\%")


MODELS = [("OLMo-3 7B Instruct", "olmo-3:7b-instruct", "7", "dense", "Apache-2.0"),
          ("Llama-3.1 8B", "llama3.1:8b", "8", "dense", "Llama 3.1 Community"),
          ("Qwen3.5 9B", "qwen3.5:9b", "9", "dense", "Apache-2.0"),
          ("Gemma-4 12B", "gemma4:12b", "12", "dense", "Gemma"),
          ("Phi-4 14B", "phi4:14b", "14.7", "dense", "MIT"),
          ("gpt-oss 20B", "gpt-oss:20b", "21 (3.6 active)", "MoE", "Apache-2.0"),
          ("Mistral-Small-3.2 24B", "mistral-small3.2:24b", "24", "dense", "Apache-2.0"),
          ("Qwen3.6 27B", "qwen3.6:27b", "27", "dense", "Apache-2.0"),
          ("Gemma-4 31B", "gemma4:31b", "31", "dense", "Gemma"),
          ("OLMo-3.1 32B Instruct", "olmo-3.1:32b-instruct", "32", "dense", "Apache-2.0"),
          ("Qwen3.6 35B-A3B", "qwen3.6:35b-a3b", "35 (3 active)", "MoE", "Apache-2.0"),
          ("Llama-3.3 70B", "llama3.3:70b", "70", "dense", "Llama 3.3 Community"),
          ("gpt-oss 120B", "gpt-oss:120b", "117 (5.1 active)", "MoE", "Apache-2.0")]


def main():
    sys.path.insert(0, str(ROOT / "agentic_pipeline"))
    from skills_extract import SYSTEM as SKILLS_PROMPT
    sel, price = conformal_tables()
    models = "\n".join(f"{a} & \\texttt{{{tex(b)}}} & {c} & {d} \\\\" for a, b, c, d, _ in MODELS)
    doc = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{booktabs,longtable,array}}
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\title{{Supplementary Material\\[4pt]\large The Invisible Engineer: An Open-Weight Agentic AI Framework for Measuring Hidden Demand for Industrial and Systems Engineers in Health Systems}}
\date{{}}
\begin{{document}}
\maketitle

\section*{{S1. Codebook decision rules}}
Relevance is judged by the duties, not the title: a posting is \emph{{relevant}} if its core duties apply ISE methods
(process, performance, or quality improvement; operations, capacity, or flow analysis; scheduling and staffing analysis;
optimization and simulation; analytics and decision support; quality measurement; supply chain and procurement systems;
project or program management of operational change; health-IT and clinical systems analysis; workforce and productivity
analysis; strategic planning analysis; management engineering) to health-system operations or decisions; \emph{{borderline}}
if such methods are present but secondary; otherwise \emph{{not relevant}}. The following rules, derived from a 100-posting pilot,
resolve recurring ambiguities.
\begin{{longtable}}{{p{{0.6cm}}p{{7.2cm}}p{{7.2cm}}}}
\caption{{Codebook decision rules R1--R10 (given to the frontier-model annotators; the open-weight models received the condensed core rule in S5).}}\label{{tab:s1}}\\ \toprule
Rule & Situation & Label \\ \midrule
{codebook_rules()}
\bottomrule\end{{longtable}}

\section*{{S2. Discovery outcome for 108 U.S. health systems}}
Each system was given only its homepage. ``agent'': verified job list reached by the Navigator; ``rescue pass'': platform
fingerprinted from the agent's navigation trace; $^\dagger$not reached at discovery but reached by the homepage retry of the
national crawl; postings: unique postings enumerated on 3 October 2026 (rows with zero postings returned none).
{{\small
\begin{{longtable}}{{p{{4.6cm}}llllr}}
\caption{{Discovery outcome and postings enumerated (3 October 2026) for 108 U.S. health systems.}}\label{{tab:s2}}\\ \toprule
Health system & Region & Type & Outcome & Platform & Postings \\ \midrule\endhead
{discovery_table()}
\bottomrule\end{{longtable}}}}

\section*{{S3. SPC simulation results}}
Probability of detection within three months of failure onset (mean detection delay in months, counted from onset) and
in-control false alarms per site-year. Calibrated on the 66 systems with full-scale enumerations (at least 50 postings);
400 replicates per system and scenario; Phase I = 6 months; CUSUM, EWMA, and composite limits calibrated to a common
budget of 0.05 false alarms per site-year.
\begin{{longtable}}{{llrccc}}
\caption{{SPC simulation: detection within three months of onset (mean delay, months) and false alarms per site-year.}}\label{{tab:s3}}\\ \toprule
CV & Detector & False alarms/site-yr & Collapse & $-50\%$ & $-25\%$ \\ \midrule
{spc_table()}
\bottomrule\end{{longtable}}

\section*{{S4. Open-weight models}}
All models were served locally with Ollama (v0.35.0) using 4-bit quantized weights; exact model digests are logged with
every prediction in the released data.
\begin{{longtable}}{{llll}}
\caption{{Open-weight models used in the study.}}\label{{tab:s4}}\\ \toprule
Model & Tag & Parameters (B) & Architecture \\ \midrule
{models}
\bottomrule\end{{longtable}}

\section*{{S5. Relevance classifier prompt}}
The system prompt below was used for every classification call; the user message contains the employer, title, and the
first 6{{,}}000 characters of the description. Outputs were constrained to a JSON schema with fields \texttt{{rationale}},
\texttt{{ie\_relevance}}, \texttt{{role\_category}}, \texttt{{ie\_explicit}}, \texttt{{entry\_level}}.
\begin{{quote}}\small
{tex(SYSTEM_PROMPT).replace(chr(10), ' ')}
\end{{quote}}
Note: this condensed prompt encodes the codebook's core relevance rule but not decision rules R1--R10 (Table S1), which
were written after the pilot and given only to the frontier-model annotators of the external validation.

\section*{{S6. National two-phase design}}
Phase-1 cells (title stratum $\times$ Gemma-4-12B label $\times$ second-opinion outcome), their size in the phase-1 sample,
the number of postings they represent (sum of sampling weights), and the phase-2 postings labeled by the frontier-model
reference (relevant, with the exact Clopper--Pearson interval for the cell's relevance rate; relevant or borderline). Phase 2 was drawn within stratum $\times$ Gemma-label cells; the
second-opinion outcome is a post-stratifier. ``No answer'': the second-stage model returned no parsable label.
\setcounter{{table}}{{5}}
{{\footnotesize
\begin{{longtable}}{{lllrrrrcr}}
\caption{{National phase-1 cells and phase-2 reference labels.}}\label{{tab:s6}}\\ \toprule
Stratum & Gemma label & Second stage & Phase 1 & Represented & Phase 2 & Relevant & Exact 95\% CI & Rel.\ or bord. \\ \midrule
{phase2_table()}
\bottomrule\end{{longtable}}}}

\section*{{S7. Recall-guaranteed screening (conformal risk control)}}
Data-driven protocol: model set selected among all sets of up to three non-panel configurations on one third of the
evaluation sample, threshold calibrated on a second third, performance measured on the last third (200 random splits).
Total compute adds the second-stage cost (Qwen3.5-9B with reasoning) for every forwarded posting.
\renewcommand{{\thetable}}{{S7\alph{{table}}}}\setcounter{{table}}{{0}}
\begin{{longtable}}{{rrrrrrr}}
\caption{{Conformal risk control with data-driven score selection (means over 200 splits).}}\label{{tab:s7a}}\\ \toprule
$\alpha$ & Miss rate & Share of splits $\le\alpha$ & Wtd.\ recall & Wtd.\ precision & Forwarded & TFLOPs \\ \midrule
{sel}
\bottomrule\end{{longtable}}
Fixed-score protocol: the score is fixed in advance; CRC is calibrated on $n$ randomly drawn relevant postings and tested on
all others (300 draws per row). The guarantee bounds the \emph{{expected}} miss rate; individual draws can exceed $\alpha$.
{{\small
\begin{{longtable}}{{p{{5.2cm}}rrrrrrr}}
\caption{{Price of the recall guarantee for fixed screening scores.}}\label{{tab:s7b}}\\ \toprule
Score & TFLOPs & $\alpha$ & $n$ & Miss rate & Draws $\le\alpha$ & Forwarded & 90th pct. \\ \midrule\endhead
{price}
\bottomrule\end{{longtable}}}}

\section*{{S8. Skills extraction}}
Prompt (Qwen3.6-27B, temperature 0, JSON schema with fields skills [skill, knowledge area, required], tools, methods,
degree fields, minimum years of experience):
\begin{{quote}}\small
{tex(SKILLS_PROMPT)}
\end{{quote}}
\textbf{{Audit.}} {skills_audit()}

\textbf{{Weighting and contrast set.}} National skill shares use cascade-confirmed postings with at least 200 characters
of description, weighted by the sampling weight times the frontier-model relevance rate of the posting's phase-1 cell
(Table S6). The contrast set is a simple random sample (seed 3) of 150 stratum-N postings (titles without a clinical-role
term) with at least 200 characters of description that Gemma-4-12B labeled not relevant; it spans 44 systems and includes
some clinical and trades roles. Generic skills matching the last pattern in Table S8 are excluded from the technical measures;
technical knowledge areas are the 13 Body-of-Knowledge areas other than engineering management.

\textbf{{Normalization rules.}} Free-text tools, methods, and degree fields were mapped to canonical labels by the first
matching case-insensitive regular expression below (unmatched items count as ``other'').
\renewcommand{{\thetable}}{{S\arabic{{table}}}}\setcounter{{table}}{{7}}
{{\footnotesize
\begin{{longtable}}{{p{{2.6cm}}p{{4.4cm}}p{{8.2cm}}}}
\caption{{Normalization rules for the skills analysis.}}\label{{tab:s8}}\\ \toprule
Field & Canonical label & Pattern \\ \midrule\endhead
{skills_rules()}
\bottomrule\end{{longtable}}}}
\end{{document}}
"""
    OUT.write_text(doc)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
