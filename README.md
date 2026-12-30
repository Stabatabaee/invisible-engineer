# The Invisible Engineer: code and results

This repository holds the code, prompts, codebook and aggregated results for the paper *The Invisible Engineer: Measuring Hidden Industrial and Systems Engineering Demand in U.S. Health Systems with Agentic AI*.

The study measures demand for industrial and systems engineering (ISE) expertise in U.S. health systems. Many relevant roles are posted under titles that keyword search does not recognize. The framework has two stages and three agents:

- **Stage 1, data acquisition.** A **Navigator** agent finds each health system's career site and lists every posting. A **Verifier** agent checks that the records are genuine postings from the intended employer. A deterministic **Extractor** retrieves the full descriptions.
- **Stage 2, semantic measurement.** A **Classifier** agent judges ISE relevance from each posting's duties. A deterministic **Curator** keeps the record of postings over time.

Around the framework, the analysis corrects for model error with two-phase estimation. It also maps competencies to the IISE Body of Knowledge (ISEBoK). Finally, it adds deployment controls: cost-constrained model selection, conformal recall control, and statistical process control (SPC) monitoring.

All language models are open-weight and served locally through [Ollama](https://ollama.com). No commercial API is needed to run the pipeline.

## Repository layout

| Path | Contents |
|---|---|
| `agentic_pipeline/ise_agents/` | Framework components: `navigator.py`, `verifier.py`, `adapters.py` (Workday, Phenom, m-cloud, sitemap), `classifier.py`, `curator.py`, `compliance.py` (robots.txt, rate limits), `monitor.py`, `llm.py` (local model client with call logging) |
| `agentic_pipeline/` | Run scripts: discovery, enumeration, description retrieval, classification, large-system classification, skills extraction, the monthly run. See `DESIGN.md`. |
| `agentic_pipeline/config/` | Site lists (`sites_pilot.yaml`, `sites_us100.yaml`), the seed list of 108 health systems, and the Navigator's learned navigation recipes |
| `titlescan/titlescan.py` | TitleScan, the keyword-based title baseline |
| `codebook/codebook.md` | Relevance codebook, including decision rules R1–R10 |
| `analysis/` | Sampling, reference labels, evaluation, two-phase estimation, influence diagnostics, cascade optimization, conformal screening, SPC simulation, skills analysis, figures and supplement tables |
| `analysis/results/` | Aggregated result files behind the paper's tables and figures |
| `docs/crawler_info.html` | Public information page for the crawler's user agent |
| `data/` | Where runs write snapshots. No posting data is included (see `data/README.md`). |

## Where each part of the paper comes from

| Paper section | Code |
|---|---|
| 3.2 TitleScan baseline and audit | `titlescan/titlescan.py`, `analysis/baseline_descriptives.py` |
| 3.3 Framework architecture, collection pathways | `agentic_pipeline/ise_agents/`, `agentic_pipeline/enumerate_sites.py`, `agentic_pipeline/fetch_descriptions.py` |
| 3.5.1 Regional sampling design | `analysis/gold_standard_sample.py` |
| 3.5.2 Reference standard and validation | `analysis/silver_standard.py` (five-model panel), `analysis/external_validation.py` (frontier-model reference) |
| 3.5.3 Classification approaches | `agentic_pipeline/classify_postings.py`, `analysis/baselines.py` (TitleScan+, DescriptionScan, EmbedClass) |
| 3.6.1 Two-phase large-system estimation | `agentic_pipeline/national_classify.py`, `analysis/national_phase2_sample.py`, `analysis/national_estimates.py` |
| 3.6.1, 4.2.2 Influence and weight diagnostics (Kish effective sample size, leave-one-out) | `analysis/weight_diagnostics.py` |
| 3.6.2 Competency and degree analysis | `agentic_pipeline/skills_extract.py`, `analysis/skills_analysis.py` |
| 3.7.1 Cost-constrained model selection | `analysis/cascade_optimization.py` |
| 3.7.2 Conformal recall control | `analysis/conformal_screening.py` |
| 3.7.3 SPC for silent collection failures | `analysis/spc_simulation.py`, `agentic_pipeline/ise_agents/monitor.py` |
| 4.1–4.2 Reference reliability, hidden demand, classification performance | `analysis/evaluate.py` |
| 4.4.3 Discovery from homepages, completeness audit | `agentic_pipeline/discover_sites.py`, `agentic_pipeline/rescue_sites.py`, `analysis/extraction_audit.py` |
| 4.4.4 End-to-end pilot run | `agentic_pipeline/run_monthly.py` |
| Figures and supplementary tables | `analysis/make_figures.py`, `analysis/make_supplement.py` |

The code uses some internal labels: A1 is AgentFull, B0 is TitleScan, B0+ is TitleScan+, B0d is DescriptionScan and EMB is EmbedClass. "Silver" refers to the five-model consensus reference. The folder name `gold_standard` is historical: it holds the stratified evaluation sample, and all reference labels in the study are model-generated.

## Setup

Requirements:
- Python 3.12
- Ollama 0.35 or later
- A GPU large enough for the models used (the study used three 48-GB GPUs)

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium

# models used by the deployed configuration (see the paper's Table 6 and Supplement S4 for the full list)
ollama pull qwen3.6:35b-a3b    # Navigator, Verifier, AgentFull
ollama pull gemma4:12b         # AgentCascade, first stage
ollama pull qwen3.5:9b         # AgentCascade, second stage (reasoning enabled)
```

`agentic_pipeline/ollama_servers.sh` starts one Ollama server per GPU on the ports the scripts expect. The `OLLAMA_URL` environment variable overrides the default server.

## Typical workflow

Run these from the repository root:

```bash
.venv/bin/python agentic_pipeline/enumerate_sites.py --sites agentic_pipeline/config/sites_pilot.yaml   # 1. list all postings
.venv/bin/python analysis/gold_standard_sample.py --snapshot <date>                                     # 2. stratified sample
.venv/bin/python agentic_pipeline/fetch_descriptions.py data/gold_standard/<date>/sample_full.jsonl     # 3. full descriptions
.venv/bin/python agentic_pipeline/classify_postings.py data/gold_standard/<date>/sample_full.jsonl \
      --model qwen3.6:35b-a3b --mode full                                                              # 4. classify (per model and mode)
.venv/bin/python analysis/silver_standard.py --snapshot <date>                                          # 5. five-model reference
.venv/bin/python analysis/evaluate.py --snapshot <date>                                                # 6. metrics and tests
```

`agentic_pipeline/run_monthly.py` runs the whole deployed pipeline once: enumeration, classification with AgentCascade, curation, and a TitleScan run alongside it.

## Classifier prompt

The relevance prompt is in `agentic_pipeline/ise_agents/classifier.py`. The prompt used in the study had one further context sentence, which is omitted here for anonymity. That sentence contains no labeling rule (see Supplement S5).

## Responsible collection

The crawler identifies itself as `ISE-HealthJobs-Research/0.1` and interprets robots.txt conservatively. It waits at least two seconds between requests to the same host, never logs in, and treats bot protection as a stop condition rather than trying to get around it. Sites that disallow crawling are excluded and recorded as unavailable. Anyone running the code is responsible for following each site's terms of use.

## Data

Posting text is not redistributed here. Postings can be re-collected with the code, subject to each site's terms. Model predictions and posting identifiers will be added with the paper's publication; see `data/README.md`.
