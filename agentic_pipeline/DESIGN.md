# Agentic pipeline (A1): design as implemented

**Inference:** open-weight models served locally by Ollama (installed in `~/.local/ollama`, models in `~/.ollama/models`) on 3× RTX 6000 Ada. API cost is $0. Calls use temperature 0, a fixed seed, and JSON-schema-constrained output. Each call is logged with the model digest, tokens, and latency (`ise_agents/llm.py`).

```
config/sites_*.yaml ──► enumerate_sites.py ─────────────► data/snapshots/<date>/postings.jsonl
                         │
                         ├─ Tier 1: deterministic ATS adapters  (ise_agents/adapters.py)
                         │    workday · phenom · cws_mcloud (2 API versions) · sitemap
                         │
                         └─ Tier 2: agentic Navigator           (ise_agents/navigator.py)
                              1. try the cached recipe (config/learned_adapters/) ──► Verifier
                              2. on failure: LLM learns a new recipe from a page summary
                                 (link groups, nav links, iframes, pagination controls)
                                 ──► execute ──► Verifier ──► retry with verifier feedback
                              3. still failing: restart from the employer HOMEPAGE (self-healing)
                         every request ─► Compliance (robots.txt, conservative; per-host delay)

fetch_descriptions.py ─► full text per posting (adapter-specific; page text fallback)
classify_postings.py  ─► Relevance Classifier (codebook-aligned JSON) per model × mode
analysis/evaluate.py  ─► kappa, weighted P/R/F1 + stratified bootstrap CIs, McNemar, H1 hidden share
```

## Agents
| Agent | Where | LLM? | Role |
|---|---|---|---|
| Navigator | `navigator.py` | yes (one-off per site change) | Finds the job list and pagination, and writes a reusable recipe |
| Extractor | `adapters.py`, `navigator._execute` | no | Executes adapters/recipes and builds the common `JobRecord` |
| Relevance Classifier | `classifier.py` | yes (per posting) | ISE relevance, role category, explicit-IE flag, entry-level flag, rationale |
| Verifier | `verifier.py` | yes (sample check) | Wrong employer, not-a-job, and volume-drop checks. Feeds back to the Navigator. |
| Curator | `curator.py` | no | Deduplicates against a persistent seen-store (union), writes the curated list and run report |

## Design principles
- **Deterministic first, agentic where needed.** The LLM's navigation cost is paid only when a site changes. Recipes are cached and re-verified on every run.
- **Fail loudly.** Each site run ends in one of: `ok`, `excluded_compliance`, `agent_failed`, or a verifier issue. A zero result never passes silently.
- **Compliance is non-negotiable.** The system respects robots.txt (conservatively), does not circumvent bot protection, and identifies itself with a research user agent.
- **Same `JobRecord` schema for every source.** This lets the baseline and the agentic system be compared posting by posting.
