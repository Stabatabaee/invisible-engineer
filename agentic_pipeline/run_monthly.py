"""
Monthly run of the agentic system (A1) and, side by side, the TitleScan
baseline (B0) for the longitudinal study (H3).

    .venv/bin/python agentic_pipeline/run_monthly.py [--sites config/sites_pilot.yaml] [--skip-b0]

Steps
  1. Enumerate all postings on every site          -> data/snapshots/<date>/
  2. Fetch descriptions + classify NEW postings     (cache: data/longitudinal/postings_cache.jsonl)
  3. Curator: new-postings list, Excel, run report       -> data/longitudinal/curated/<date>/
  4. B0 shadow run: TitleScan (titlescan/titlescan.py) minus robots-disallowed sites
     (b0_shadow.py), executed in data/longitudinal/b0/
  5. Append per-site outcomes of both systems       -> data/longitudinal/site_runs.csv
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Monthly agent work runs on the GPU-1 "agent" server (same model for Navigator and
# classifier, so no model swapping with the evaluation sweep on the other GPUs).
os.environ.setdefault("OLLAMA_URL", "http://127.0.0.1:11437")
sys.path.insert(0, str(HERE))
from ise_agents.classifier import RelevanceClassifier  # noqa: E402
from ise_agents.curator import Curator, posting_key  # noqa: E402
from ise_agents.llm import OLLAMA_URL, LocalLLM  # noqa: E402
from ise_agents.monitor import site_alarm  # noqa: E402

LONG = ROOT / "data" / "longitudinal"
CACHE = LONG / "postings_cache.jsonl"
PY = str(ROOT / ".venv" / "bin" / "python")
# Deployment classifier for the monthly run. The paper's pre-specified primary system (A1)
# is qwen3.6:35b-a3b; on the 2026-10-02 evaluation gemma4:12b agreed best with the model-
# consensus reference among non-panel models (F1 0.80-0.85 across 10 random half-splits),
# so the monthly run uses it. Changing this re-labels cached postings automatically.
PROD_MODEL = "gemma4:12b"
# Second opinion, only on postings PROD_MODEL calls relevant (~5%): a posting goes on the
# curated list only if both agree. On the 2026-10-02 sample this moved precision 0.72 -> 0.81 at
# recall 0.97 -> 0.90 (F1 0.82 -> 0.85) against the model-consensus reference.
VERIFY_MODEL, VERIFY_THINK = "qwen3.5:9b", True


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def ensure_ollama():
    try:
        requests.get(f"{OLLAMA_URL}/api/version", timeout=5)
        return
    except Exception:
        pass
    log("starting GPU-pinned Ollama servers")
    subprocess.run([str(HERE / "ollama_servers.sh"), "agent"], check=True)
    for _ in range(60):
        try:
            requests.get(f"{OLLAMA_URL}/api/version", timeout=5)
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError("Ollama did not start")


def load_cache() -> dict:
    cache = {}
    if CACHE.exists():
        for line in open(CACHE, encoding="utf-8"):
            r = json.loads(line)
            cache[r["key"]] = r
    return cache


def seed_cache_from_gold(cache: dict):
    """Reuse descriptions and A1 predictions already computed for the gold sample."""
    gdir = ROOT / "data" / "gold_standard" / "2026-10-02"
    pred_path = gdir / "predictions" / f"{PROD_MODEL.replace(':', '_')}__full.jsonl"
    if cache or not pred_path.exists():
        return
    preds = {json.loads(l)["posting_id"]: json.loads(l) for l in open(pred_path)}
    added = 0
    with open(CACHE, "a", encoding="utf-8") as f:
        for line in open(gdir / "sample_full.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["posting_id"] in preds and len(r.get("description") or "") >= 200:
                rec = {**r, "key": posting_key(r), "model": PROD_MODEL, **{k: preds[r["posting_id"]].get(k) for k in
                       ("ie_relevance", "role_category", "ie_explicit", "entry_level", "rationale")}}
                cache[rec["key"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                added += 1
    log(f"seeded cache with {added} postings from the gold sample")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=str(HERE / "config" / "sites_pilot.yaml"))
    ap.add_argument("--skip-b0", action="store_true")
    ap.add_argument("--test-dir", help="end-to-end test: write ALL state under this directory")
    ap.add_argument("--reuse-today", action="store_true",
                    help="re-curate without re-crawling: reuse the snapshot and B0 output of --date")
    ap.add_argument("--date", help="run date YYYY-MM-DD for --reuse-today (default: today)")
    args = ap.parse_args()
    global LONG, CACHE
    snap_root = ROOT / "data" / "snapshots"
    if args.test_dir:
        LONG = Path(args.test_dir) / "longitudinal"
        CACHE = LONG / "postings_cache.jsonl"
        snap_root = Path(args.test_dir) / "snapshots"
    today = date.fromisoformat(args.date) if args.date else date.today()
    if args.date and not args.reuse_today:
        raise SystemExit("--date is only for re-curating an existing run (--reuse-today)")
    LONG.mkdir(parents=True, exist_ok=True)
    ensure_ollama()

    # 4 (started first, runs in parallel): B0 shadow run of the production script
    b0 = None
    if not args.skip_b0 and not args.reuse_today:
        b0_dir = LONG / "b0"
        b0_dir.mkdir(exist_ok=True)
        log("starting B0 shadow run")
        b0 = subprocess.Popen([PY, str(HERE / "b0_shadow.py")], cwd=b0_dir,
                              stdout=open(b0_dir / f"b0_{today:%Y_%m_%d}.log", "w"), stderr=subprocess.STDOUT)

    # 1. enumerate
    snap = snap_root / today.isoformat()
    if args.reuse_today:
        if not (snap / "postings.jsonl").exists():
            raise SystemExit(f"no snapshot for {today} to reuse")
        log(f"reusing the {today} snapshot (no re-crawl)")
    else:
        log("enumerating sites")
        subprocess.run([PY, str(HERE / "enumerate_sites.py"), "--sites", args.sites, "--out-root", str(snap_root)],
                       check=True)
    posts = pd.DataFrame([json.loads(l) for l in open(snap / "postings.jsonl", encoding="utf-8")])
    posts = posts.drop_duplicates("url")
    posts["key"] = [posting_key(r) for r in posts.to_dict("records")]
    posts = posts.drop_duplicates("key")
    status = pd.read_csv(snap / "site_status.csv")

    # 2. describe + classify only postings not seen in earlier months
    cache = load_cache()
    if not args.test_dir:
        seed_cache_from_gold(cache)
    new = posts[~posts.key.isin(cache)].copy()
    stale = [cache[k] for k in posts.key if k in cache and cache[k].get("model") != PROD_MODEL]
    log(f"{len(posts)} postings open, {len(new)} not in cache, {len(stale)} cached with another model")
    rows = []
    if len(new):
        work = snap / "new_postings.jsonl"
        new["posting_id"] = [hashlib.sha1(k.encode()).hexdigest()[:12] for k in new.key]
        if work.exists():  # resume: keep descriptions fetched by an interrupted run today
            prev = {r["key"]: r for r in map(json.loads, open(work, encoding="utf-8")) if r.get("description")}
            for c in ("description", "desc_status"):
                if c not in new:
                    new[c] = None
                new[c] = [prev[k][c] if k in prev and prev[k].get(c) else v for k, v in zip(new.key, new[c])]
        new.to_json(work, orient="records", lines=True, force_ascii=False)
        subprocess.run([PY, str(HERE / "fetch_descriptions.py"), str(work), "--sites", args.sites], check=True)
        rows = [json.loads(l) for l in open(work, encoding="utf-8")]
    rows += stale  # re-label from the cached description; no re-fetch
    if rows:
        clf = RelevanceClassifier(LocalLLM(PROD_MODEL, log_path=snap / "classifier_llm_calls.jsonl", num_ctx=8192),
                                  think=False)
        t0 = time.time()
        with open(CACHE, "a", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                try:
                    out = clf.classify(r["title"], r["hospital"], r.get("description"),
                                       tag=r.get("posting_id") or r["key"][:60])
                except Exception as e:  # one bad call must not kill the monthly run
                    log(f"classification failed for {r['key'][:80]}: {type(e).__name__}")
                    continue  # stays unclassified; retried next run
                rec = {**r, **{k: out.get(k) for k in ("ie_relevance", "role_category", "ie_explicit",
                                                       "entry_level", "rationale")},
                       "model": PROD_MODEL, "classified": today.isoformat()}
                cache[rec["key"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if (i + 1) % 250 == 0:
                    log(f"classified {i + 1}/{len(rows)} ({(time.time() - t0) / (i + 1):.2f}s each)")
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": PROD_MODEL, "keep_alive": 0}, timeout=60)

    # 2b. second opinion on the postings the production model calls relevant
    todo = [r for r in cache.values() if r["key"] in set(posts.key) and r.get("ie_relevance") == "relevant"
            and r.get("verify_model") != VERIFY_MODEL]
    if todo:
        log(f"second opinion ({VERIFY_MODEL}) on {len(todo)} relevant postings")
        ver = RelevanceClassifier(LocalLLM(VERIFY_MODEL, log_path=snap / "verify_llm_calls.jsonl", num_ctx=16384),
                                  think=VERIFY_THINK)
        with open(CACHE, "a", encoding="utf-8") as f:
            for r in todo:
                try:
                    out = ver.classify(r["title"], r["hospital"], r.get("description"), tag="verify:" + r["key"][:60])
                except Exception as e:
                    log(f"verification failed for {r['key'][:80]}: {type(e).__name__}")
                    continue
                r = {**r, "verify_model": VERIFY_MODEL, "verify_relevance": out.get("ie_relevance")}
                cache[r["key"]] = r
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": VERIFY_MODEL, "keep_alive": 0}, timeout=60)

    # 3. curate
    keep_cols = ["title", "ie_relevance", "role_category", "ie_explicit", "entry_level", "rationale",
                 "verify_relevance"]
    cached = pd.DataFrame(cache.values()).reindex(columns=["key"] + keep_cols).rename(columns={"title": "title_fetched"})
    labeled = posts.merge(cached, on="key", how="left")
    # the job page's own title (fetched with the description) beats a sitemap URL slug
    labeled["title"] = labeled.title_fetched.fillna(labeled.title)
    # list = both models agree; a relevant posting not yet verified (e.g. a failed call) is kept
    disagree = labeled.ie_relevance.eq("relevant") & labeled.verify_relevance.notna() & \
        labeled.verify_relevance.ne("relevant")
    labeled.loc[disagree, "ie_relevance"] = "relevant_unconfirmed"
    report = Curator(LONG / "store").curate(labeled, today, LONG / "curated" / today.isoformat(), status)
    log(f"curated: {report['relevant_open']} ISE-relevant open, {report['relevant_new']} new "
        f"-> {report['new_postings_list']}")

    # 4/5. wait for B0, then log both systems per site
    b0_counts = {}
    b0_file = LONG / "b0" / "outputs" / f"hospital_jobs_ALL_{today:%Y_%m_%d}.xlsx"
    if b0 is not None or (args.reuse_today and b0_file.exists()):
        if b0 is not None:
            b0.wait()
        f = b0_file
        if f.exists():
            b0_counts = pd.read_excel(f).hospital.value_counts().to_dict()
        log(f"B0 finished: {sum(b0_counts.values())} jobs")
    b0_names = {"Holy Name Medical Center": "Holy Name", "NYU Langone": "NYU Langone Health"}
    runs = status.assign(run_date=today.isoformat(),
                         a1_relevant=status.hospital.map(report["by_hospital"]).fillna(0).astype(int),
                         b0_jobs=status.hospital.map(lambda h: b0_counts.get(h, b0_counts.get(b0_names.get(h, h), 0)))
                         if b0_counts else None)
    sr = LONG / "site_runs.csv"
    # composite SPC monitor (RATIO + EWMA) against each site's earlier months
    hist = pd.read_csv(sr) if sr.exists() else pd.DataFrame(columns=["hospital", "run_date", "n_postings"])
    hist = hist[hist.run_date < today.isoformat()]
    alarms = [site_alarm(hist.loc[hist.hospital == h, "n_postings"].astype(float).tolist(), float(n))
              for h, n in zip(runs.hospital, runs.n_postings)]
    runs["spc_alarm"] = [a["alarm"] for a in alarms]
    runs["spc_detail"] = [json.dumps(a) for a in alarms]
    flagged = runs[runs.spc_alarm & runs.status.ne("excluded_compliance")]
    if len(flagged):
        log(f"SPC ALARM at {len(flagged)} site(s): {', '.join(flagged.hospital)}")
    runs.to_csv(sr, mode="a", header=not sr.exists(), index=False)
    log("done")


if __name__ == "__main__":
    main()
