"""
Statistical process control for silent data-collection failures (quality-engineering
contribution). Simulation study calibrated on the observed site volumes.

Process   X_{s,t} = monthly number of postings enumerated at site s.
In control: X ~ NegBin(mean mu_s, coefficient of variation cv), mu_s = observed site
           volume in the 3 Oct 2026 national snapshot (84 systems); cv in {0.05, 0.10, 0.20}.
Phase I   6 in-control months estimate the mean and sd of log(1 + X) (as in practice).
Phase II  12 months; at month 4 a failure starts and persists:
             collapse : X -> ~0 (board decommissioned, error page)    [factor 0.0]
             major    : 50% of postings lost (pagination breaks)      [factor 0.5]
             partial  : 25% lost (a facet / sub-site missed)          [factor 0.75]
Detectors (one-sided, downward):
  ZERO     alert if X = 0
  RATIO    alert if X < 0.3 x Phase-I median (the Verifier's rule)
  CUSUM    lower CUSUM on standardized log counts, k = 0.5, h calibrated
  EWMA     lower EWMA (lambda = 0.3), limit L calibrated
  COMPOSITE  RATIO or EWMA (the monitor deployed in the pipeline)
CUSUM h / EWMA L are calibrated by simulation to the same in-control false-alarm rate
as the RATIO rule (0.05 false alarms per site-year), measured over the same 12-month
window with Phase-I estimation error, so detectors are compared at equal false-alarm cost.
Metrics: false alarms per site-year; P(detect within 1 / 3 months); mean delay.

    .venv/bin/python analysis/spc_simulation.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "results" / "spc"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261005)
PHASE1, PHASE2, ONSET = 6, 12, 4
REPS = 400  # replicates per site and scenario


def site_means():
    p = ROOT / "data" / "snapshots_national" / "2026-10-03" / "postings.jsonl"
    d = pd.DataFrame([json.loads(l) for l in open(p, encoding="utf-8")]).drop_duplicates("url")
    d = d[d.hospital != "Emory Healthcare"]  # wrong-employer rescue, excluded post hoc
    n = d.groupby("hospital").size()
    return n[n >= 50].values.astype(float)  # full-scale sites only (partial lists excluded)


def negbin(mu, cv, size, rng):
    # variance = (cv*mu)^2 = mu + mu^2/r  ->  r = mu^2 / ((cv*mu)^2 - mu)  (fallback Poisson)
    var = (cv * mu) ** 2
    if var <= mu:
        return rng.poisson(mu, size)
    r = mu ** 2 / (var - mu)
    return rng.negative_binomial(r, r / (r + mu), size)


def detectors(x1, x2, h, L, k=0.5, lam=0.3, from_t=1, Lc=None):
    """First alarm month (1-based within Phase II) at or after month `from_t`, per detector."""
    z1 = np.log1p(x1); m, s = z1.mean(), max(z1.std(ddof=1), 0.05)
    med = np.median(x1)
    first = {"ZERO": None, "RATIO": None, "CUSUM": None, "EWMA": None, "COMPOSITE": None}
    c, e = 0.0, 0.0
    sig_e = s * np.sqrt(lam / (2 - lam))
    for t, x in enumerate(x2, start=1):
        z = (np.log1p(x) - m) / s
        c = max(0.0, c - z - k)
        e = lam * z + (1 - lam) * e
        checks = {"ZERO": x == 0, "RATIO": x < 0.3 * med, "CUSUM": c > h, "EWMA": e < -L * sig_e / s}
        checks["COMPOSITE"] = checks["RATIO"] or (e < -(Lc if Lc else L) * sig_e / s)  # deployed monitor
        for k_, hit in checks.items():
            if hit and first[k_] is None and t >= from_t:
                first[k_] = t
    return first


def calibrate(mus, cv, target_rate=0.05, reps=6):
    """Calibrate CUSUM h, EWMA L, and the composite's EWMA limit Lc so that EACH detector's
    in-control false-alarm rate per site-year (measured exactly as in the comparison: 12-month
    Phase II after a 6-month Phase I) is <= target_rate, the RATIO rule's observed rate.
    All detectors are thus compared at (approximately) equal false-alarm cost."""
    sims = [(negbin(mu, cv, PHASE1, RNG), negbin(mu, cv, PHASE2, RNG)) for mu in mus for _ in range(reps)]

    def rate(which, **kw):
        return np.mean([detectors(x1, x2, **kw)[which] is not None for x1, x2 in sims]) * 12 / PHASE2
    h = next((h for h in np.arange(2.0, 40.01, 0.25) if rate("CUSUM", h=h, L=99) <= target_rate), 40.0)
    L = next((L for L in np.arange(2.0, 12.01, 0.1) if rate("EWMA", h=99, L=L) <= target_rate), 12.0)
    Lc = next((L for L in np.arange(2.0, 15.01, 0.1) if rate("COMPOSITE", h=99, L=99, Lc=L) <= target_rate), 15.0)
    return float(h), float(L), float(Lc)


def main():
    mus = site_means()
    rows = []
    for cv in (0.05, 0.10, 0.20):
        h, L, Lc = calibrate(mus, cv)
        for scen, factor in (("in_control", 1.0), ("collapse", 0.0), ("major_50", 0.5), ("partial_25", 0.75)):
            res = {d: [] for d in ("ZERO", "RATIO", "CUSUM", "EWMA", "COMPOSITE")}
            for mu in mus:
                for _ in range(REPS):
                    x1 = negbin(mu, cv, PHASE1, RNG)
                    x2 = negbin(mu, cv, PHASE2, RNG).astype(float)
                    if factor < 1.0:
                        x2[ONSET - 1:] = (negbin(max(mu * factor, 0.01), cv, PHASE2 - ONSET + 1, RNG)
                                          if factor > 0 else 0)
                    f = detectors(x1, x2, h, L, from_t=1 if factor == 1.0 else ONSET, Lc=Lc)
                    for dname, t in f.items():
                        res[dname].append(t)
            for dname, ts in res.items():
                ts = np.array([np.nan if t is None else t for t in ts], dtype=float)
                if scen == "in_control":
                    rows.append({"cv": cv, "scenario": scen, "detector": dname, "h": h, "L": L, "Lc": Lc,
                                 "false_alarms_per_site_year": float(np.mean(~np.isnan(ts)) * 12 / PHASE2)})
                else:
                    early = ts - ONSET  # first alarm at/after onset (pre-onset alarms are in_control's cost)
                    rows.append({"cv": cv, "scenario": scen, "detector": dname, "h": h, "L": L, "Lc": Lc,
                                 "p_detect_1m": float(np.mean(early <= 0)),
                                 "p_detect_3m": float(np.mean(early <= 2)),
                                 "mean_delay_months": float(np.nanmean(early + 1)) if np.any(~np.isnan(early)) else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "spc_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
