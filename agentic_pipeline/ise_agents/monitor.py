"""
Composite SPC monitor for silent collection failures (see analysis/spc_simulation.py).

Per site, on the monthly enumerated counts:
  RATIO  alarm if this month < 0.3 x median of the history  (catches collapses at once)
  EWMA   lower EWMA on standardized log(1 + count), lambda = 0.3, limit L = 4.5
         (catches partial losses; calibrated in the simulation to ~0.05 false alarms
         per site-year at a 10% month-to-month coefficient of variation)
Needs at least 6 months of history (Phase I); until then only RATIO/zero checks apply.
"""
import numpy as np

LAMBDA, L_LIMIT, MIN_HISTORY = 0.3, 4.5, 6


def site_alarm(history: list[float], current: float) -> dict:
    out = {"ratio_alarm": False, "ewma_alarm": False, "ewma_ready": len(history) >= MIN_HISTORY}
    if history:
        out["ratio_alarm"] = bool(current < 0.3 * float(np.median(history)))
    if out["ewma_ready"]:
        z1 = np.log1p(np.array(history[:MIN_HISTORY], dtype=float))
        m, s = z1.mean(), max(z1.std(ddof=1), 0.05)
        e = 0.0
        for x in list(history[MIN_HISTORY:]) + [current]:
            e = LAMBDA * (np.log1p(x) - m) / s + (1 - LAMBDA) * e
        out["ewma_stat"] = float(e)
        out["ewma_alarm"] = bool(e < -L_LIMIT * np.sqrt(LAMBDA / (2 - LAMBDA)))
    out["alarm"] = bool(out["ratio_alarm"] or out["ewma_alarm"])
    return out
