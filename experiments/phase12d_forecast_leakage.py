"""Phase 12d — what the day-ahead forecast's own fitting does to the calibration scores.

The finite-sample coverage statement of Proposition~\\ref{prop:mondrian} ranks a
test score among calibration scores of a fixed score function. The score
function itself is separated: the stratification and the five face normalisers
read the design half and nothing else. The forecast that produces the residuals
those scores are computed from is fitted on the whole fit block, so the
calibration half's records are inside the sample its fitted terms were estimated
on, and an in-sample residual is smaller than the same hour's residual would be
under a forecast that had never seen it.

Two fitted terms carry that dependence: the hour-of-day churn offsets
alpha(hod) and the issue-day level slope beta. Both are estimated by least
squares on the fit block. This refits both with one trace day removed, recomputes
that day's residuals under the reduced fit, repeats over every fit-block day, and
calibrates the disturbance sets a second time on the resulting records. The
comparison is between two calibrations that differ only in whether the forecast
saw the day it is scoring.

The dew channel is untouched: its residuals come from an archived numerical
weather prediction run, so no term in it was estimated from these records at all.
The same dew draws are handed to both arms, so the heat channels are the only
thing that moves.

Outputs: results/phase12/forecast_leakage.json
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

import numpy as np

from build_jobaware_forecast import (D, DT, IDLE_FRAC, ISSUE_HOUR, P_HALL_KW,
                                     busy_series, load_workers, survival_fit)
from encore.tighten.mondrian import MondrianBoxes
from encore.utils.provenance import write_manifest

OUT = REPO / "results" / "phase12"
SEED = 0
EPS_SAFE, EPS_DEL = 0.05, 0.3
N_BLOCKS = 6
FACES = ("w_Q_hi", "E_hi", "w_D_hi", "w_Q_lo", "E_lo")


def churn_fit(churn_target, lev_of_bin, hod, mask):
    """Least squares alpha(hod) + beta * (level - level_mean) on the masked bins."""
    lev = lev_of_bin[mask]
    ct = churn_target[mask]
    lev_mean = float(lev.mean())
    lev_c = lev - lev_mean
    beta = float((lev_c * (ct - ct.mean())).sum() / (lev_c ** 2).sum())
    alpha = np.zeros(24)
    for h in range(24):
        m = mask & (hod == h)
        alpha[h] = float((churn_target[m]
                          - beta * (lev_of_bin[m] - lev_mean)).mean())
    return alpha, beta, lev_mean


def records_from(vectors, hods, dew):
    """The five-channel hourly record, in the order the calibrators read it."""
    return np.column_stack([
        vectors.max(axis=1),
        np.maximum(vectors, 0.0).sum(axis=1) * DT,
        dew,
        np.maximum(-vectors.min(axis=1), 0.0),
        np.maximum(-vectors, 0.0).sum(axis=1) * DT,
    ])


def boxes_of(feats, recs, eps):
    b = MondrianBoxes(feats, recs, eps=eps, n_blocks=N_BLOCKS, mode="maxscore",
                      split_seed=SEED)
    out = {}
    for blk in range(N_BLOCKS):
        hod = blk * (24 // N_BLOCKS)
        box = b.box(np.array([np.sin(2 * np.pi * hod / 24),
                              np.cos(2 * np.pi * hod / 24)]))
        out[blk] = [getattr(box, f) for f in FACES]
    return out


def main() -> None:
    df = load_workers()
    n_bins_raw = int(float(df["end"].max()) // DT)
    G_raw = busy_series(df, n_bins_raw)
    thr = 0.6 * np.quantile(G_raw, 0.99)
    ok_days = [d_ for d_ in range(int(n_bins_raw * DT // 86400))
               if np.median(G_raw[d_ * 288:(d_ + 1) * 288]) > thr]
    day_lo, day_hi = min(ok_days), max(ok_days)
    df = df.assign(start=df["start"] - day_lo * 86400,
                   end=df["end"] - day_lo * 86400)
    df = df[df["end"] > 0]
    n_days = day_hi - day_lo + 1
    n_bins = n_days * 288
    G = busy_series(df, n_bins)
    scale = np.quantile(G, 0.999)
    P_actual = P_HALL_KW * 1e3 * (IDLE_FRAC
                                  + (1 - IDLE_FRAC) * np.clip(G / scale, 0, 1.2))

    fit_days = (2 * n_days) // 3
    elapsed_bins = np.array([0, 1800, 3600, 3 * 3600, 6 * 3600, 12 * 3600,
                             24 * 3600, 48 * 3600, 1e12])
    horizons = np.arange(12, 37) * 3600.0
    S = survival_fit(df, fit_days * 86400, elapsed_bins, horizons)

    persistent = np.zeros(n_bins)
    for day in range(0, n_days - 1):
        t_issue = day * 86400 + ISSUE_HOUR * 3600
        run = df[(df["start"] <= t_issue) & (df["end"] > t_issue)]
        e = (t_issue - run["start"]).to_numpy()
        u = run["u"].to_numpy()
        b = np.clip(np.digitize(e, elapsed_bins) - 1, 0, len(elapsed_bins) - 2)
        day1 = (day + 1) * 86400
        for h in range(24):
            val = float((u * S[b, h]).sum())
            lo = (day1 + h * 3600) // DT
            persistent[int(lo):int(lo) + 12] = val
    P_persist = P_HALL_KW * 1e3 * (IDLE_FRAC + (1 - IDLE_FRAC)
                                   * np.clip(persistent / scale, 0, 1.2))

    t_s = np.arange(n_bins) * DT
    hod = (t_s // 3600) % 24
    day = t_s // 86400
    valid = day >= 1
    fit_mask = valid & (day < fit_days)

    level = np.zeros(n_days)
    for d_ in range(n_days):
        m = (t_s >= d_ * 86400) & (t_s < d_ * 86400 + ISSUE_HOUR * 3600)
        level[d_] = float(P_actual[m].mean())
    lev_of_bin = level[np.maximum(day - 1, 0)]
    churn_target = P_actual - P_persist

    alpha, beta, lev_mean = churn_fit(churn_target, lev_of_bin, hod, fit_mask)
    resid_in = P_actual - (P_persist + alpha[hod]
                           + beta * (lev_of_bin - lev_mean))

    # the same residual, from a forecast refitted without the day it is scoring
    resid_lodo = resid_in.copy()
    for d_ in range(1, fit_days):
        reduced = fit_mask & (day != d_)
        a_d, b_d, lm_d = churn_fit(churn_target, lev_of_bin, hod, reduced)
        m = fit_mask & (day == d_)
        resid_lodo[m] = P_actual[m] - (P_persist[m] + a_d[hod[m]]
                                       + b_d * (lev_of_bin[m] - lm_d))

    # hourly vectors on the fit block, both arms on one index set
    vin, vlo, hods, days_ = [], [], [], []
    for hr in range(24, 24 * fit_days):
        sl = slice(hr * 12, hr * 12 + 12)
        if sl.stop <= n_bins:
            vin.append(resid_in[sl])
            vlo.append(resid_lodo[sl])
            hods.append(int(hod[sl.start]))
            days_.append(int(day[sl.start]))
    vin, vlo = np.array(vin), np.array(vlo)
    hods = np.array(hods)

    stored = np.load(D / "jobaware_residuals.npz", allow_pickle=True)
    ref = stored["vectors"][stored["block"] == "fit"]
    assert ref.shape == vin.shape, (ref.shape, vin.shape)
    assert np.allclose(ref, vin, atol=1e-6), \
        "the recomputed in-sample residual must be the archived one"

    rng = np.random.default_rng(SEED)
    dewpool = np.loadtxt(REPO / "data" / "weather" / "kiah_dew_forecast_2024.csv",
                         delimiter=",", skiprows=1, usecols=3)
    dew = rng.choice(dewpool, size=len(hods))          # one draw, shared by both arms

    feats = np.column_stack([np.sin(2 * np.pi * hods / 24),
                             np.cos(2 * np.pi * hods / 24)])
    rec_in = records_from(vin, hods, dew)
    rec_lo = records_from(vlo, hods, dew)

    out = {"fit_days": int(fit_days), "fit_hours": int(len(hods)),
           "n_blocks": N_BLOCKS, "faces": list(FACES),
           "leaked_terms": ["alpha_hod", "beta_level"],
           "resid_scale_ratio": {
               "peak": float(np.mean(vlo.max(axis=1))
                             / np.mean(vin.max(axis=1))),
               "std": float(vlo.std() / vin.std()),
               "q95_peak": float(np.quantile(vlo.max(axis=1), 0.95)
                                 / np.quantile(vin.max(axis=1), 0.95))}}

    worst = 1.0
    for name, eps in (("safety", EPS_SAFE), ("delivery", EPS_DEL)):
        bi, bl = boxes_of(feats, rec_in, eps), boxes_of(feats, rec_lo, eps)
        ratios = {}
        for blk in range(N_BLOCKS):
            r = []
            for j, f in enumerate(FACES):
                a, b = bi[blk][j], bl[blk][j]
                r.append(float(b / a) if np.isfinite(a) and a > 0 else 1.0)
            ratios[str(blk)] = r
            worst = max(worst, max(r))
        out[f"box_ratio_{name}"] = ratios
    out["worst_face_ratio"] = float(worst)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "forecast_leakage.json").write_text(json.dumps(out, indent=2),
                                               encoding="utf-8")
    write_manifest(OUT / "provenance_forecast_leakage.json", seed=SEED,
                   extra={"experiment": "phase12d_forecast_leakage",
                          "worst_face_ratio": out["worst_face_ratio"],
                          "resid_scale_ratio": out["resid_scale_ratio"]})
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
