"""AE-format figure replots (owner directives 2026-07-01): single-column
Applied Energy sizes with readable fonts. Reads ONLY committed CSVs under
results/phase6 (no experiment reruns); outputs to paper_ae/figs/."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from encore.envelope.geometry import project_slice
from encore.envelope.reachability import EnvelopeSpec, build_lifted
from encore.plant.dynamics import steady_state
from encore.plant.params import load_params
from encore.plant.virtual_input import T_in_floor
from encore.utils.plotting import savefig, use_style

sys.path.insert(0, str(REPO / "experiments"))
import phase5_weeks as p5  # noqa: E402  (needs the src path above)

SRC = REPO / "results" / "phase6"
# Which construction to plot. Reading the un-suffixed files would plot whichever
# run last wrote them, so a figure could describe a different experiment from the
# table printed beside it. The suffix is the same one phase6 writes under.
SUFFIX = (("" if p5.CALIB == "knn" else f"_{p5.CALIB}")
          + ("_sel" if p5.GAMMA_SEL > 0 else ""))


def prov(stem: str) -> Path:
    """A provenance file of THIS construction, or a clear failure."""
    f = SRC / f"{stem}{SUFFIX}.json"
    if not f.exists():
        raise FileNotFoundError(
            f"{f.name} is missing: run the experiment under this construction "
            f"(calib={p5.CALIB}, gamma_sel={p5.GAMMA_SEL}) before replotting.")
    return f


def src(stem: str) -> Path:
    """A results file of THIS construction, or a clear failure."""
    f = SRC / f"{stem}{SUFFIX}.csv"
    if not f.exists():
        raise FileNotFoundError(
            f"{f.name} is missing: run the experiment under this construction "
            f"(calib={p5.CALIB}, gamma_sel={p5.GAMMA_SEL}) before replotting.")
    return f
# The figure directory of the manuscript being submitted. It was `paper_ae`, and
# the figures reaching `paper_apen/figs` were hand copies, which is how the
# submission came to carry figures older than the results they plot. Override
# with ENCORE_PAPER_DIR when replotting an earlier round.
OUT = REPO / os.environ.get("ENCORE_PAPER_DIR", "paper_apen") / "figs"


def fig_slices():
    """AE replot of the phase-2 deliverable-set slices (same LP projections,
    flat single-column geometry, readable fonts).

    NOTE (2026-07-01): output differs from the committed
    results/phase2/envelope_slices.pdf (150 kW region much smaller) -- the
    committed figure predates the post-phase2 envelope-code changes
    (D-046/047/048, 3-state upgrade 45f9830) and was never regenerated.
    OWNER DECISION PENDING on which geometry the paper should show; the AE
    draft keeps the committed PDF until resolved."""
    p = load_params()
    qs_kW = [25.0, 75.0, 150.0]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharex=True,
                             sharey=True)
    for ax, T_dew in zip(axes, (15.0, 22.0)):
        L = build_lifted(p, EnvelopeSpec(n_states=2, T_dew=T_dew, d_min=30.0))
        for i, qk in enumerate(qs_kW):
            v = project_slice(L, qk * 1e3)
            if v.shape[0] >= 3:
                v = v[ConvexHull(v).vertices]
                poly = plt.Polygon(v[:, ::-1], closed=True, fill=True,
                                   facecolor=f"C{i}", alpha=0.25,
                                   edgecolor=f"C{i}",
                                   label=f"q = {qk:.0f} kW")
                ax.add_patch(poly)
        x0n, _ = steady_state(p, 2, p.Q_IT_nom, p.T_in_nom)
        x0p, _ = steady_state(p, 2, p.Q_IT_nom, T_in_floor(p, T_dew))
        ax.plot(*x0n[::-1], "k*", ms=10, label="nominal state")
        ax.plot(*x0p[::-1], "kv", ms=7, label="pre-cooled state")
        ax.set_xlim(12, 58)
        ax.set_ylim(25, 92)
        ax.set_xlabel("loop temperature $T_w$ [°C]")
        ax.set_title(f"$T_{{dew}}$ = {T_dew:.0f} °C "
                     f"({'dry' if T_dew < 20 else 'humid'})", fontsize=10)
    axes[0].set_ylabel(r"junction temp.\ $T_j$ [°C]")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout(w_pad=1.0)
    savefig(fig, OUT / "envelope_slices")
    plt.close(fig)


def replot_F1():
    dfa = pd.read_csv(src("F1_kappa"))
    dfb = pd.read_csv(src("F1_dew"))
    # Same construction as the curves. Reading the untagged file here is how
    # the markers came to disagree with the text they illustrate.
    marks = json.loads(prov("provenance_F1").read_text(
        encoding="utf-8"))["pai_marks"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.7))
    ax1.plot(dfa.kappa, dfa.F_kW, color="0.55", lw=1.2, label="F")
    ax1.plot(dfa.kappa, dfa.Ft15_kW, color="C2", lw=1.2, marker="v", ms=3.5,
             label="F̃, d=15")
    ax1.plot(dfa.kappa, dfa.Ft30_kW, color="C0", lw=1.3, marker="o", ms=3.5,
             label="F̃, d=30")
    kc, Fc = marks["climatology"]
    kj, Fj = marks["job-aware"]
    ax1.plot([kc], [max(Fc, 1)], marker="X", ms=8, color="C3", ls="none",
             label=f"clim. fc. ({Fc:.0f})")
    ax1.plot([kj], [Fj], marker="*", ms=11, color="C1", ls="none",
             label=f"job-aware ({Fj:.0f})")
    ax1.annotate("", xy=(kj, Fj), xytext=(kc, max(Fc, 1)),
                 arrowprops=dict(arrowstyle="->", color="C1", lw=1.1, ls="--"))
    ax1.set_xlabel("volatility κ (× Borg-2019)")
    ax1.set_ylabel("certifiable offer [kW/MW IT]")
    ax1.set_title("(a) certification wall", fontsize=10)
    ax1.legend(fontsize=7, labelspacing=0.3, handlelength=1.5)
    ax2.plot(dfb.T_dew, dfb.F_kW, color="0.55", lw=1.2, label="F")
    ax2.plot(dfb.T_dew, dfb.Ft15_kW, color="C2", lw=1.2, marker="v", ms=3.5,
             label="F̃ cond., d=15")
    ax2.plot(dfb.T_dew, dfb.Ft30_kW, color="C0", lw=1.3, marker="o", ms=3.5,
             label="F̃ cond., d=30")
    ax2.plot(dfb.T_dew, dfb.Ft30_uniform_kW, color="C3", lw=1.2,
             label="F̃ ctx-free, d=30")
    ax2.set_xlabel("DA dew forecast [°C]")
    ax2.set_title("(b) weather coupling", fontsize=10)
    ax2.legend(fontsize=7, labelspacing=0.3, handlelength=1.5)
    fig.tight_layout(w_pad=1.0)
    savefig(fig, OUT / "F1_context")
    plt.close(fig)


def fig_weekly_mv():
    df = pd.read_csv(src("metrics_20seed_jobaware_eps03"))
    tab = df[df.controller.isin(["B2", "B3", "B4", "B6"])].groupby(
        ["week", "controller"])["market_value_usd"].mean().unstack()
    weeks = sorted(tab.index)
    x = np.arange(len(weeks))
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    for i, (c, color) in enumerate([("B2", "C3"), ("B3", "C1"), ("B4", "C0"),
                                    ("B6", "C4")]):
        ax.bar(x + (i - 1.5) * 0.2, tab[c].loc[weeks], width=0.2,
               color=color, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels([w.split("-")[1][:3] for w in weeks])
    ax.set_ylabel("market value [$/day/MW]")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(-2, 420)
    ax.axhline(0, color="0.4", lw=0.6)
    ax.legend(ncol=4)
    fig.tight_layout()
    savefig(fig, OUT / "weekly_mv")
    plt.close(fig)


def replot_portfolio():
    """Broken x-axis portfolio, B1-B8 (B7/B8 merged from mainline_b7b8.csv)."""
    df = pd.read_csv(src("metrics_20seed_jobaware_eps03"))
    tab = df.groupby(["week", "controller"]).agg(
        mv_mean=("market_value_usd", "mean"), mv_std=("market_value_usd", "std"),
        viol_max_K=("T_viol_K", "max")).reset_index()
    b78 = pd.read_csv(src("mainline_b7b8"))
    b78 = b78[b78.variant.isin(["single005", "ctxfree"])].copy()
    b78["controller"] = b78.variant.map({"single005": "B7", "ctxfree": "B8"})
    t78 = b78.groupby(["week", "controller"]).agg(
        mv_mean=("mv", "mean"), mv_std=("mv", "std"),
        viol_max_K=("viol_K", "max")).reset_index()
    tab = pd.concat([tab, t78], ignore_index=True)
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(6.4, 3.1), sharey=True,
                                   gridspec_kw={"width_ratios": [1, 2.4],
                                                "wspace": 0.06})
    colors = {"B1": "0.5", "B2": "C3", "B3": "C1", "B4": "C0", "B5": "C2",
              "B6": "C4", "B7": "C5", "B8": "C6"}
    names = {"B1": "B1 idle", "B2": "B2 det. envelope", "B3": "B3 scenario box",
             "B4": "B4 ENCORE", "B5": "B5 battery", "B6": "B6 curtailment",
             "B7": "B7 single-risk", "B8": "B8 context-free"}
    # participant = distinct marker SHAPE + color, so the eight series stay
    # distinguishable in grayscale (weeks are no longer marked individually;
    # they remain visible as the spread of points per participant).
    pmarkers = {"B1": "o", "B2": "s", "B3": "^", "B4": "D", "B5": "v",
                "B6": "P", "B7": "X", "B8": "*"}
    weeks_sorted = sorted(tab["week"].unique())
    for c, color in colors.items():
        first = True
        for wk in weeks_sorted:
            sub = tab[(tab.controller == c) & (tab.week == wk)]
            for ax in (axl, axr):
                ax.errorbar(sub["viol_max_K"], sub["mv_mean"], yerr=sub["mv_std"],
                            fmt=pmarkers[c], color=color, ms=4.5,
                            lw=0.9, capsize=1.6,
                            label=names[c] if (first and ax is axl) else None)
            first = False
    axl.set_xlim(-0.08, 0.35)
    axr.set_xlim(0.9, 11)
    axr.set_xscale("log")
    axl.spines.right.set_visible(False)
    axr.spines.left.set_visible(False)
    axr.tick_params(left=False)
    d = 0.5
    kw = dict(marker=[(-1, -d), (1, d)], markersize=7, linestyle="none",
              color="k", mec="k", mew=1, clip_on=False)
    axl.plot([1, 1], [0, 1], transform=axl.transAxes, **kw)
    axr.plot([0, 0], [0, 1], transform=axr.transAxes, **kw)
    axl.set_ylabel("market value [$/day/MW]")
    fig.supxlabel("max hotspot excursion [K] (axis broken)", fontsize=10,
                  y=0.05)
    handles, labels = axl.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7,
               columnspacing=0.8, handletextpad=0.4, frameon=True,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.subplots_adjust(bottom=0.17)
    savefig(fig, OUT / "F2_portfolio_jobaware_eps03")
    plt.close(fig)


def replot_F3():
    df = pd.read_csv(src("F3_cdeg"))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.1), sharex=True)
    for ax, (day, sub) in zip(axes, df.groupby("day")):
        ax.semilogx(sub.c_deg, sub.sum_q_kW, color="C0", lw=1.4, marker="o",
                    ms=4)
        ax.set_title(day.split(" ")[0], fontsize=10)
        ax.set_xlabel("$c_{deg}$ [\\$/K·h]")
    axes[0].set_ylabel("committed [kW/day]")
    fig.tight_layout(w_pad=1.0)
    savefig(fig, OUT / "F3_cdeg")
    plt.close(fig)


def fig_duration():
    """Certified offer against the product duration, at two hall dew points.

    Built through `make_calibrators`, so the sets are the ones the replay uses,
    and read at the dew point the hall holds as well as at a higher one, because
    the ordering between them is the point of the panel.
    """
    from encore.control.fallback import certified_max_q
    from encore.data.residuals import RealRecordPool
    from encore.envelope.reachability import EnvelopeSpec
    from encore.market.offering import ready_state_for
    from encore.tighten.provider import make_calibrators
    from encore.tighten.tube import build_tube_for, lqr_gain

    p = load_params()
    K = lqr_gain(p, 3, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    pool = RealRecordPool(p.Q_IT_nom, seed=20260610, role="fit", source=p5.SOURCE)
    feats, recs = pool.features_records()
    cb_d, cb_s = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                                  kind=p5.CALIB, k=80, k_cal=150,
                                  n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    f14 = RealRecordPool.hour_features(14)
    b, bs = cb_d.box(f14), cb_s.box(f14)
    durations = [10, 15, 20, 30, 45, 60]
    fig, ax = plt.subplots(figsize=(3.6, 1.9))
    for dew, color, lbl in ((p5.T_DEW_SET, "C0", f"hall setpoint ({p5.T_DEW_SET:.0f} °C)"),
                            (12.0, "C3", "12 °C")):
        F = []
        for d in durations:
            spec = EnvelopeSpec(n_states=3, T_dew=float(dew), d_min=float(d))
            x = ready_state_for(p, dew + bs.w_D, 3)
            tube = build_tube_for(p, 3, 12, bs, b, K=K)
            F.append(max(certified_max_q(p, spec, tube, x), 0) / 1e3)
        ax.plot(durations, F, color=color, lw=1.0, marker="o", ms=2.6, label=lbl)
        assert all(np.diff(F) <= 1e-6), f"offer not non-increasing in d at {dew} C"
    ax.set_xlabel("product duration d [min]", fontsize=7)
    ax.set_ylabel("certifiable offer\n[kW/MW IT]", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6)
    fig.tight_layout()
    savefig(fig, OUT / "duration_sweep")
    plt.close(fig)


def fig_day_trace():
    """Closed-loop anatomy of the scarcity day, under the reported construction.

    The offers come from phase 5's own offering path with the calibrated
    provider, and the day is simulated with the hall holding its dew-point
    setpoint, so the traces belong to the same experiment as the tables.
    """
    from encore.data.loaders import load_day_prices, load_day_weather
    from encore.data.residuals import RealRecordPool
    from encore.market.baseline import baseline_day
    from encore.market.dayrun import run_day
    from encore.market.portfolio import load_market_config
    from encore.tighten.provider import make_calibrators
    from encore.tighten.tube import lqr_gain
    from encore.utils.stats import stable_seed

    DATE = "2024-01-16"
    SEED = 20260610
    p = load_params()
    cfg = load_market_config()
    pr = cfg["product"]
    K = lqr_gain(p, p5.N_STATES, r_u=1.0 / (p5.R_GAIN_KW * 1e3) ** 2)
    pool_fit = RealRecordPool(p.Q_IT_nom, seed=SEED, role="fit", source=p5.SOURCE)
    feats, recs = pool_fit.features_records()
    cb, cb_s = make_calibrators(feats, recs, eps_del=p5.EPS, eps_safe=p5.EPS_SAFE,
                                kind=p5.CALIB, k=80, k_cal=150,
                                n_blocks=p5.N_BLOCKS, gamma_sel=p5.GAMMA_SEL)
    prices = load_day_prices(DATE)
    weather = load_day_weather(DATE)
    base = baseline_day(p, p5.T_WB)
    offers = p5.day_offers(p, cfg, cb,
                           RealRecordPool(p.Q_IT_nom, seed=SEED + 1, role="fit",
                                          source=p5.SOURCE),
                           prices, weather, K, eps=p5.EPS, cb_safe=cb_s)
    rng = np.random.default_rng(stable_seed(DATE, 0))
    pool_e = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", 0), role="eval",
                            source=p5.SOURCE)
    acts = rng.uniform(size=24) < pr["p_act"]
    w_day = np.array([pool_e.draw_hour(h)[0] for h in range(24)])
    dew = np.asarray(weather["dew_resid_hourly"], dtype=float)
    runs = {n: run_day(p, offers[k], acts, w_day, dew, K, controller=c,
                       dew_set=p5.T_DEW_SET)
            for n, k, c in (("B4", "B4", "mpc"), ("B2", "B2", "mpc"))}
    q4 = np.array([pl.q_W for pl in offers["B4"]])
    t5 = np.arange(288) / 12.0
    fig, axes = plt.subplots(3, 1, figsize=(3.6, 3.7), sharex=True)
    ax = axes[0]
    ax.step(range(24), prices["pi_cap_hourly"], where="post", color="0.3", lw=0.9)
    ax.set_ylabel("ECRS price\n[$/MWh]", fontsize=7)
    for h in range(24):
        if acts[h] and q4[h] > 0:
            for a in axes:
                a.axvspan(h, h + 1, color="C1", alpha=0.18, lw=0)
    ax = axes[1]
    Pb = float(np.atleast_1d(base["P_base_W"]).mean())
    ax.axhline(Pb / 1e3, color="0.5", ls=":", lw=0.9, label="baseline")
    ax.plot(t5, runs["B2"]["P_cool_W"] / 1e3, color="C3", lw=0.6, label="B2")
    ax.plot(t5, runs["B4"]["P_cool_W"] / 1e3, color="C0", lw=0.75, label="ENCORE")
    ax.set_ylabel("cooling power\n[kW]", fontsize=7)
    ax.legend(fontsize=5.6, ncol=3)
    ax = axes[2]
    ax.axhline(p.T_max, color="r", ls="--", lw=0.8)
    ax.plot(t5, runs["B2"]["T_j"], color="C3", lw=0.6, label="B2")
    ax.plot(t5, runs["B4"]["T_j"], color="C0", lw=0.75, label="ENCORE")
    ax.set_ylabel("$T_j$ [\u00b0C]", fontsize=7)
    ax.set_xlabel("hour of day", fontsize=7)
    ax.legend(fontsize=5.6, ncol=2)
    for a in axes:
        a.tick_params(labelsize=6.5)
    fig.tight_layout(h_pad=0.6)
    savefig(fig, OUT / "day_trace")
    plt.close(fig)


if __name__ == "__main__":
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_slices()
    replot_F1()
    fig_weekly_mv()
    replot_portfolio()
    replot_F3()
    fig_duration()
    fig_day_trace()
    print("AE figures written to", OUT)
