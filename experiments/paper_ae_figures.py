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
    """Fig. 6 (revision r1): drawn at the 137 mm text width with every font
    >= 7 pt at final size, plus the AcmeTrace Seren 2023 marker of E9 (layout
    spec revision_apen_r1/out/figs/fig6a_spec_R1.out.md; render review R1:
    nested markers where curves coincide, dashed context-free line, legends in
    the shared headroom of one y range)."""
    dfa = pd.read_csv(src("F1_kappa"))
    dfb = pd.read_csv(src("F1_dew"))
    # Same construction as the curves. Reading the untagged file here is how
    # the markers came to disagree with the text they illustrate.
    marks = json.loads(prov("provenance_F1").read_text(
        encoding="utf-8"))["pai_marks"]
    fs_leg = fs_tick = 7.5             # two font sizes in all (figure_lint)
    fs_lab = fs_tit = 8.0
    # d=15: wide green line and a large open triangle; d=30: thin blue line and
    # a small filled dot drawn on top, so coinciding points show both series.
    st15 = dict(color="C2", lw=2.4, alpha=0.75, marker="v", ms=6.5,
                mfc="white", mec="C2", mew=1.0, zorder=2)
    st30 = dict(color="C0", lw=1.0, marker="o", ms=3.0, zorder=3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(137 / 25.4, 2.9))
    ax1.plot(dfa.kappa, dfa.F_kW, color="0.55", lw=1.2, label="F", zorder=1)
    ax1.plot(dfa.kappa, dfa.Ft15_kW, label="F̃, d=15", **st15)
    ax1.plot(dfa.kappa, dfa.Ft30_kW, label="F̃, d=30", **st30)
    kc, Fc = marks["climatology"]
    kj, Fj = marks["job-aware"]
    ax1.plot([kc], [max(Fc, 1)], marker="X", ms=8, color="C3", ls="none",
             label=f"PAI, clim. ({Fc:.0f})", zorder=4)
    ax1.plot([kj], [Fj], marker="*", ms=11, color="C1", ls="none",
             label=f"PAI, job-aware ({Fj:.0f})", zorder=4)
    ax1.annotate("", xy=(kj, Fj), xytext=(kc, max(Fc, 1)),
                 arrowprops=dict(arrowstyle="->", color="C1", lw=1.1, ls="--"))
    # E9: the Seren 2023 marker (same F~(d=30) construction, climatological
    # forecast, 1 MW IT reference hall, so kW equals kW/MW IT).
    em = pd.read_csv(REPO / "results" / "revision_r1" / "E9" /
                     f"fig6a_marker{SUFFIX}.csv")
    srow = em[em.source == "acme_seren"].iloc[0]
    ks, Fs = float(srow.kappa_x_borg), float(srow.Ft30_kW_hour14_dew12)
    ms_d = 5.5 / np.sqrt(2.0)          # 'D' diagonal = sqrt(2) * markersize
    ax1.plot([ks], [Fs], marker="D", ms=ms_d, mfc="#FFFFFF", mec="#222222",
             mew=1.0, ls="none", zorder=5)
    ax1.annotate(f"Seren 2023 ({Fs:.1f})", xy=(ks, Fs), xytext=(ks, 100.0),
                 ha="center", va="bottom", fontsize=fs_leg,
                 arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6,
                                 relpos=(0.5, 0.0), shrinkA=1.0,
                                 shrinkB=5.5 / 2 + 1.0))
    ax1.set_xlabel("volatility κ (× Borg-2019)", fontsize=fs_lab)
    ax1.set_ylabel("certifiable offer [kW/MW IT]", fontsize=fs_lab)
    ax1.set_title("(a) certification wall", fontsize=fs_tit)
    ax1.legend(fontsize=fs_leg, labelspacing=0.25, handlelength=1.4,
               ncol=2, columnspacing=0.8, borderpad=0.35,
               loc="upper center")
    # (b): lines first, then the thin dashed context-free line above both solid
    # lines, then the markers on top, so the shared zero run shows all three.
    hF = ax2.plot(dfb.T_dew, dfb.F_kW, color="0.55", lw=1.2, label="F",
                  zorder=1)[0]
    ax2.plot(dfb.T_dew, dfb.Ft15_kW, **{**st15, "marker": None, "zorder": 2})
    ax2.plot(dfb.T_dew, dfb.Ft30_kW, **{**st30, "marker": None, "zorder": 3})
    hU = ax2.plot(dfb.T_dew, dfb.Ft30_uniform_kW, color="C3", lw=0.8,
                  ls=(0, (3.0, 2.0)), label="F̃ ctx-free, d=30", zorder=4)[0]
    ax2.plot(dfb.T_dew, dfb.Ft15_kW, **{**st15, "ls": "none", "zorder": 5})
    ax2.plot(dfb.T_dew, dfb.Ft30_kW, **{**st30, "ls": "none", "zorder": 6})
    from matplotlib.lines import Line2D
    h15 = Line2D([], [], label="F̃ cond., d=15", **st15)
    h30 = Line2D([], [], label="F̃ cond., d=30", **st30)
    ax2.set_xlabel("DA dew forecast [°C]", fontsize=fs_lab)
    ax2.set_title("(b) weather coupling", fontsize=fs_tit)
    ax2.legend(handles=[hF, h15, h30, hU], fontsize=fs_leg, labelspacing=0.25,
               handlelength=1.4, ncol=2, columnspacing=0.8, borderpad=0.35,
               loc="upper center")
    for ax in (ax1, ax2):
        ax.set_ylim(-8, 375)           # one y range; legends in the headroom
        ax.set_yticks([0, 50, 100, 150, 200, 250])
        ax.tick_params(labelsize=fs_tick)
        ax.grid(False)                 # grid lines ran through the legends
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
    """Closed-loop anatomy of one replay day, under the reported construction.

    Revision r1 (stage-4 cold reader R-W2): the submitted figure showed
    2024-01-16, on which the offering rule commits nothing (the replay's B2 and
    B4 commit 0 kW-h that day), so the two traces coincided and no call was
    shaded. The day is now the replay's highest-value day (2024-05-17, Table 8
    week of May), and the draw is the first seed (0..19, the replay's own
    workload and call draws) that calls a committed hour of ENCORE; the seed is
    printed. The offers come from phase 5's offering path with the calibration
    as fitted before the replay (the replay updates it day by day), and the day
    is simulated with the hall holding its dew-point setpoint.
    """
    from encore.data.loaders import load_day_prices, load_day_weather
    from encore.data.residuals import RealRecordPool
    from encore.market.baseline import baseline_day
    from encore.market.dayrun import run_day
    from encore.market.portfolio import load_market_config
    from encore.tighten.provider import make_calibrators
    from encore.tighten.tube import lqr_gain
    from encore.utils.stats import stable_seed

    DATE = "2024-05-17"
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
    q4 = np.array([pl.q_W for pl in offers["B4"]])
    for seed in range(20):                      # first draw that calls a committed hour
        rng = np.random.default_rng(stable_seed(DATE, seed))
        acts = rng.uniform(size=24) < pr["p_act"]
        if np.any(acts & (q4 > 0)):
            break
    pool_e = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", seed), role="eval",
                            source=p5.SOURCE)
    w_day = np.array([pool_e.draw_hour(h)[0] for h in range(24)])
    print(f"day_trace: {DATE}, seed {seed}, called hours "
          f"{[h for h in range(24) if acts[h] and q4[h] > 0]}")
    dew = np.asarray(weather["dew_resid_hourly"], dtype=float)
    runs = {n: run_day(p, offers[k], acts, w_day, dew, K, controller=c,
                       dew_set=p5.T_DEW_SET)
            for n, k, c in (("B4", "B4", "mpc"), ("B2", "B2", "mpc"))}
    Pb_kW = float(np.atleast_1d(base["P_base_W"]).mean()) / 1e3
    summary = {"date": DATE, "seed": int(seed), "T_max_C": float(p.T_max),
               "called_hours": [h for h in range(24) if acts[h] and q4[h] > 0]}
    for n in ("B4", "B2"):
        q = np.array([pl.q_W for pl in offers[n]]) / 1e3
        P = np.asarray(runs[n]["P_cool_W"]) / 1e3
        T = np.asarray(runs[n]["T_j"])
        summary[n] = {"offer_kW_by_hour": {int(h): float(q[h]) for h in range(24) if q[h] > 0},
                      "committed_kWh": float(q.sum()), "peak_T_j_C": float(T.max()),
                      "hour_mean_cut_kW": {int(h): float(Pb_kW - P[h * 12:(h + 1) * 12].mean())
                                           for h in range(24)},
                      "hour_max_T_j_C": {int(h): float(T[h * 12:(h + 1) * 12].max())
                                         for h in range(24)}}
    # every draw of this day (the replay's 20 seeds) that calls a committed hour of ENCORE
    draws = []
    for s2 in range(20):
        a2 = np.random.default_rng(stable_seed(DATE, s2)).uniform(size=24) < pr["p_act"]
        if not np.any(a2 & (q4 > 0)):
            continue
        pe = RealRecordPool(p.Q_IT_nom, seed=stable_seed("replay", s2), role="eval",
                            source=p5.SOURCE)
        w2 = np.array([pe.draw_hour(h)[0] for h in range(24)])
        peaks = {n: float(np.max(run_day(p, offers[n], a2, w2, dew, K, controller="mpc",
                                         dew_set=p5.T_DEW_SET)["T_j"])) for n in ("B4", "B2")}
        draws.append({"seed": s2, **{f"peak_T_j_{n}": v for n, v in peaks.items()}})
    summary["draws_with_a_call"] = draws
    summary["B2_over_limit_draws"] = sum(d["peak_T_j_B2"] > p.T_max for d in draws)
    summary["B4_over_limit_draws"] = sum(d["peak_T_j_B4"] > p.T_max for d in draws)
    out_json = REPO / "results" / "revision_r1" / "figs" / "day_trace_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("day_trace:", {k: summary[k] for k in ("seed", "called_hours", "B2_over_limit_draws",
                                                  "B4_over_limit_draws")}, len(draws), "draws")
    t5 = np.arange(288) / 12.0
    fig, axes = plt.subplots(3, 1, figsize=(3.6, 3.7), sharex=True)
    ax = axes[0]
    ax.step(range(24), prices["pi_cap_hourly"], where="post", color="0.3", lw=0.9)
    ax.set_ylabel("ECRS price\n[$/MWh]", fontsize=8)
    for h in range(24):
        if acts[h] and q4[h] > 0:
            for a in axes:
                a.axvspan(h, h + 1, color="C1", alpha=0.18, lw=0)
    ax = axes[1]
    Pb = float(np.atleast_1d(base["P_base_W"]).mean())
    l0 = ax.axhline(Pb / 1e3, color="0.5", ls=":", lw=0.9, label="baseline")
    # ENCORE solid underneath, B2 dashed on top: where the two coincide (no
    # commitment yet) both stay visible as a blue line with red dashes
    l4, = ax.plot(t5, runs["B4"]["P_cool_W"] / 1e3, color="C0", lw=1.1, label="ENCORE")
    l2, = ax.plot(t5, runs["B2"]["P_cool_W"] / 1e3, color="C3", lw=0.8, ls=(0, (3, 2)),
                  label="B2")
    ax.set_ylabel("cooling power\n[kW]", fontsize=8)
    ax = axes[2]
    lm = ax.axhline(p.T_max, color="k", ls="-.", lw=0.8, label="chip limit")
    ax.plot(t5, runs["B4"]["T_j"], color="C0", lw=1.1)
    ax.plot(t5, runs["B2"]["T_j"], color="C3", lw=0.8, ls=(0, (3, 2)))
    ax.set_ylabel("hotspot [\u00b0C]", fontsize=8)
    ax.set_xlabel("hour of day", fontsize=8)
    # one legend above the panels, clear of every trace and grid line
    axes[0].legend(handles=[l0, l4, l2, lm], fontsize=7, ncol=4, loc="lower center",
                   bbox_to_anchor=(0.5, 1.02), frameon=False, handlelength=1.6,
                   columnspacing=0.9)
    for a in axes:
        a.tick_params(labelsize=7)
    fig.tight_layout(h_pad=0.6)
    savefig(fig, OUT / "day_trace")
    plt.close(fig)


if __name__ == "__main__":
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:              # e.g. `python paper_ae_figures.py replot_F1`
        for name in sys.argv[1:]:
            globals()[name]()
        print("figures written to", OUT, ":", ", ".join(sys.argv[1:]))
        sys.exit(0)
    fig_slices()
    replot_F1()
    fig_weekly_mv()
    replot_portfolio()
    replot_F3()
    fig_duration()
    fig_day_trace()
    print("AE figures written to", OUT)
