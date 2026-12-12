"""Emit the sweep-table bodies from the artifacts.

The climate, duration, volatility, lifetime, price-level, ablation, coverage and
clip-diagnostic tables were typed by hand from the CSVs, and every re-run left them to be retyped. That is the place a stale
row survives a gate, because the gate checks the numbers the registry names and
a table cell nobody registered is invisible.

Each body is written to the phase directory that produced it and spliced in with
`tools/splice_table.py`. The aggregations here are the ones `numbers_check`
performs, so a table cell and its registered claim cannot disagree.

    python experiments/phase31_sweep_tables.py
"""
import json
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
BS = chr(92)
SUF = "_" + os.environ.get("ENCORE_CALIB", "aci")
if float(os.environ.get("ENCORE_GAMMA_SEL", "0.2")) > 0:
    SUF += "_sel"


def read(rel):
    return pd.read_csv(REPO / rel)


def write(rel, rows):
    p = REPO / rel
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {p.relative_to(REPO).as_posix()}  ({len(rows)} rows)")
    for r in rows:
        print("   ", r)


# ---- climate -------------------------------------------------------------
def climate():
    a = read(f"results/phase17/multiclimate_summary{SUF}.csv").set_index("site")
    # Coldest mean dew point last, which is how the table reads the gradient.
    order = a.sort_values("T_dew_mean_C", ascending=False).index
    short = {"kmia": "Miami (tropical)", "kiah": "Houston (humid subtr.)",
             "kphx": "Phoenix (hot desert)", "kden": "Denver (semi-arid)"}
    rows = []
    for s in order:
        r = a.loc[s]
        name = short[s]
        if s == "kiah":
            name = r"\textbf{" + name + "}"
        rows.append(
            f"{name:<31s} & ${r.T_dew_mean_C:.1f}$ & ${r.dew_resid_std_K:.2f}$ "
            f"& $\\mathbf{{{r.dew_bound_safe_K:.1f}}}$ "
            f"& ${r.committed_kW_day:.0f}$ & ${r.mv_tenweek:.2f}$ "
            f"& ${r.delivery_ratio:.3f}$ "
            f"& ${r.n_obligations:.0f}/{r.n_failures:.0f}$ "
            f"& $\\mathbf{{{r.fail_clean_in_box:.0f}}}$ "
            f"& ${r.safety_episodes:.0f}$ "
            f"($\\mathbf{{{r.episodes_in_safe_box:.0f}}}$), "
            f"${r.episode_max_K:.2f}$ \\\\")
    write(f"results/phase17/climate_body{SUF}.tex", rows)


# ---- product duration ----------------------------------------------------
def duration():
    a = read(f"results/phase11/duration_revenue{SUF}.csv")
    rows = []
    for d, tag in ((30, " (design)"), (60, "")):
        g = a[a["d_min"] == d]
        rows.append(
            f"${d}${tag} & ${g['market_value_usd'].mean():.2f}$ "
            f"& ${g[g.week == 'w03-jan-scarcity']['market_value_usd'].mean():.2f}$ "
            f"& ${g['sum_q_kW'].mean():.0f}$ "
            f"& ${g['delivery_ratio'].mean():.3f}$ "
            f"& ${g['n_obligations'].sum():.0f}/"
            f"{g['n_delivery_failures'].sum():.0f}$ \\\\")
    rows.append(r"$120$ & \multicolumn{5}{c}{not expressible as a single-hour "
                r"offer, because")
    rows.append(r"$r=d/60=2$ demands two hours} \\")
    rows.append(r" & \multicolumn{5}{c}{of sustained cut inside one settlement "
                r"hour} \\")
    write(f"results/phase11/duration_body{SUF}.tex", rows)


# ---- workload volatility -------------------------------------------------
def volatility():
    a = read(f"results/phase20/volatility_sweep{SUF}.csv")
    rows = []
    for _, r in a.iterrows():
        b4 = (r"$\mathbf{0.00}$" if r.encore_added_K == 0
              else f"${r.encore_added_K:.2f}$")
        rows.append(
            f"${r.kappa:.2f}$ & ${r.mv_tenweek:.2f}$ & ${r.committed_kW_day:.1f}$ "
            f"& ${r.delivery_ratio:.3f}$ "
            f"& ${r.n_obligations:.0f}/{r.n_failures:.0f}$ "
            f"(${r.fail_rate:.3f}$) & $\\mathbf{{{r.fail_clean_in_box:.0f}}}$\n"
            f"  & ${r.safety_episodes:.0f}$ "
            f"($\\mathbf{{{r.episodes_in_safe_box:.0f}}}$), "
            f"${r.episode_max_K:.2f}$ "
            f"& ${r.idle_viol_day_seeds:.0f}$ (${r.idle_viol_max_K:.2f}$) "
            f"& {b4} / ${r.det_added_K:.2f}$ \\\\")
    write(f"results/phase20/volatility_body{SUF}.tex", rows)


# ---- ten-year lifetime ---------------------------------------------------
def lifetime():
    a = read(f"results/phase19/lifetime_summary{SUF}.csv").set_index("arm")
    sc = read(f"results/phase19/lifetime_scenarios{SUF}.csv")
    yr = read(f"results/phase6/main_table_jobaware_eps03{SUF}_yr_s5.csv")
    yr_mv = yr.query('controller=="B4"')["mv_mean"].mean() * 365.0

    def line(arm, label, bold=False, ref=False):
        """One arm's row.

        The idle reference has no extra life and no extra start to report,
        because it is the thing both are measured against, so those two cells
        read as a dash rather than as a zero that would mean something.
        """
        r = a.loc[arm]
        b = (lambda s: r"\mathbf{" + s + "}") if bold else (lambda s: s)
        name = r"\textbf{" + label + "}" if bold else label
        used = "--" if ref else "$" + b(f"{r.life_fraction_delta_pct:.1f}") + "$"
        extra = ("--" if ref
                 else "$" + b(f"{r.extra_starts_per_day:+.2f}") + "$")
        return (f"{name:<21s} & ${r.mv_usd_day:.2f}$ "
                f"& ${b(f'{r.damage_ratio_vs_idle:.3f}')}$ "
                f"& {used} "
                f"& ${r.dT_p95_K:.2f}$ & {extra} "
                f"& ${b(f'{r.T_j_max_C:.1f}')}$ \\\\")

    rows = [line("B1", "Idle (B1)", ref=True),
            line("B2", "Det.\\ env.\\ (B2)"),
            line("B4", "ENCORE (B4)", bold=True),
            r"\midrule",
            r"\multicolumn{7}{@{}l}{\emph{Certified participant over ten years,"
            r" by scarcity mix}} \\"]
    for _, r in sc.iterrows():
        n = int(r.scarcity_weeks_per_year)
        word = "week" if n == 1 else "weeks"
        rows.append(
            f"\\quad ${n}$ scarcity {word}/yr & "
            f"\\multicolumn{{2}}{{r}}{{\\${r.mv_usd_per_MW_yr:,.0f}"
            .replace(",", "{,}")
            + f"/MW-yr}} & ${r.life_fraction_delta_pct:.1f}$ & & & \\\\")
    rows += [r"\midrule",
             r"\multicolumn{7}{@{}l}{\emph{The same participant replayed over "
             r"every week of the",
             r"year, rather than extrapolated}} \\",
             r"\quad Full 2024 replay & \multicolumn{2}{r}{\$"
             + f"{yr_mv:,.0f}".replace(",", "{,}") + r"/MW-yr} & & & & \\"]
    write(f"results/phase19/lifetime_body{SUF}.tex", rows)


# ---- price level --------------------------------------------------------
def _breakeven_cell(be, scale, arm):
    """Break-even of a violating day against `arm` at one price level (E5 add-on).

    A dash where ENCORE earns at least as much and violates less, since no cost of
    a violating day then favours the arm.
    """
    r = be[(be.price_scale == scale) & (be.comparison == f"{arm} vs B4")].iloc[0]
    if r.value_gain_usd_per_MW_day <= 0 and r.violating_day_seeds_arm > r.violating_day_seeds_ref:
        return "--"
    return f"${r.breakeven_usd_per_violating_day:.2f}$"


def pricescale():
    a = read("results/phase22/price_scale_" + SUF.split("_")[1] + "_sel.csv")
    # The two break-even columns (revision r1, R2.3) come from the same paired
    # day-seeds; the sweep is read at 20 seeds since the E8 amendment (owner D22).
    be = read("results/revision_r1/E5/breakeven_pricescale_jobaware_eps03" + SUF + ".csv")
    rows = []
    for _, r in a.iterrows():
        scale = f"${r.price_scale:g}$"
        if r.price_scale == 1.0:
            scale += " (design)"
        rows.append(
            f"{scale:<13s} & ${r.mv_tenweek_usd_day:.2f}$ "
            f"& ${r.committed_kW_day:.0f}$ "
            f"& ${r.n_obligations:.0f}/{r.n_failures:.0f}$ "
            f"& $\\mathbf{{{r.fail_clean_in_box:.0f}}}$ "
            f"& ${r.safety_episodes:.0f}$ "
            f"($\\mathbf{{{r.episodes_in_safe_box:.0f}}}$) "
            f"& ${r.episode_max_K:.2f}$ "
            f"& {_breakeven_cell(be, r.price_scale, 'B2')} "
            f"& {_breakeven_cell(be, r.price_scale, 'B3')} \\\\")
    write("results/phase22/pricescale_body" + SUF + ".tex", rows)


# ---- ablations ----------------------------------------------------------
ABL_ROWS = [
    ("nested",      r"\textbf{Nested $(\epss,\epsd)$ (ours)}", True),
    ("single03",    r"Single set, $\varepsilon=0.3$", False),
    ("single005",   r"Single set, $\varepsilon=0.05$", False),
    ("ctxfree",     r"Context-free nested", False),
    ("windowonly",  r"Window-only certification", False),
    ("nolowerface", r"No lower faces", False),
    ("marksonly",   r"Marks-only limits", False),
    (None,          r"\midrule", False),
    ("outdoordew",  r"Outdoor dew point to the rule", False),
    ("perfectpx",   r"Delivery day's prices to the rule", False),
]


def ablation():
    """Every arm is read at the seed count the table compares at.

    The nested arm is replayed at twenty seeds and the others at five, so a
    like-for-like row takes the same prefix of seeds from each. This is the
    aggregation `numbers_check.VAR` performs.
    """
    a = read(f"results/phase6/revision_ablation{SUF}.csv")
    a = a[a["seed"] < 5]
    rows = []
    for key, label, bold in ABL_ROWS:
        if key is None:
            rows.append(label)
            continue
        g = a[a["variant"] == key]
        cib = int(g["clean_in_box"].sum())
        cib_s = (f"\\mathbf{{{cib}}}" if bold or cib == 0 else f"{cib}")
        rows.append(
            f"{label:<34s} & ${g['mv'].mean():.2f}$ "
            f"& ${g['sum_q_kW'].mean():.0f}$ "
            f"& ${g['n_fail'].sum():.0f}/{g['n_obl'].sum():.0f}$ "
            f"& ${cib_s}$ "
            f"& ${int((g['viol_K'] > 0).sum())}$ "
            f"(${g['viol_K'].max():.2f}$) \\\\")
    write(f"results/phase6/ablation_body{SUF}.tex", rows)


# ---- conformal coverage --------------------------------------------------
BLOCK_HOURS = ["00--03", "04--07", "08--11", "12--15", "16--19", "20--23"]


def coverage():
    strat = read(f"results/phase12/coverage_stratified{SUF}.csv")
    sel = read(f"results/phase12/coverage_selection{SUF}.csv")
    marg = read(f"results/phase12/coverage_marginal{SUF}.csv")
    # The offset-off arm is the same replay with the selection step switched
    # off, so it is written with the calibration suffix alone.
    off = read("results/phase12/coverage_selection_aci.csv")
    pj = REPO / "results/phase12/offset_paired.json"
    paired = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else None

    def at(df, key, col, val="coverage"):
        r = df[(df[col] == key)]
        return {s: r[r["set"] == s][val].iat[0] for s in ("delivery", "safety")}

    def ci(df, key, col):
        r = df[(df[col] == key)]
        return {s: (r[r["set"] == s]["ci_lo"].iat[0],
                    r[r["set"] == s]["ci_hi"].iat[0])
                for s in ("delivery", "safety")}

    rows = [BS + "multicolumn{3}{@{}l}{" + BS + "emph{Conditional on the "
            "block}} " + BS + BS]
    for i, hrs in enumerate(BLOCK_HOURS):
        c = at(strat, f"block_{i}", "stratum")
        rows.append(f"Block {i} ({hrs}) & ${c['delivery']:.3f}$ "
                    f"& ${c['safety']:.3f}$ " + BS + BS)
    rows.append(BS + "midrule")
    rows.append(BS + "multicolumn{3}{@{}l}{" + BS + "emph{Selection}} "
                + BS + BS)

    m = {r["set"]: r["coverage"] for _, r in marg.iterrows()}
    rows.append(f"Marginal (all hours) & ${m['delivery']:.3f}$ "
                f"& ${m['safety']:.3f}$ " + BS + BS)
    for key, label, bold in (("committed", "committed hours", True),
                             ("activated", "activated hours", False)):
        c, b = at(sel, key, "subset"), ci(sel, key, "subset")
        def cell(k):
            v = f"{c[k]:.3f}"
            v = (BS + "mathbf{" + v + "}") if bold else v
            return f"${v}$ $[{b[k][0]:.3f},{b[k][1]:.3f}]$"
        rows.append(BS + "quad " + label + f" & {cell('delivery')} "
                    f"& {cell('safety')} " + BS + BS)
    c, b = at(off, "committed", "subset"), ci(off, "committed", "subset")
    rows.append(BS + "quad committed, offset off "
                f"& ${c['delivery']:.3f}$ $[{b['delivery'][0]:.3f},"
                f"{b['delivery'][1]:.3f}]$ "
                f"& ${c['safety']:.3f}$ $[{b['safety'][0]:.3f},"
                f"{b['safety'][1]:.3f}]$ " + BS + BS)
    if paired is not None:
        def pc(k):
            r = paired[k]
            bold = r.get("excludes_zero", False)
            v = f"{r['diff']:+.3f}"
            v = (BS + "mathbf{" + v + "}") if bold else v
            return (f"${v}$ "
                    f"$[{r['diff_ci_lo']:+.3f},{r['diff_ci_hi']:+.3f}]$")
        rows.append(BS + "quad" + BS + "emph{paired difference} "
                    f"& {pc('delivery')} & {pc('safety')} " + BS + BS)

    rows.append(BS + "midrule")
    rows.append(BS + "multicolumn{3}{@{}l}{" + BS + "emph{Conditions}} "
                + BS + BS)
    for key, label in (("scarcity", "Scarcity week"),
                       ("humid(Tdew_fc>18C)",
                        "Humid ($" + BS + "Tdew^{" + BS + "mathrm{fc}}{>}18"
                        + BS + ",^{" + BS + "circ}$C)"),
                       ("dry(Tdew_fc<=18C)",
                        "Dry ($" + BS + "Tdew^{" + BS + "mathrm{fc}}{"
                        + BS + "le}18" + BS + ",^{" + BS + "circ}$C)")):
        c = at(strat, key, "stratum")
        rows.append(f"{label} & ${c['delivery']:.3f}$ & ${c['safety']:.3f}$ "
                    + BS + BS)
    write(f"results/phase12/coverage_body{SUF}.tex", rows)


# ---- selection-offset clip diagnostics ----------------------------------
def clipdiag():
    """What each clause's offset did, and the bound its residual implies.

    Twenty seeds each run their own recursion from zero, so the numerator of the
    pooled bound carries the sum of their endpoint drifts, not one delta_bar.
    The loose form that replaces the drift by `n_traj * delta_bar` is reported
    beside it so a reader can see what the measurement buys.
    """
    import json as _json
    f = REPO / f"results/phase6/certificate_validity_jobaware_eps03{SUF}.json"
    d = _json.loads(f.read_text(encoding="utf-8"))["offset"]
    dl, sa = d["delivery"], d["safety"]

    def row(label, key, fmt):
        return (f"{label:<52s} & ${fmt.format(dl[key])}$ "
                f"& ${fmt.format(sa[key])}$ " + BS + BS)

    rows = [
        row("Independent offset trajectories", "n_trajectories", "{:.0f}"),
        row("Days the offset stepped", "steps", "{:.0f}"),
        row("Upper clip binding days", "saturated_hi", "{:.0f}"),
        row("Lower clip binding days", "saturated_lo", "{:.0f}"),
        row(r"Deepest offset reached, $\delta$", "max_delta", "{:.3f}"),
        row(r"Endpoint drift $R_{\mathrm{end}}$", "endpoint_drift", "{:.3f}"),
        row("Upper-clip removal $U$", "excess_hi", "{:.3f}"),
        row("Committed hours $N$", "committed_hours", "{:.0f}"),
        row(r"Slack $(R_{\mathrm{end}}+U)/(\beta_{\mathrm{sel}}N)$",
            "rate_slack", "{:.4f}"),
        row(r"\quad the same at $R_{\mathrm{end}}\le n\bar\delta$",
            "rate_slack_loose", "{:.4f}"),
        row("Realized committed-hour miss rate $M/N$", "miss_rate", "{:.4f}"),
    ]
    write(f"results/phase6/clipdiag_body{SUF}.tex", rows)


if __name__ == "__main__":
    climate()
    duration()
    volatility()
    lifetime()
    pricescale()
    ablation()
    coverage()
    clipdiag()
