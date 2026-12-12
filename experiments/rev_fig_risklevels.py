"""Revision R2.7 — the risk-level figure (E6, 20 seeds), drawn to the layout
specification `revision_apen_r1/out/figs/figRL_spec_R1.out.md` (FIGURE-GATE fig-A).

The x axes carry the two parameters the operator sets, on equally spaced tested
levels: (a) the safety level eps_s at eps_d = 0.30 against the deepest hotspot
excursion; (b) the delivery level eps_d against the shortfall rate (failed over
activated obligations), one series per eps_s. Under each axis a value table gives
the market value of every tested point, aligned with the ticks. B2 and B3 are
given in the caption, not in the plot.

    python experiments/rev_fig_risklevels.py [<risk_grid.csv>] [<out_stem>]

Defaults: results/revision_r1/E6/risk_pareto_grid_20seed.csv and
paper_apen/figs/risk_levels.{pdf,png}.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from encore.utils.plotting import use_style  # noqa: E402

MM = 1 / 25.4
STYLE = {0.01: ("o", "#484848", (0, (2.0, 1.6))),
         0.05: ("s", "#0072B2", "solid"),
         0.10: ("^", "#E69F00", (0, (5.0, 1.6, 1.2, 1.6)))}
OFFSET_MM = {0.01: -2.6, 0.05: 0.0, 0.10: 2.6}
DESIGN = (0.05, 0.30)
EPS_S = r"$\varepsilon_\mathrm{s}$"
EPS_D = r"$\varepsilon_\mathrm{d}$"


def main():
    grid_f = (Path(sys.argv[1]) if len(sys.argv) > 1
              else REPO / "results" / "revision_r1" / "E6" / "risk_pareto_grid_20seed.csv")
    stem = (Path(sys.argv[2]) if len(sys.argv) > 2
            else REPO / "paper_apen" / "figs" / "risk_levels")
    g = pd.read_csv(grid_f)
    g["eps_safe"] = g.eps_safe.round(2)
    g["eps_del"] = g.eps_del.round(2)
    g["short_pct"] = 100.0 * g.n_failures / g.n_obligations
    use_style()
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 9,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.grid": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "lines.linewidth": 0.9})
    W, H = 137.0, 64.0
    fig = plt.figure(figsize=(W * MM, H * MM))
    top, h_plot = 6.0, 29.0                       # title band, plot height (mm)
    y0 = (H - top - h_plot) / H
    left_a, w_a = 11.0, 43.0
    left_b, w_b = left_a + w_a + 6.0 + 11.0, 66.0
    ax_a = fig.add_axes([left_a / W, y0, w_a / W, h_plot / H])
    ax_b = fig.add_axes([left_b / W, y0, w_b / W, h_plot / H])

    def fx(ax, x):
        """Figure-fraction x of data coordinate x on axis ax."""
        return fig.transFigure.inverted().transform(ax.transData.transform((x, 0)))[0]

    def fy(mm_from_top):
        return 1.0 - mm_from_top / H

    # ---- (a) eps_s at eps_d = 0.30
    lv_a = [0.01, 0.05, 0.10]
    a = g[g.eps_del == 0.30].set_index("eps_safe").loc[lv_a]
    xs = list(range(len(lv_a)))
    ax_a.plot(xs, a.episode_max_K.values, color="#777777", lw=0.8, zorder=2)
    for x, es in zip(xs, lv_a):
        mk, col, _ = STYLE[es]
        y = a.loc[es, "episode_max_K"]
        ax_a.plot([x], [y], marker=mk, ms=4.5, color=col, ls="none", zorder=3, clip_on=False)
        if (es, 0.30) == DESIGN:
            ax_a.plot([x], [y], marker="o", ms=8, mfc="none", mec="black", mew=0.8,
                      ls="none", zorder=4, clip_on=False)
    ax_a.set_xticks(xs, [f"{v:.2f}" for v in lv_a])
    ax_a.set_xlim(-0.5, len(lv_a) - 0.5)
    ax_a.set_ylim(0, 2.0)
    ax_a.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_a.set_ylabel("Deepest excursion (K)")
    ax_a.set_title("(a) Safety level", loc="left", fontsize=9, pad=4)
    ax_a.text(0.03, 0.97, "delivery level 0.30", transform=ax_a.transAxes, ha="left", va="top",
              fontsize=7.5)

    # ---- (b) eps_d, one series per eps_s
    lv_b = [0.05, 0.10, 0.30, 0.50]
    xb = {v: i for i, v in enumerate(lv_b)}
    data_per_mm = len(lv_b) / w_b
    for es in (0.01, 0.05, 0.10):
        s = g[g.eps_safe == es].sort_values("eps_del")
        mk, col, ls = STYLE[es]
        xx = [xb[v] + OFFSET_MM[es] * data_per_mm for v in s.eps_del]
        ax_b.plot(xx, s.short_pct.values, color=col, ls=ls, lw=0.9, zorder=2)
        ax_b.plot(xx, s.short_pct.values, marker=mk, ms=4.5, color=col, ls="none", zorder=3,
                  clip_on=False)
        for x, ed, y in zip(xx, s.eps_del, s.short_pct):
            if (es, ed) == DESIGN:
                ax_b.plot([x], [y], marker="o", ms=8, mfc="none", mec="black", mew=0.8,
                          ls="none", zorder=4)
    ax_b.set_xticks(range(len(lv_b)), [f"{v:.2f}" for v in lv_b])
    ax_b.set_xlim(-0.5, len(lv_b) - 0.5)
    ax_b.set_ylim(0, 35)
    ax_b.set_yticks([0, 10, 20, 30])
    ax_b.set_ylabel("Shortfall rate (%)")
    ax_b.set_title("(b) Delivery level", loc="left", fontsize=9, pad=4)

    for ax in (ax_a, ax_b):
        ax.yaxis.grid(True, color="#DDDDDD", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # ---- value tables under the axes
    tab_top = top + h_plot + 7.6
    rowh = 3.6
    fig.text(left_a / W, fy(tab_top), "Market value ($/MW-day)", fontsize=8, va="top")
    for x, es in zip(xs, lv_a):
        fig.text(fx(ax_a, x), fy(tab_top + rowh), f"{a.loc[es, 'mv_usd_day']:.2f}", ha="center",
                 va="top", fontsize=7.5,
                 fontweight="bold" if (es, 0.30) == DESIGN else "normal")
    ky = tab_top + 2 * rowh + 1.0
    kx = left_a / W
    yc = fy(ky + 1.4)
    fig.add_artist(Line2D([kx + 1.5 / W], [yc], marker="s", ms=4.5, color=STYLE[0.05][1],
                          ls="none", transform=fig.transFigure))
    fig.add_artist(Line2D([kx + 1.5 / W], [yc], marker="o", ms=8, mfc="none", mec="black",
                          mew=0.8, ls="none", transform=fig.transFigure))
    fig.text(kx + 4.2 / W, fy(ky), "Design point", fontsize=7.5, va="top")
    fig.text(left_b / W, fy(tab_top), "Market value ($/MW-day) by safety level",
             fontsize=8, va="top")
    fig.text(left_b / W, fy(tab_top + 4 * rowh + 0.3),
             "\u2014  infeasible (delivery level \u2264 safety level)",
             fontsize=7.5, va="top")
    head_x0 = (left_b - 13.0) / W
    for r, es in enumerate((0.01, 0.05, 0.10)):
        mk, col, ls = STYLE[es]
        yrow = tab_top + (r + 1) * rowh
        yc = fy(yrow + 1.3)
        fig.add_artist(Line2D([head_x0, head_x0 + 4.0 / W], [yc, yc], color=col, ls=ls, lw=0.9,
                              transform=fig.transFigure))
        fig.add_artist(Line2D([head_x0 + 2.0 / W], [yc], marker=mk, ms=4.0, color=col,
                              ls="none", transform=fig.transFigure))
        fig.text(head_x0 + 5.0 / W, fy(yrow), f"{es:.2f}", fontsize=7.5, va="top")
        s = g[g.eps_safe == es].set_index("eps_del")
        for ed in lv_b:
            if ed in s.index:
                txt, bold = f"{s.loc[ed, 'mv_usd_day']:.2f}", (es, ed) == DESIGN
            else:
                txt, bold = "—", False
            fig.text(fx(ax_b, xb[ed]), fy(yrow), txt, ha="center", va="top", fontsize=7.5,
                     fontweight="bold" if bold else "normal")

    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem) + ".pdf")
    fig.savefig(str(stem) + ".png", dpi=300)
    print("written", stem)


if __name__ == "__main__":
    main()
