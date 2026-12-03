"""
Graphical abstract (submitted as a separate file, in colour; not part of the manuscript body).

A one-line message and three panels, all values from outputs/*.json and results_registry.json:
(a) one definition throughout: the pooled quantile of other data on a population never used in training
(the seven datasets, each left out of training; the two fleets, with the laboratory model); (b) coverage
of every transferred interval against the error-scale ratio, with the common curve and the two external
tests; (c) without any labelled target cell, the online update started from the pooled quantile (grey)
and from the roughness start (blue, the method of the paper), on the seven left-out datasets and the two
external datasets. Red is a fixed interval from other data, grey the online update from it, blue the
method of the paper. Landscape at 5:2, as Elsevier asks for graphical abstracts (at least
1328 x 531 px).

Run from the repository root:  python figures/make_graphical_abstract.py [--out DIR]
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from style import DATASETS, coverage_axis, number, output, output_dir, registry_values, save, setup

OUT = output_dir()
V = registry_values()
setup()
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.linewidth": 0.8,
    "mathtext.fontset": "dejavusans",
})

OTHER = "#C44E52"
UPDATE = "#9a9a9a"
OURS = "#4C72B0"
NEUTRAL = "#b0b0b0"
INK = "#222222"
GRID = "#e6e6e6"

fig = plt.figure(figsize=(13.3, 5.85))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.25], left=0.05, right=0.99, bottom=0.15,
                      top=0.68, wspace=0.32)
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

fig.text(0.05, 0.955, "Borrowed battery forecast intervals fail mostly by their error scale",
         fontsize=15, fontweight="bold", color=INK, va="top")
fig.text(0.05, 0.885, f"Conformal 90% intervals, one cycle ahead: 7 laboratory datasets ({V['TotalCellsLoaded']} cells), "
         f"{V['FieldVehiclesTotal']} vehicles, external HUST and Tongji. Error bars: 95% cell-bootstrap intervals",
         fontsize=11.5, color="#555555", va="top")
fig.legend(handles=[Patch(color=OTHER, label="Fixed interval from other data"),
                    Line2D([], [], color=UPDATE, marker="o", linestyle="none", markersize=7,
                           label="Pooled start, updated online"),
                    Line2D([], [], color=OURS, marker="D", linestyle="none", markersize=6.5,
                           label="Roughness start with margin, updated online"),
                    Line2D([], [], color=INK, linestyle=(0, (4, 2)), linewidth=1.1, label="90% target")],
           loc="upper left", bbox_to_anchor=(0.045, 0.835), ncol=4, fontsize=10.5, frameon=False,
           handlelength=1.6)


def style(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


def title(ax, letter, text):
    ax.set_title(f"{letter}  {text}", fontsize=12.5, fontweight="bold", loc="left", pad=18, color=INK)


def labels(ax, xs, vals):
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3))


# (a) the pooled quantile of other data on a population never used in training
def ci(key_lo, key_hi, v):
    return [v - number(V, key_lo), number(V, key_hi) - v]


ax = axes[0]
names = DATASETS + ["EV1", "EV2"]
vals = [number(V, f"FvLab{d}PoolFixCov") for d in DATASETS] + [number(V, "FnEvOneLabCov"), number(V, "FnEvTwoLabCov")]
err = [ci(f"FvCellPoolFix{d}Lo", f"FvCellPoolFix{d}Hi", v) for d, v in zip(DATASETS, vals)]
err += [ci("FnEvOneLabLo", "FnEvOneLabHi", vals[-2]), ci("FnEvTwoLabLo", "FnEvTwoLabHi", vals[-1])]
x = np.arange(len(names))
ax.bar(x, vals, 0.62, color=OTHER, zorder=2, yerr=np.array(err).T, error_kw=dict(ecolor=INK, elinewidth=0.9, capsize=2))
for xi, v, e in zip(x, vals, err):
    ax.text(xi, min(v + e[1] + 1.5, 101), f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK, zorder=4)
ax.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=1.1, zorder=3)
ax.set_xticks(x, names, rotation=35, ha="right")
ax.set_xlim(-0.6, len(names) - 0.4)
coverage_axis(ax)
ax.set_ylabel("Test coverage (%)")
style(ax)
title(ax, "a", "Unseen population, interval from others")

# (b) coverage against the realistic ratio (target scale estimated from its unlabelled roughness)
ax = axes[1]
D = output("review_round5")["diagnostic"]
ax.scatter([q["rho_hat"] for q in D["points"]], [q["coverage"] for q in D["points"]], s=9, color=NEUTRAL,
           zorder=2, linewidths=0)
ax.plot(D["curve"]["x"], D["curve"]["G"], color=INK, linewidth=2.0, zorder=3)
ax.text(1.3, 27, f"{V['FvN']} transfers;\nflags {V['FvReGSensCv']}% of those\nbelow 80% (specificity\n"
        f"{V['FvReGSpecCv']}%), but only {V['FvReGWithinTen']}%\nof the {V['RbNUnsat']} unsaturated\n"
        "within 10 points",
        fontsize=9.5, color=INK, va="center")
ax.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=1.1, zorder=1)
ax.set_xscale("log")
ax.set_xlim(0.01, 100)
ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_locator(NullLocator())
coverage_axis(ax)
ax.set_xlabel(r"$q_\mathrm{source}\,/\,\hat q_\mathrm{target}$  ($\hat q_\mathrm{target}$ from roughness)")
ax.set_ylabel("Test coverage (%)")
style(ax)
title(ax, "b", "The scale ratio flags failure")

# (c) online update from the pooled start vs. from the roughness start, with the fleet
ax = axes[2]
names = DATASETS + ["HUST*", "Tongji*", "EV1", "EV2"]
left = ([number(V, f"SxLab{d}PoolUpCov") for d in DATASETS] + [number(V, "SxExtHUSTPoolUpCov"), number(V, "SxExtTongjiPoolUpCov")]
        + [number(V, "RvFleetEvOnePoolOnCov"), number(V, "RvFleetEvTwoPoolOnCov")])
right = ([number(V, f"SxLab{d}RoughUpCov") for d in DATASETS] + [number(V, "SxExtHUSTRoughUpCov"), number(V, "SxExtTongjiRoughUpCov")]
         + [number(V, "RvFleetEvOneProtCov"), number(V, "RvFleetEvTwoProtCov")])
el = ([ci(f"SxLab{d}PoolUpLo", f"SxLab{d}PoolUpHi", v) for d, v in zip(DATASETS, left)]
      + [ci("SxExtHUSTPoolUpLo", "SxExtHUSTPoolUpHi", left[7]), ci("SxExtTongjiPoolUpLo", "SxExtTongjiPoolUpHi", left[8]),
         ci("RvFleetEvOnePoolOnLo", "RvFleetEvOnePoolOnHi", left[9]), ci("RvFleetEvTwoPoolOnLo", "RvFleetEvTwoPoolOnHi", left[10])])
er = ([ci(f"SxLab{d}RoughUpLo", f"SxLab{d}RoughUpHi", v) for d, v in zip(DATASETS, right)]
      + [ci("SxExtHUSTRoughUpLo", "SxExtHUSTRoughUpHi", right[7]), ci("SxExtTongjiRoughUpLo", "SxExtTongjiRoughUpHi", right[8]),
         ci("RvFleetEvOneProtLo", "RvFleetEvOneProtHi", right[9]), ci("RvFleetEvTwoProtLo", "RvFleetEvTwoProtHi", right[10])])
x = np.arange(len(names))
w = 0.2
ek = dict(elinewidth=1.0, capsize=2.2, linestyle="none", zorder=4)
ax.errorbar(x - w, left, yerr=np.array(el).T, fmt="o", color=UPDATE, ecolor=UPDATE, markersize=6.5,
            markeredgecolor=INK, markeredgewidth=0.4, **ek)
ax.errorbar(x + w, right, yerr=np.array(er).T, fmt="D", color=OURS, ecolor=OURS, markersize=6,
            markeredgecolor=INK, markeredgewidth=0.4, **ek)
ax.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=1.1, zorder=3)
for b in (len(DATASETS) - 0.5, len(DATASETS) + 1.5):
    ax.axvline(b, color="#888888", linewidth=0.8, linestyle=":")
ax.set_xticks(x, names, rotation=35, ha="right")
ax.set_xlim(-0.6, len(names) - 0.4)
ax.set_ylim(50, 100)
ax.set_ylabel("Test coverage (%), axis from 50")
style(ax)
title(ax, "c", "Online update from two starts")
# group labels inside the panel, so the external and fleet qualifications are read with the points
for xc, txt in ((3.0, "Laboratory, left out of training\n(SOH)"),
                (len(DATASETS) + 0.5, "External*\nstart chosen\nafter HUST"),
                (len(DATASETS) + 2.5, "Fleet:\ncapacity\nlabel, not\nSOH")):
    ax.text(xc, 51.5, txt, ha="center", va="bottom", fontsize=8.3, color="#444444", style="italic",
            linespacing=1.05, zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))
fig.text(0.05, 0.048, "Laboratory datasets in (a) and (c): all cells, mean over three seeds (not the main split)",
         ha="left", va="bottom", fontsize=9, color=INK)
fig.text(0.05, 0.012, "*HUST, Tongji: roughness start from each cell's first window, chosen after the HUST test; "
         f"means over {V['SxExtHUSTHalves']} random halves of the cells",
         ha="left", va="bottom", fontsize=9.5, color=INK, fontweight="bold")

save(fig, OUT, "graphical_abstract")
