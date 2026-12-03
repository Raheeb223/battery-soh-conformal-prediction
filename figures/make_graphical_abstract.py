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

fig.text(0.05, 0.955, "Error-scale ratio diagnoses borrowed SOH intervals; "
         "an online update does most of the repair, a label-free start keeps it safe", fontsize=15, fontweight="bold", color=INK,
         va="top")
fig.text(0.05, 0.885, f"Conformal 90% SOH intervals: 7 laboratory datasets ({V['TotalCellsLoaded']} cells), "
         f"{V['FieldVehiclesTotal']} vehicles; external HUST ({V['XvCells']}) and Tongji ({V['XtCells']} cells), "
         "rule fixed first; *first-window start", fontsize=11.5, color="#555555", va="top")
fig.legend(handles=[Patch(color=OTHER, label="Fixed interval from other data"),
                    Patch(color=UPDATE, label="Same, updated online"),
                    Patch(color=OURS, label="Roughness start, updated online (this work)"),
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
ax = axes[0]
names = DATASETS + ["EV1", "EV2"]
vals = [number(V, f"RbLab{d}PoolCov") for d in DATASETS] + [number(V, "FnEvOneLabCov"), number(V, "FnEvTwoLabCov")]
x = np.arange(len(names))
ax.bar(x, vals, 0.62, color=OTHER, zorder=2)
labels(ax, x, vals)
ax.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=1.1, zorder=3)
ax.set_xticks(x, names, rotation=35, ha="right")
ax.set_xlim(-0.6, len(names) - 0.4)
coverage_axis(ax)
ax.set_ylabel("Test coverage (%)")
style(ax)
title(ax, "a", "Unseen population, interval from others")

# (b) coverage against the error-scale ratio
ax = axes[1]
t, xv, xt = output("transfer_law"), output("external_validation"), output("external_validation_tongji")
p = [q for q in t["pairs"] if q["kind"] != "predictor"]
ax.scatter([q["ratio"] for q in p], [q["coverage"] for q in p], s=9, color=NEUTRAL, zorder=2, linewidths=0)
ax.plot(t["curve"]["x"], t["curve"]["G"], color=INK, linewidth=2.0, zorder=3)
m = output("label_free_law_frozen")["guard_margin"]
for run in (xv["runs"][0], xt["runs"][0]):
    ext = [(run["q_label_free"] / run["q_own"], run["label_free"]["coverage"]),
           (run["q_label_free"] * m / run["q_own"], run["guarded"]["coverage"]),
           (run["q_pooled"] / run["q_own"], run["pooled"]["coverage"])]
    ax.scatter([e[0] for e in ext], [e[1] for e in ext], s=150, marker="*", color=OURS, edgecolors="white",
               linewidths=0.6, zorder=5)
ax.text(1.3, 25, f"{V['SlAllN']} transfers: median\n{V['RbCovMedian']}%, IQR {V['RbCovQLo']}–{V['RbCovQHi']}%;\n"
        f"{V['RvRelWithinTenUnsat']}% of unsaturated ones\nwithin 10 points: a\ndiagnostic, not a predictor",
        fontsize=9.5, color=INK,
        va="center")
ax.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=1.1, zorder=1)
ax.set_xscale("log")
ax.set_xlim(0.01, 100)
ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_locator(NullLocator())
coverage_axis(ax)
ax.set_xlabel("Error-scale ratio  $q_\\mathrm{source}/q_\\mathrm{target}$")
ax.set_ylabel("Test coverage (%)")
style(ax)
title(ax, "b", "The scale ratio diagnoses failure")

# (c) no labelled target cell: online update from the pooled start vs. from the roughness start
ax = axes[2]
names = DATASETS + ["HUST*", "Tongji*"]
left = [number(V, f"RbLab{d}PoolOnCov") for d in DATASETS] + [number(V, "RbHUSTPoolOnCov"), number(V, "RbTongjiPoolOnCov")]
right = [number(V, f"RbLab{d}ProtCov") for d in DATASETS] + [number(V, "RvHUSTProtCellCov"), number(V, "RvTongjiProtCellCov")]
x = np.arange(len(names))
w = 0.38
ax.bar(x - w / 2, left, w, color=UPDATE, zorder=2)
ax.bar(x + w / 2, right, w, color=OURS, zorder=2)
labels(ax, x + w / 2, right)
ax.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=1.1, zorder=3)
ax.axvline(len(names) - 2.5, color="#888888", linewidth=0.8, linestyle=":")
ax.set_xticks(x, names, rotation=35, ha="right")
ax.set_xlim(-0.6, len(names) - 0.4)
coverage_axis(ax)
ax.set_ylabel("Test coverage (%)")
style(ax)
title(ax, "c", "Label-free start, online update")

save(fig, OUT, "graphical_abstract")
