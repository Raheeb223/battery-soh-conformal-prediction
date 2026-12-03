"""
Figures of the what / why / how analyses, built from outputs/*.json and results_registry.json.

  study_design     the three research questions and how each is answered
  coverage_ci      WHAT: coverage per dataset with cell-bootstrap intervals, and interval score
  transfer_matrix  WHAT: coverage when calibrated on one dataset (row) and tested on another (column)
  scale_law        WHY: coverage against the error-scale ratio; history roughness against the own quantile
  gap_decomposition WHY: interval-score gap of an unseen dataset split into predictor and calibration
  recovery         HOW: coverage against the number of a cell's own measurements already seen
  label_free       HOW: half-width from history roughness without target labels; online start from it
  protocol         HOW: the calibration protocol as a decision chart
  online_starts    HOW: online update from the pooled and the roughness start, by population and over time

Run from the repository root:  python figures/make_revision_figures.py [--out DIR]
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from style import (DARK, DATASETS, FS, FS_SMALL, INK, LIGHT, MID, TEXT_WIDTH, coverage_axis, output,
                   output_dir, registry_values, save, setup, target_line)

EVS = ["EV1", "EV2"]
NINE = DATASETS + EVS


def plain(x, _):
    return f"{x:g}"


def coverage_ci(out):
    im = output("interval_metrics")["main"]
    x = np.arange(len(DATASETS))
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.35), gridspec_kw={"width_ratios": [1.25, 1]})
    for m, dx, face, label in (("pooled", -0.13, "white", "Pooled quantile"),
                               ("groupwise", 0.13, INK, "Own cells (groupwise)")):
        c = [im[d][m]["ci"] for d in DATASETS]
        y = np.array([v["coverage_all"] for v in c])
        lo, hi = np.array([v["lo"] for v in c]), np.array([v["hi"] for v in c])
        a.errorbar(x + dx, y, yerr=[y - lo, hi - y], fmt="o", color=INK, markerfacecolor=face, ecolor=INK,
                   elinewidth=0.8, capsize=2, markersize=3.8, label=label, clip_on=False, zorder=3)
        s = [im[d][m]["mean"]["interval_score"] for d in DATASETS]
        b.plot(x + dx, s, "o", color=INK, markerfacecolor=face, markersize=3.8)
    coverage_axis(a, 20, 20)
    target_line(a)
    n = [im[d]["groupwise"]["ci"]["n_distinct_cells"] for d in DATASETS]
    a.set_xticks(x, [f"{d}\n({k})" for d, k in zip(DATASETS, n)])
    b.set_xticks(x, DATASETS, rotation=35)
    a.tick_params(axis="x", labelsize=6.0)
    b.tick_params(axis="x", labelsize=6.0)
    a.set_ylabel("Test coverage (%)")
    b.set_yscale("log")
    b.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
    b.yaxis.set_major_formatter(FuncFormatter(plain))
    b.yaxis.set_minor_locator(NullLocator())
    b.set_ylabel("Interval score (SOH points)")
    a.set_title("(a) Coverage", loc="left", pad=14)
    b.set_title("(b) Interval score (lower is better)", loc="left", pad=14)
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.4, columnspacing=0.9,
             borderaxespad=0.1, fontsize=6.0)
    fig.subplots_adjust(wspace=0.32)
    save(fig, out, "coverage_ci")


def transfer_matrix(out):
    t = output("transfer_law")
    m = np.array([[t["matrix9"][a][b] for b in NINE] for a in NINE], float)
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH * 0.86, 3.2))
    under = np.clip((90 - m) / 90, 0, 1)
    ax.imshow(1 - 0.85 * under, cmap="gray", vmin=0, vmax=1, aspect="auto")
    for i in range(len(NINE)):
        for j in range(len(NINE)):
            v = m[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.8,
                    color="white" if under[i, j] > 0.45 else INK,
                    fontweight="bold" if i == j else "normal",
                    style="italic" if v > 97.5 and i != j else "normal")
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.1))
    ax.axhline(6.5, color=INK, linewidth=0.8)
    ax.axvline(6.5, color=INK, linewidth=0.8)
    ax.set_xticks(range(9), NINE)
    ax.set_yticks(range(9), NINE)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Tested on")
    ax.set_ylabel("Calibrated on")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out, "transfer_matrix")


def scale_law(out):
    t = output("transfer_law")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})
    styles = (("dataset", "o", 2.2, MID, "none", "dataset to dataset"),
              ("condition", "^", 2.8, "white", INK, "operating condition"),
              ("field", "s", 2.8, LIGHT, INK, "laboratory / fleet"),
              ("unseen", "D", 3.2, INK, INK, "unseen dataset"))
    for kind, mk, ms, face, edge, label in styles:
        p = [q for q in t["pairs"] if q["kind"] == kind]
        a.plot([q["ratio"] for q in p], [q["coverage"] for q in p], mk, markersize=ms, markerfacecolor=face,
               markeredgecolor=edge, markeredgewidth=0.5, linestyle="none", label=label, clip_on=False,
               zorder=2 if kind == "dataset" else 3)
    margin = output("label_free_law_frozen")["guard_margin"]

    def external_points(x):
        """Ratio (geometric mean) and coverage (mean) over all random halves, for the three fixed half-widths."""
        pts = []
        for m, num in (("label_free", lambda r: r["q_label_free"]), ("guarded", lambda r: r["q_label_free"] * margin),
                       ("pooled", lambda r: r["q_pooled"])):
            rho = np.exp(np.mean([np.log(num(r) / r["q_own"]) for r in x["runs"]]))
            pts.append((rho, np.mean([r[m]["coverage"] for r in x["runs"]])))
        return pts

    xv = output("external_validation")
    ext = external_points(xv)
    a.plot([e[0] for e in ext], [e[1] for e in ext], "*", markersize=6.5, markerfacecolor="white",
           markeredgecolor=INK, markeredgewidth=0.7, linestyle="none", label="external (HUST)", zorder=5,
           clip_on=False)
    xt = output("external_validation_tongji")
    ext2 = external_points(xt)
    a.plot([e[0] for e in ext2], [e[1] for e in ext2], "*", markersize=6.5, markerfacecolor=MID,
           markeredgecolor=INK, markeredgewidth=0.7, linestyle="none", label="external (Tongji)", zorder=5,
           clip_on=False)
    a.plot(t["curve"]["x"], t["curve"]["G"], color=INK, linewidth=1.2, label="common curve $G$", zorder=4)
    a.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=0.7)
    a.axvline(1, color=INK, linestyle=":", linewidth=0.7)
    a.set_xscale("log")
    a.set_xlim(0.004, 130)
    a.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    a.xaxis.set_major_formatter(FuncFormatter(plain))
    a.xaxis.set_minor_locator(NullLocator())
    coverage_axis(a, 0, 20)
    a.set_xlabel("Error-scale ratio $\\rho=q_\\mathrm{source}/q_\\mathrm{target}$")
    a.set_ylabel("Coverage on the target (%)")
    a.set_title("(a) Coverage follows the ratio", loc="left", pad=4)
    a.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.1, fontsize=6.0, labelspacing=0.3)

    tab = t["scale_table"]
    x = np.array([tab[d]["mean_step"] for d in NINE])
    y = np.array([tab[d]["q_model"] for d in NINE])
    k = np.polyfit(np.log(x), np.log(y), 1)
    g = np.geomspace(x.min() * 0.7, x.max() * 1.4, 50)
    b.plot(g, np.exp(np.polyval(k, np.log(g))), color=MID, linewidth=0.9, zorder=1)
    hx, hy = 100 * xv["summary"]["noise"], 100 * np.mean([r["q_own"] for r in xv["runs"]])
    xt = output("external_validation_tongji")
    g2 = np.geomspace(hx * 0.8, x.min() * 0.7, 20)
    b.plot(g2, np.exp(np.polyval(k, np.log(g2))), color=MID, linewidth=0.9, linestyle=(0, (2, 1.5)), zorder=1)
    b.plot(hx, hy, "*", markersize=7, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.7)
    b.annotate("HUST (external)", (hx, hy), xytext=(-6, -11), textcoords="offset points", fontsize=6.0)
    tx, ty = 100 * xt["summary"]["noise"], 100 * np.mean([r["q_own"] for r in xt["runs"]])
    b.plot(tx, ty, "*", markersize=7, markerfacecolor=MID, markeredgecolor=INK, markeredgewidth=0.7)
    b.annotate("Tongji (external)", (tx, ty), xytext=(6, -3), textcoords="offset points", fontsize=6.0)
    off = {"MIT": (3, 4), "RWTH": (4, 2), "XJTU": (3, -8), "BIT": (-16, -2), "CALCE": (4, -7), "Oxford": (3, -8),
           "NASA": (4, 2), "EV1": (-5, 5), "EV2": (-15, -8)}
    for d, u, v in zip(NINE, x, y):
        b.plot(u, v, "s" if d in EVS else "o", color=INK, markerfacecolor=LIGHT if d in EVS else INK, markersize=3.4,
               markeredgewidth=0.6)
        b.annotate(d, (u, v), xytext=off[d], textcoords="offset points", fontsize=6.0)
    b.set_xscale("log")
    b.set_yscale("log")
    for axis, ticks in ((b.xaxis, [0.01, 0.1, 1]), (b.yaxis, [0.03, 0.1, 0.3, 1, 3, 10])):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(plain))
        axis.set_minor_locator(NullLocator())
    b.set_xlabel("Roughness, mean $|\\Delta$SOH$|$ (points)")
    b.set_ylabel("Own 90% quantile (points)")
    b.set_title("(b) What sets the scale", loc="left", pad=4)
    fig.subplots_adjust(wspace=0.33, left=0.08, right=0.98, bottom=0.17)
    save(fig, out, "scale_law")


def gap_decomposition(out):
    tr = output("lodo_transfer_summary")
    fi = output("interval_metrics")["field"]
    rows = []
    for d in DATASETS[:5]:
        g = tr[d]["decomposition"]
        rows.append((d, tr[d]["main"]["interval_score"], g["model"], g["calibration"]))
    for e in EVS:
        v = {k: fi[e][k]["per_split"]["42"]["interval_score"] for k in ("field_model/own", "lab_model/own",
                                                                        "lab_model/lab_quantile")}
        rows.append((e, v["field_model/own"], v["lab_model/own"] - v["field_model/own"],
                     v["lab_model/lab_quantile"] - v["lab_model/own"]))
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.1))
    y = np.arange(len(rows))[::-1]
    for yi, (d, base, model, cal) in zip(y, rows):
        tot = base + model + cal
        left = 0
        for v, face, hatch in ((base, "white", None), (model, MID, None), (cal, "white", "/////")):
            ax.barh(yi, 100 * v / tot, 0.62, left=left, facecolor=face, edgecolor=INK, linewidth=0.6, hatch=hatch)
            left += 100 * v / tot
        ax.text(101.5, yi, f"{tot:.2f}" if tot < 10 else f"{tot:.1f}", va="center", fontsize=6.5, clip_on=False)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the interval score of the transferred interval (%)")
    h = [Rectangle((0, 0), 1, 1, facecolor=f, edgecolor=INK, linewidth=0.6, hatch=t)
         for f, t in (("white", None), (MID, None), ("white", "/////"))]
    ax.legend(h, ["trained and calibrated on the target", "added by the prediction model", "added by the calibration"],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.4, columnspacing=1.0,
              borderaxespad=0.2)
    save(fig, out, "gap_decomposition")


def recovery(out):
    on = output("online_calibration")
    bins = on["settings"]["bins"]
    names = [(d, on["unseen_all"][d]) for d in DATASETS if d != "NASA" and d in on["unseen_all"]]
    names += [(e, on["field"][e]) for e in EVS]
    mid = [0.5 * (p + min(q, p * 1.5 + 5)) for p, q in zip(bins[:-1], bins[1:])]
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 2.9), sharey=True, sharex=True)
    for ax, (d, v) in zip(axes.flat, names):
        for m, kw in (("transferred", dict(color=MID, linestyle=(0, (3, 2)), marker="o", markersize=2.0,
                                           label="transferred, fixed")),
                      ("own_cells", dict(color=INK, linestyle=":", marker=None, label="target's own cells, fixed")),
                      ("tracking", dict(color=INK, linestyle="-", marker="o", markersize=2.4,
                                        label="transferred, updated online"))):
            y = [a for a in v[m]["recovery"]]
            k = [i for i, a in enumerate(y) if a is not None]
            ax.plot([mid[i] for i in k], [y[i] for i in k], linewidth=0.9, clip_on=False, **kw)
        ax.axhline(90, color=INK, linewidth=0.5, linestyle=(0, (4, 2)), zorder=1)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([3, 10, 30, 100, 300]))
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.xaxis.set_minor_locator(NullLocator())
        coverage_axis(ax, 0, 20)
        ax.set_title(d, pad=2, fontsize=FS_SMALL)
        ax.tick_params(labelsize=6)
    for ax in axes[1]:
        ax.set_xlabel("Own measurements seen", fontsize=FS_SMALL)
    for ax in axes[:, 0]:
        ax.set_ylabel("Coverage (%)", fontsize=FS_SMALL)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    fig.subplots_adjust(top=0.85, hspace=0.35, wspace=0.12)
    save(fig, out, "recovery")


def box(ax, x, y, w, h, text, size=FS_SMALL, face="white", weight="normal", align="center", lw=0.7):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=INK, linewidth=lw))
    tx = x + w / 2 if align == "center" else x + 1.2
    ax.text(tx, y + h / 2, text, fontsize=size, ha="center" if align == "center" else "left", va="center",
            fontweight=weight, linespacing=1.3)


def arrow(ax, p, q, text=None, dx=0.8, ha="left"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color=INK,
                                 shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2, text, fontsize=6.4, va="center", ha=ha, style="italic")


def study_design(out):
    v = registry_values()
    fig = plt.figure(figsize=(TEXT_WIDTH, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    box(ax, 0.5, 49.5, 99, 9.5,
        f"Seven laboratory datasets ({v['TotalCellsLoaded']} cells) and one vehicle fleet "
        f"({v['FieldVehiclesTotal']} vehicles), split by cell or vehicle\n"
        "one fixed predictor of the next SOH value; interval $\\hat{y}\\pm q$, 90% target\n"
        f"external tests: HUST ({v['XvCells']} LFP cells), Tongji ({v['XtCells']} NCA/NCM cells); rule locked before "
        "their data were opened",
        face=LIGHT, size=6.9)
    cols = [("WHAT happens?  (Sec. 3.1)", ["between laboratory datasets", "between operating conditions",
                                           "to a dataset unseen in training", "from laboratory to vehicle fleet"],
             f"Calibrated elsewhere, a 90% interval\ncovers a median of {v['RbCovMedian']}%,\n"
             f"interquartile range {v['RbCovQLo']}–{v['RbCovQHi']}%"),
            ("WHY?  (Sec. 3.2)", ["ratio of error scales", "history roughness sets the scale",
                                  "when roughness stands for the error", "predictor or calibration?"],
             f"True ratio: {v['FvOrGWithinTen']}% of unsaturated\ntransfers within 10 points;"
             f" estimated\nfrom roughness: {v['FvReGWithinTen']}%; it flags\n{v['FvReGSensCv']}% of those below 80%"),
            ("HOW?  (Sec. 3.3–3.5)", ["six label-free starts, updated", "multipliers and the width cost",
                                      "external tests and the fleet", "horizons, rare outcomes, decisions"],
             f"Roughness start + update: all {v['FvLabRoughUpNinetyN']} left-out\ndatasets ≥90% at "
             f"{v['FvLabRoughUpISRel']}× own-cell score;\nprespecified HUST {v['SxExtHUSTPreGuardUpCov']}%, "
             f"Tongji {v['SxExtTongjiPreGuardUpCov']}%;\nfleet {v['RvFleetEvOneProtCov']}% and {v['RvFleetEvTwoProtCov']}%")]
    w = 31.6
    for i, (head, items, ans) in enumerate(cols):
        x = 0.5 + i * (w + 2.1)
        arrow(ax, (x + w / 2, 49.5), (x + w / 2, 45.8))
        box(ax, x, 40.2, w, 5.6, head, size=8.2, weight="bold", face="white")
        ax.add_patch(Rectangle((x, 16.0), w, 24.2, facecolor="white", edgecolor=INK, linewidth=0.7))
        for k, it in enumerate(items):
            ax.text(x + 1.6, 37.4 - k * 4.7, f"({'abc'[i]}{k + 1})  {it}", fontsize=7.0, va="center")
        arrow(ax, (x + w / 2, 16.0), (x + w / 2, 11.8))
        box(ax, x, 1.0, w, 10.8, ans, size=7.0, face=LIGHT)
    save(fig, out, "study_design")


def protocol(out):
    fig = plt.figure(figsize=(TEXT_WIDTH, 3.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")
    box(ax, 14, 58.5, 72, 6.5, "Fix the predictor. Express errors and intervals in SOH points.", size=7.4, face=LIGHT)
    arrow(ax, (50, 58.5), (50, 54.8))
    box(ax, 14, 48.0, 72, 6.8, "How many cells (vehicles) of the target population have measured SOH?", size=7.4,
        weight="bold")
    w = 31.0
    xs = [0.5, 34.5, 68.5]
    heads = ["none", "one to about nine", "about ten or more"]
    body = ["Start each cell from its\nroughness half-width (first\ninput window, with the margin);\nits first forecasts are conservative",
            "Own-cell quantile, checked with\nthe budget sweep; a curve below\nthe target means cells from the\nmissing conditions are needed",
            "Own-cell quantile; with at least\nnine cells the hierarchical version\nkeeps a finite-sample guarantee\nfor a new cell"]
    for x, h, b in zip(xs, heads, body):
        arrow(ax, (x + w / 2, 48.0), (x + w / 2, 43.4))
        box(ax, x, 38.2, w, 5.2, h, size=7.4, face=LIGHT, weight="bold")
        box(ax, x, 22.4, w, 15.8, b, size=6.9)
        arrow(ax, (x + w / 2, 22.4), (x + w / 2, 18.2))
    box(ax, 0.5, 10.8, 99, 7.4, "In operation: update every cell's half-width online from its own errors, "
        "and flag cells whose\nroughness lies outside the range of the source datasets (the rule is then extrapolated)",
        size=7.2, face=LIGHT)
    arrow(ax, (50, 10.8), (50, 7.2))
    box(ax, 0.5, 0.6, 99, 6.6, "Coverage correct but intervals too wide: the predictor is the limit. "
        "Fine-tune it on labelled target cells.", size=7.2)
    save(fig, out, "protocol")


def label_free(out):
    """(a) coverage of label-free half-widths per group, each group held out; (b) online start."""
    lf, ns, xv = output("label_free_transfer"), output("noise_start_online"), output("external_validation")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
    xt = output("external_validation_tongji")
    groups = NINE + ["HUST", "Tongji"]
    meth = (("pooled", "pooled (no target labels)", "white", INK),
            ("label_free", "history roughness", MID, INK),
            ("guarded", "history roughness, with margin", INK, INK),
            ("own", "own labelled cells", LIGHT, INK))
    xs = np.arange(len(groups))
    wd = 0.2
    for i, (m, lab, face, edge) in enumerate(meth):
        ext = {"HUST": xv, "Tongji": xt}
        vals = [ext[g]["summary"][m]["coverage"] if g in ext else lf["per_group"][g][m] for g in groups]
        a.bar(xs + (i - 1.5) * wd, vals, wd, color=face, edgecolor=edge, linewidth=0.4, label=lab)
    a.axvline(len(groups) - 2.5, color=INK, linewidth=0.5, linestyle=":")
    target_line(a, label=False)
    a.set_xticks(xs)
    a.set_xticklabels([g + "*" if g in ("HUST", "Tongji") else g for g in groups], rotation=35, ha="right",
                      fontsize=6.0)
    coverage_axis(a, 0, 20)
    a.set_ylabel("Coverage on test cells (%)")
    a.set_title("(a) Half-width without target labels", loc="left", pad=4)
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.06, 1.0), fontsize=6.0, ncol=4, handlelength=1.0,
               columnspacing=0.9, frameon=False)
    centers = np.array([2.5, 7.5, 15, 25, 40, 62.5, 87.5, 125, 175])
    for m, lab, ls in (("pooled_track", "online, pooled start", (0, (3, 1.5))),
                       ("noise_track", "online, roughness start", "-"),
                       ("pooled_fixed", "pooled, fixed", ":")):
        curves = np.array([[np.nan if c is None else c for c in ns["per_dataset"][d][m]["recovery"][:9]]
                           for d in DATASETS], float)
        b.plot(centers, np.nanmean(curves, 0), color=INK, linestyle=ls, linewidth=1.0, marker="o", markersize=2.2,
               label=lab)
    target_line(b)
    b.set_xscale("log")
    b.xaxis.set_major_locator(FixedLocator([3, 10, 30, 100]))
    b.xaxis.set_major_formatter(FuncFormatter(plain))
    b.xaxis.set_minor_locator(NullLocator())
    coverage_axis(b, 0, 20)
    b.set_xlabel("Own measurements already seen")
    b.set_ylabel("Coverage (%)")
    b.set_title("(b) Online, seven unseen datasets", loc="left", pad=4)
    b.legend(loc="lower right", fontsize=5.6, handlelength=2.0, borderaxespad=0.2)
    fig.subplots_adjust(wspace=0.3, left=0.07, right=0.99, bottom=0.17, top=0.83)
    save(fig, out, "label_free")


def online_starts(out):
    """(a) coverage per population, online update from the pooled and from the roughness start, with 95%
    whole-cell bootstrap intervals; (b) mean over the seven left-out datasets against the number of a cell's
    own measurements already seen."""
    v = registry_values()
    num = lambda k: float(v[k])  # noqa: E731
    rows = ([(d, f"SxLab{d}PoolUp", f"SxLab{d}RoughUp") for d in DATASETS]
            + [("HUST*", "SxExtHUSTPoolUp", "SxExtHUSTRoughUp"), ("Tongji*", "SxExtTongjiPoolUp", "SxExtTongjiRoughUp"),
               ("EV1", "RvFleetEvOnePoolOn", "RvFleetEvOneProt"), ("EV2", "RvFleetEvTwoPoolOn", "RvFleetEvTwoProt")])
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(rows))
    for j, (dx, mk, face, ms, label) in enumerate(((-0.17, "o", "white", 3.4, "pooled start, updated"),
                                                   (0.17, "D", INK, 3.0, "roughness start with margin, updated"))):
        y = np.array([num(r[1 + j] + "Cov") for r in rows])
        lo = np.array([num(r[1 + j] + "Lo") for r in rows])
        hi = np.array([num(r[1 + j] + "Hi") for r in rows])
        a.errorbar(x + dx, y, yerr=[y - lo, hi - y], fmt=mk, color=INK, markerfacecolor=face, markersize=ms,
                   markeredgewidth=0.6, ecolor=INK, elinewidth=0.6, capsize=1.5, label=label, zorder=3)
    for s in (len(DATASETS) - 0.5, len(DATASETS) + 1.5):
        a.axvline(s, color=MID, linewidth=0.5, linestyle=":")
    a.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=0.6, zorder=1)
    a.set_xticks(x, [r[0] for r in rows], rotation=35, ha="right", fontsize=6.0)
    a.set_xlim(-0.6, len(rows) - 0.4)
    a.set_ylim(70, 100)
    a.yaxis.set_major_locator(FixedLocator([70, 75, 80, 85, 90, 95, 100]))
    a.set_ylabel("Coverage on test cells (%)")
    a.set_title("(a) Updated online, by population", loc="left", pad=4)
    a.legend(loc="lower left", fontsize=5.8, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3)

    ns = output("noise_start_online")
    centers = np.array([2.5, 7.5, 15, 25, 40, 62.5, 87.5, 125, 175])
    for m, lab, ls, mk, face in (("noise_track", "roughness start, updated", "-", "D", INK),
                                 ("pooled_track", "pooled start, updated", (0, (3, 1.5)), "o", "white"),
                                 ("pooled_fixed", "pooled, fixed", ":", "s", MID)):
        curves = np.array([[np.nan if c is None else c for c in ns["per_dataset"][d][m]["recovery"][:9]]
                           for d in DATASETS], float)
        b.plot(centers, np.nanmean(curves, 0), color=INK, linestyle=ls, linewidth=0.9, marker=mk, markersize=2.6,
               markerfacecolor=face, markeredgewidth=0.5, label=lab)
    b.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=0.6, zorder=1)
    b.set_xscale("log")
    b.xaxis.set_major_locator(FixedLocator([3, 10, 30, 100]))
    b.xaxis.set_major_formatter(FuncFormatter(plain))
    b.xaxis.set_minor_locator(NullLocator())
    coverage_axis(b, 0, 20)
    b.set_xlabel("Own measurements already seen")
    b.set_ylabel("Coverage (%)")
    b.set_title("(b) Seven left-out datasets, over time", loc="left", pad=4)
    b.legend(loc="lower right", fontsize=5.6, handlelength=2.0, borderaxespad=0.2, labelspacing=0.3)
    fig.subplots_adjust(wspace=0.3, left=0.08, right=0.99, bottom=0.2, top=0.9)
    save(fig, out, "online_starts")


def relation_accuracy(out):
    """(a) coverage predicted by G (target left out) against measured, all transfers; (b) cumulative share of
    the unsaturated transfers within a given error, for G and for assuming the nominal 90%."""
    pts = output("review_round3")["relation_accuracy"]["points"]
    p = np.array([q["predicted"] for q in pts])
    y = np.array([q["observed"] for q in pts])
    uns = (y > 1) & (y < 99)
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.55), gridspec_kw={"width_ratios": [1.15, 1]})
    g = np.linspace(0, 100, 2)
    a.fill_between(g, g - 10, g + 10, color=LIGHT, linewidth=0, zorder=0, label="within 10 points")
    a.plot(g, g, color=INK, linewidth=0.8, zorder=1)
    a.plot(p[~uns], y[~uns], "o", markersize=2.2, markerfacecolor="white", markeredgecolor=MID, markeredgewidth=0.5,
           linestyle="none", label="saturated (≤1% or ≥99%)", zorder=2)
    a.plot(p[uns], y[uns], "o", markersize=2.2, markerfacecolor=INK, markeredgecolor=INK, markeredgewidth=0.3,
           linestyle="none", label="unsaturated", zorder=3)
    for ax_line in (a.axhline, a.axvline):
        ax_line(80, color=INK, linestyle=":", linewidth=0.6)
    a.set_xlim(-2, 102)
    a.set_ylim(-2, 102)
    a.set_aspect("equal")
    a.set_xlabel("Coverage predicted by $G$ (%)")
    a.set_ylabel("Measured coverage (%)")
    a.set_title("(a) Predicted against measured", loc="left", pad=4)
    a.legend(loc="upper left", fontsize=5.8, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.3)
    e = np.sort(np.abs(y - p)[uns])
    n = np.sort(np.abs(y - 90)[uns])
    k = np.arange(1, len(e) + 1) / len(e) * 100
    b.step(e, k, where="post", color=INK, linewidth=1.0, label="scale-ratio relation $G$")
    b.step(n, k, where="post", color=MID, linewidth=1.0, linestyle=(0, (3, 1.5)), label="assume nominal 90%")
    for x in (5, 10):
        b.axvline(x, color=INK, linestyle=":", linewidth=0.6)
    b.set_xscale("log")
    b.set_xlim(0.1, 100)
    b.xaxis.set_major_locator(FixedLocator([0.1, 1, 5, 10, 100]))
    b.xaxis.set_major_formatter(FuncFormatter(plain))
    b.xaxis.set_minor_locator(NullLocator())
    coverage_axis(b, 0, 20)
    b.set_xlabel("Absolute error of predicted coverage (points)")
    b.set_ylabel("Unsaturated transfers (%)")
    b.set_title(f"(b) Cumulative error, {int(uns.sum())} unsaturated", loc="left", pad=4)
    b.legend(loc="upper left", fontsize=5.8, handlelength=2.0, borderaxespad=0.2)
    fig.subplots_adjust(wspace=0.32, left=0.08, right=0.98, bottom=0.17)
    save(fig, out, "relation_accuracy")


def diagnostic(out):
    """(a) measured coverage against the realistic ratio q_source / q_hat_target, with the curve G; (b) coverage
    predicted from that ratio against measured; (c) cumulative error on unsaturated transfers: G with the
    true target quantile, G with the roughness estimate, and assuming the nominal 90%."""
    D = output("review_round5")["diagnostic"]
    pts = D["points"]
    rh = np.array([q["rho_hat"] for q in pts])
    y = np.array([q["coverage"] for q in pts])
    pr = np.array([q["pred_realistic"] for q in pts])
    po = np.array([q["pred_oracle"] for q in pts])
    uns = (y > 1) & (y < 99)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.35), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    a.plot(rh[~uns], y[~uns], "o", markersize=2.0, markerfacecolor="white", markeredgecolor=MID,
           markeredgewidth=0.5, linestyle="none", label="saturated", zorder=2)
    a.plot(rh[uns], y[uns], "o", markersize=2.0, color=INK, linestyle="none", label="unsaturated", zorder=3)
    a.plot(D["curve"]["x"], D["curve"]["G"], color=INK, linewidth=1.2, zorder=4, label="$G$")
    a.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=0.6)
    a.set_xscale("log")
    a.set_xlim(0.003, 300)
    a.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    a.xaxis.set_major_formatter(FuncFormatter(plain))
    a.xaxis.set_minor_locator(NullLocator())
    coverage_axis(a, 0, 20)
    a.set_xlabel(r"$q_\mathrm{source}/\hat q_\mathrm{target}$ (roughness)")
    a.set_ylabel("Measured coverage (%)")
    a.set_title("(a) Realistic ratio", loc="left", pad=4)
    a.legend(loc="lower right", fontsize=5.6, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
    g = np.linspace(0, 100, 2)
    b.fill_between(g, g - 10, g + 10, color=LIGHT, linewidth=0, zorder=0)
    b.plot(g, g, color=INK, linewidth=0.8, zorder=1)
    b.plot(pr[~uns], y[~uns], "o", markersize=2.0, markerfacecolor="white", markeredgecolor=MID,
           markeredgewidth=0.5, linestyle="none", zorder=2)
    b.plot(pr[uns], y[uns], "o", markersize=2.0, color=INK, linestyle="none", zorder=3)
    for ax_line in (b.axhline, b.axvline):
        ax_line(80, color=INK, linestyle=":", linewidth=0.6)
    b.set_xlim(-2, 102)
    b.set_ylim(-2, 102)
    b.set_aspect("equal")
    b.set_xlabel("Predicted from realistic ratio (%)")
    b.set_ylabel("Measured coverage (%)")
    b.set_title("(b) Predicted against measured", loc="left", pad=4)
    k = np.arange(1, uns.sum() + 1) / uns.sum() * 100
    for v, lab, ls, col in ((po, "$G$, true target quantile", "-", INK),
                            (pr, "$G$, roughness estimate", (0, (5, 1.5)), INK),
                            (np.full(len(y), 90.0), "assume nominal 90%", (0, (2, 1.5)), MID)):
        c.step(np.sort(np.abs(y - v)[uns]), k, where="post", color=col, linestyle=ls, linewidth=1.0, label=lab)
    c.axvline(10, color=INK, linestyle=":", linewidth=0.6)
    c.set_xscale("log")
    c.set_xlim(0.1, 100)
    c.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    c.xaxis.set_major_formatter(FuncFormatter(plain))
    c.xaxis.set_minor_locator(NullLocator())
    coverage_axis(c, 0, 20)
    c.set_xlabel("Absolute error (points)")
    c.set_ylabel("Unsaturated transfers (%)")
    c.set_title(f"(c) Error, {int(uns.sum())} unsaturated", loc="left", pad=4)
    c.legend(loc="upper left", fontsize=5.4, handlelength=1.8, borderaxespad=0.2, labelspacing=0.25)
    fig.subplots_adjust(wspace=0.42, left=0.07, right=0.99, bottom=0.2)
    save(fig, out, "diagnostic")


def decision_cost(out):
    """Expected cost per cell, r x (share of cells acted on late) + (share of service given up), against r."""
    D = output("review_round5")["decisions"]
    r = np.array(D["ratios"])
    names = {"pooled_fixed": ("pooled, fixed", MID, (0, (2, 1.5))), "pooled_track": ("pooled start, online", MID, "-"),
             "noise_fixed": ("roughness start, fixed", INK, (0, (2, 1.5))),
             "noise_track": ("roughness start, online", INK, "-"), "own_cells": ("own cells", DARK, (0, (5, 1.5)))}
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.4))
    for ax, (t, title) in zip(axes, (("derate_85", "(a) Derating, 85%"), ("replace_80", "(b) Replacement, 80%"))):
        for m, (lab, col, ls) in names.items():
            ax.plot(r, D[t]["cost"][m], color=col, linestyle=ls, linewidth=1.0, label=lab)
        be = D[t]["break_even_protocol_vs_pooled_update"]
        if be:
            ax.axvline(be, color=INK, linestyle=":", linewidth=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.set_xlabel("Cost ratio $r$ (late action : lost service)")
        ax.set_ylabel("Expected cost per cell")
        ax.set_title(title, loc="left", pad=4)
    axes[0].legend(loc="upper left", fontsize=5.6, handlelength=1.8, borderaxespad=0.2, labelspacing=0.25)
    fig.subplots_adjust(wspace=0.3, left=0.08, right=0.99, bottom=0.2)
    save(fig, out, "decision_cost")


def frontier(out):
    """Mean and worst-dataset coverage against the interval score over own cells, seven datasets left out."""
    fr = output("review_round3")["laboratory"]["frontier"]
    rb = output("review_baselines")["laboratory_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.75), sharex=True)
    starts = (("1.0", "1×", (0, (1, 1.2))), ("1.5", "1.5×", (0, (3, 1.5))), ("2.0", "2×", (0, (5, 1.5))),
              ("3.0", "3×", (0, (6, 1.5, 1, 1.5))), ("margin", "margin", "-"))
    named = [("margin|0.1", "protocol", "*", 7.5, INK), ("margin|aci", "ACI", "D", 3.6, INK),
             ("margin|own_history", "own history", "s", 3.4, INK), ("pooled|0.1", "pooled start, online", "^", 3.8, INK),
             ("own|fixed", "own cells (labels)", "o", 3.8, "white")]
    other = [(rb["normalized"], "normalized", "v"), (rb["weighted"], "weighted", "<")]
    pers = (rb["persistence_protocol"]["coverage"], rb["persistence_protocol"]["min"],
            rb["persistence_protocol_is_over_network_own"])
    for ax, key, lab in ((axes[0], "coverage", "Mean coverage (%)"), (axes[1], "min", "Worst dataset (%)")):
        for s, name, ls in starts:
            ks = [f"{s}|{e}" for e in ("0.05", "0.1", "0.2", "0.4")]
            ax.plot([fr[k]["is_over_own"] for k in ks], [fr[k][key] for k in ks], color=MID, linestyle=ls,
                    linewidth=0.8, marker="o", markersize=1.8, label=f"start {name}, step 0.05–0.4" if ax is axes[0] else None)
        for k, name, mk, ms, face in named:
            ax.plot(fr[k]["is_over_own"], fr[k][key], mk, markersize=ms, markerfacecolor=face if face != INK else INK,
                    markeredgecolor=INK, markeredgewidth=0.6, linestyle="none", label=name if ax is axes[0] else None,
                    zorder=5)
        for v, name, mk in other:
            ax.plot(v["is_over_own"], v[key], mk, markersize=3.6, markerfacecolor="white", markeredgecolor=INK,
                    markeredgewidth=0.6, linestyle="none", label=name if ax is axes[0] else None, zorder=4)
        ax.plot(pers[2], pers[0 if key == "coverage" else 1], "P", markersize=4, markerfacecolor=LIGHT, markeredgecolor=INK,
                markeredgewidth=0.6, linestyle="none", label="persistence, protocol" if ax is axes[0] else None, zorder=4)
        ax.axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=0.6)
        ax.set_ylabel(lab)
        ax.set_xlabel("Interval score over own cells")
    for ax, key in ((axes[0], "coverage"), (axes[1], "min")):
        ax.set_xlim(0.85, 1.62)
        ax.annotate(f"weighted: {rb['weighted'][key]:.1f}% at {rb['weighted']['is_over_own']:.2f} " + r"$\rightarrow$",
                    (1.61, 0.04), xycoords=("data", "axes fraction"), ha="right", va="bottom", fontsize=5.6)
    axes[0].set_ylim(78, 96)
    axes[1].set_ylim(60, 92)
    axes[0].set_title("(a) Mean over seven datasets", loc="left", pad=4)
    axes[1].set_title("(b) Worst dataset", loc="left", pad=4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=5.6, handlelength=2.2,
               columnspacing=0.9, frameon=False)
    fig.subplots_adjust(wspace=0.28, left=0.08, right=0.98, bottom=0.15, top=0.72)
    save(fig, out, "frontier")


def multiplier_frontier(out):
    """Every label-free start times a constant k, updated online: worst dataset and cells below 80% against the
    interval score over own cells, seven datasets left out of training."""
    R = output("review_round6")
    S = R["laboratory"]["summary"]
    cv = R["cv_multiplier"]
    lines = (("pooled", "pooled", (0, (1, 1.2)), "^"), ("balanced", "balanced", (0, (5, 1.5)), "s"),
             ("normalized", "normalized", "-", "v"), ("rough", "roughness, no margin", (0, (6, 1.5, 1, 1.5)), "o"))
    ks = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.75), sharex=True)
    for ax, key, lab in ((axes[0], "min", "Worst dataset (%)"), (axes[1], "cells_below80", "Cells below 80%")):
        for w, name, ls, mk in lines:
            pts = [S[f"sweep|{w}|{k:g}"] for k in ks]
            ax.plot([p["is_over_own"] for p in pts], [p[key] for p in pts], color=MID, linestyle=ls, linewidth=0.8,
                    marker=mk, markersize=2.2, label=f"{name} × k" if ax is axes[0] else None)
            ax.annotate(f"{ks[-1]:g}×", (pts[-1]["is_over_own"], pts[-1][key]), textcoords="offset points",
                        xytext=(3, 0), fontsize=5.2, va="center")
            if key == "min":
                ax.plot(cv[w]["is_over_own"], cv[w]["min"], mk, markersize=3.8, markerfacecolor="white",
                        markeredgecolor=INK, markeredgewidth=0.7, linestyle="none", zorder=5,
                        label=None)
        p = S["protocol|update"]
        ax.plot(p["is_over_own"], p[key], "*", markersize=7.5, color=INK, linestyle="none", zorder=6,
                label="roughness start with margin (protocol)" if ax is axes[0] else None)
        b = S["balanced_margin|update"]
        ax.annotate(f"balanced with margin: {b[key]:.0f}{'%' if key == 'min' else ''} at {b['is_over_own']:.2f} "
                    + r"$\rightarrow$", (0.98, 0.04 if key == "min" else 0.93), xycoords="axes fraction", ha="right",
                    va="bottom", fontsize=5.6)
        ax.set_ylabel(lab)
        ax.set_xlabel("Interval score over own cells")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if round(v, 1) in (0.9, 1.5, 2.0) else ""))
    axes[0].axhline(90, color=INK, linestyle=(0, (4, 2)), linewidth=0.6)
    axes[0].plot([], [], "o", markersize=3.8, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.7,
                 linestyle="none", label="k chosen on the other six datasets")
    axes[0].set_title("(a) Worst of seven datasets", loc="left", pad=4)
    axes[1].set_title("(b) Cells (≥20 forecasts) below 80%", loc="left", pad=4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=5.6, handlelength=2.2,
               columnspacing=0.9, frameon=False)
    fig.subplots_adjust(wspace=0.28, left=0.08, right=0.97, bottom=0.15, top=0.76)
    save(fig, out, "multiplier_frontier")


if __name__ == "__main__":
    setup()
    o = output_dir()
    for f in (study_design, coverage_ci, transfer_matrix, scale_law, gap_decomposition, recovery, protocol, label_free,
              relation_accuracy, frontier, diagnostic, decision_cost, multiplier_frontier, online_starts):
        f(o)
