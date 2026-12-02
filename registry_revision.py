"""
Registry section for the analyses added in the revision: interval_metrics, exchangeability_check,
lodo_transfer_summary, charging_sensitivity, transfer_law, online_calibration, data_selection,
operating_condition_test, label_free_transfer, external_validation, simulation_scale_law, noise_start_online,
transfer_law_robustness, window_length_check, efficiency_tradeoff, noise_mechanism, external_validation_tongji, decision_consequences, law_new_population.
Called by make_results_registry.py with its own macro(), load() and registry. Macro prefixes: Im, Ex,
Tr, Cs, Fi, Nz, Sl, On, Es, Fn, Sel, Oc, Lf, Xv, Sim, Ns, Lr, Wl, Et, Nm, Xt, Dc, Np.
"""
import json
import os
import re

import numpy as np

SEVEN = ("MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA")
FIVE = SEVEN[:5]
EV = {"EV1": "EvOne", "EV2": "EvTwo"}
FMT = {"mae": ("Mae", "{:.2f}"), "coverage": ("Cov", "{:.1f}"), "width": ("Width", "{:.2f}"),
       "interval_score": ("IS", "{:.2f}")}
SHORT = {"slow": "Slow", "fast": "Fast", "2C": "Two", "3C": "Three", "fixed": "Fixed", "arbitrary": "Arb",
         "low": "Low", "high": "High"}
ONLINE = {"transferred": "Trans", "own_history": "Hist", "tracking": "Track", "aci": "Aci",
          "wide_start": "Wide", "own_cells": "Own"}
KIND = {"dataset": "Dataset", "predictor": "Predictor", "unseen": "Unseen", "condition": "Condition",
        "field": "Field", "all_model": "All", "two_cells": "TwoCells"}


def add_external(macro, xv, P):
    """Macros of one external test (external_validation.py output), prefix P."""
    s = xv["summary"]
    macro(P + "Cells", xv["n_cells"], "{:d}")
    macro(P + "Windows", xv["n_windows"], "{:,d}")
    macro(P + "Splits", xv["n_splits"], "{:d}")
    macro(P + "Mae", s["mae_points"], "{:.3f}")
    macro(P + "PersistMae", s["persistence_mae_points"], "{:.3f}")
    macro(P + "Noise", 100 * s["noise"], "{:.3f}")
    for m, tag in (("label_free", "Free"), ("guarded", "Guard"), ("pooled", "Pool"), ("own", "Own")):
        macro(f"{P}{tag}Cov", s[m]["coverage"], "{:.1f}")
        macro(f"{P}{tag}Width", s[m]["width"], "{:.3f}")
        macro(f"{P}{tag}IS", s[m]["interval_score"], "{:.3f}")
        macro(f"{P}{tag}Lo", xv["boot_split0"][m][0], "{:.1f}")
        macro(f"{P}{tag}Hi", xv["boot_split0"][m][1], "{:.1f}")
    macro(P + "FreeWOwn", s["label_free"]["width_over_own"], "{:.2f}")
    macro(P + "PoolWOwn", s["pooled"]["width_over_own"], "{:.1f}")
    macro(P + "GuardWOwn", s["guarded"]["width"] / s["own"]["width"], "{:.2f}")
    macro(P + "MitCov", s["per_source"]["MIT"], "{:.1f}")
    L = s["law"]
    macro(P + "LawN", L["n"], "{:d}")
    macro(P + "LawMae", L["mae_law"], "{:.1f}")
    macro(P + "LawMaeNominal", L["mae_nominal"], "{:.1f}")
    macro(P + "LawNUnsat", L["n_unsaturated"], "{:d}")
    macro(P + "LawMaeUnsat", L["mae_law_unsaturated"], "{:.1f}")
    macro(P + "LawMaeNominalUnsat", L["mae_nominal_unsaturated"], "{:.1f}")
    for k, tag in (("label_free_pred", "Free"), ("guarded_pred", "Guard"), ("pooled_pred", "Pool")):
        macro(f"{P}LawPred{tag}", L[k], "{:.1f}")
    for k, tag in (("guarded_track", "GuardTrack"), ("guarded_fixed", "GuardFixed"), ("pooled_track", "PoolTrack"),
                   ("pooled_fixed", "PoolFixed")):
        v = xv["protocol"][k]
        macro(f"{P}{tag}Cov", v["coverage"], "{:.1f}")
        macro(f"{P}{tag}CellMin", v["cell_coverage_min"], "{:.1f}")
        macro(f"{P}{tag}First", v["first"], "{:.1f}")
        macro(f"{P}{tag}IS", v["interval_score"], "{:.3f}")
        macro(f"{P}{tag}Width", v["width"], "{:.3f}")


def add(macro, load, registry, missing):
    def four(prefix, v):
        for k, (tag, fmt) in FMT.items():
            macro(prefix + tag, v[k]["mean"] if isinstance(v[k], dict) else v[k], fmt)

    def section(name, data):
        registry["sections"][name] = data or missing
        return data

    im = section("interval_metrics", load("interval_metrics.json"))
    if im:
        for d in SEVEN:
            for m, tag in (("pooled", "Pooled"), ("groupwise", "Groupwise"), ("persistence", "Persist")):
                four(f"Im{d}{tag}", im["main"][d][m]["mean"])
                if "ci" in im["main"][d][m]:
                    ci = im["main"][d][m]["ci"]
                    macro(f"Im{d}{tag}Lo", ci["lo"], "{:.1f}")
                    macro(f"Im{d}{tag}Hi", ci["hi"], "{:.1f}")
                    macro(f"Im{d}{tag}All", ci["coverage_all"], "{:.1f}")
            macro(f"Im{d}Cells", im["main"][d]["groupwise"]["ci"]["n_distinct_cells"], "{:d}")
        better = [d for d in SEVEN if im["main"][d]["groupwise"]["mean"]["interval_score"]
                  < im["main"][d]["pooled"]["mean"]["interval_score"]]
        macro("ImGroupwiseBetterIS", len(better), "{:d}")
        macro("ImGroupwiseBetterISNSeven", len(SEVEN), "{:d}")
        for d, t in EV.items():
            for m, tag in (("field_model/own", "Own"), ("lab_model/own", "LabOwn"),
                           ("lab_model/lab_quantile", "LabLab"), ("persistence/own", "Persist")):
                v = im["field"][d][m]
                four(f"Fi{t}{tag}", v["mean"])
                four(f"Fi{t}{tag}Main", v["per_split"]["42"])
                if "ci" in v:
                    macro(f"Fi{t}{tag}Lo", v["ci"]["lo"], "{:.1f}")
                    macro(f"Fi{t}{tag}Hi", v["ci"]["hi"], "{:.1f}")
            macro(f"Fi{t}LabWidthRatio", im["field"][d]["lab_model/own"]["mean"]["width"]
                  / im["field"][d]["lab_model/lab_quantile"]["mean"]["width"], "{:.0f}")
        for d, v in im["median_abs_step"].items():
            macro(f"Nz{EV.get(d, d)}", v, "{:.2f}")

    ex = load("exchangeability_check.json")
    section("exchangeability_check", (ex or {}).get("summary"))
    if ex:
        for d in SEVEN:
            v = ex["summary"][d]
            macro(f"Ex{d}Cells", v["n_cells"], "{:.0f}")
            macro(f"Ex{d}Windows", v["n_windows"], "{:,.0f}")
            for k, tag, fmt in (("lag1", "Lag", "{:.2f}"), ("icc", "Icc", "{:.2f}"), ("n_eff", "Neff", "{:,.0f}")):
                # ICC and effective size need two or more cells; with one cell they are undefined, not missing
                if k in ("icc", "n_eff") and v["n_cells"] < 2 and v[k] is None:
                    macro(f"Ex{d}{tag}", "--", "{}")
                else:
                    macro(f"Ex{d}{tag}", v[k], fmt)
            for k, tag in (("window", "Window"), ("thinned", "Thin"), ("cell", "Cell"), ("hcp", "Hcp")):
                macro(f"Ex{d}{tag}Cov", v[k]["coverage"], "{:.1f}")
                macro(f"Ex{d}{tag}CellCov", v[k]["cell_coverage"], "{:.1f}")
                macro(f"Ex{d}{tag}Dev", v[k]["dev"], "{:.1f}")
                if v[k]["q_ratio"] is not None:
                    macro(f"Ex{d}{tag}Ratio", v[k]["q_ratio"], "{:.2f}")

    tr = section("lodo_transfer", load("lodo_transfer_summary.json"))
    if tr:
        for d, v in tr.items():
            macro(f"Tr{d}Cells", v["n_test_cells"], "{:d}")
            four(f"Tr{d}Main", v["main"])
            for m, a in v["methods"].items():
                k, cal = m.split("/")
                p = f"Tr{d}" + {"persistence": "Persist", "source": "Source", "dann": "Dann",
                                "dann_weak": "DannWeak", "mmd": "Mmd", "ft_few": "FtFew",
                                "ft_all": "FtAll"}[k] + {"own": "Own", "others": "Others"}[cal]
                four(p, a)
                for q, (tag, fmt) in FMT.items():
                    macro(p + tag + "Min", a[q]["min"], fmt)
                    macro(p + tag + "Max", a[q]["max"], fmt)
            dec = v["decomposition"]
            for k, tag in (("total", "Total"), ("calibration", "Cal"), ("model", "Model")):
                macro(f"Tr{d}Gap{tag}", dec[k], "{:.2f}")
            macro(f"Tr{d}ModelShare", 100 * dec["model"] / dec["total"], "{:.0f}")
            macro(f"Tr{d}WidthRatio", v["width_ratio_main_split"], "{:.1f}")
            macro(f"Tr{d}MaeRatio", v["mae_ratio"], "{:.1f}")
            for q in ("min", "mean", "max"):
                macro(f"Tr{d}WidthRatio{q.capitalize()}", v["width_ratio_all"][q], "{:.1f}")
                macro(f"Tr{d}OwnAllCov{q.capitalize()}", v["own_coverage_all"][q], "{:.1f}")
            if v["width_ratio_ci"]:
                macro(f"Tr{d}WidthRatioLo", v["width_ratio_ci"][0], "{:.1f}")
                macro(f"Tr{d}WidthRatioHi", v["width_ratio_ci"][1], "{:.1f}")
        five = [d for d in FIVE if d in tr]
        for m, tag in (("source/others", "SourceOthers"), ("source/own", "SourceOwn"),
                       ("dann/others", "DannOthers"), ("dann/own", "DannOwn"),
                       ("ft_few/own", "FtFewOwn"), ("ft_all/own", "FtAllOwn")):
            macro(f"TrDev{tag}", float(np.mean([abs(x - 90) for d in five
                                                for x in tr[d]["methods"][m]["coverage"]["all"]])), "{:.1f}")
        macro("TrDevMain", float(np.mean([abs(tr[d]["main"]["coverage"] - 90) for d in five])), "{:.1f}")
        macro("TrSeeds", len(tr[five[0]]["seeds"]), "{:d}")

    cs = section("charging_sensitivity", load("charging_sensitivity.json"))
    if cs:
        def arrows(prefix, table):
            for k, v in table.items():
                if "->" in k:
                    a, b = k.split("->")
                    p = prefix + SHORT[a] + "To" + SHORT[b]
                    macro(p + "Cov", v["coverage"], "{:.1f}")
                    macro(p + "Min", v["min"], "{:.1f}")
                    macro(p + "Max", v["max"], "{:.1f}")
                    macro(p + "Width", v["width"], "{:.2f}")

        for d, t in cs["lab"].items():
            arrows(f"Cs{d}", t)
            macro(f"Cs{d}CellsA", t["mean_cells"][0], "{:.0f}")
            macro(f"Cs{d}CellsB", t["mean_cells"][1], "{:.0f}")
        macro("CsMITSplit", cs["info"]["MIT_c_rate_split"], "{:.1f}")
        macro("CsMITMin", cs["info"]["MIT_c_rate_quartiles"][0], "{:.1f}")
        macro("CsMITMax", cs["info"]["MIT_c_rate_quartiles"][4], "{:.1f}")
        for d, t in EV.items():
            for k, tag in (("current_a", "Cur"), ("temp_c", "Temp")):
                arrows(f"Cs{t}{tag}", cs["field"]["results"][d][k])
                macro(f"Cs{t}{tag}Median", cs["field"]["median"][d][k], "{:.1f}")
                pc = cs["field"]["percentiles_0_10_25_50_75_90_100"][d][k]
                macro(f"Cs{t}{tag}PTen", pc[1], "{:.0f}")
                macro(f"Cs{t}{tag}PNinety", pc[5], "{:.0f}")

    sl = load("transfer_law.json")
    section("transfer_law", {k: v for k, v in sl.items() if k != "pairs"} if sl else None)
    if sl:
        for k, v in sl["summary"].items():
            p = "Sl" + KIND[k]
            macro(p + "N", v["n"], "{:d}")
            macro(p + "Mae", v["mae_law"], "{:.1f}")
            macro(p + "Rsq", v["r2_law"], "{:.2f}")
            macro(p + "RsqPercent", 100 * v["r2_law"], "{:.0f}")
            macro(p + "NominalMae", v["mae_nominal"], "{:.1f}")
            macro(p + "Spearman", v["spearman"], "{:.2f}")
            macro(p + "Min", v["coverage_min"], "{:.1f}")
            macro(p + "Max", v["coverage_max"], "{:.1f}")
        for x, tag in (("0.1", "Tenth"), ("0.25", "Quarter"), ("0.5", "Half"), ("0.8", "Eighty"), ("1.0", "One"),
                       ("1.25", "OneQuarter"), ("2.0", "Two"), ("4.0", "Four")):
            macro("SlG" + tag, sl["curve"]["at"][x], "{:.0f}")
        for k, tag in (("ratio_within_25pct", "Near"), ("ratio_below_half", "Below"), ("ratio_above_two", "Above")):
            for q, t in (("n", "N"), ("median", "Median"), ("p10", "PTen"), ("p90", "PNinety")):
                macro(f"Sl{tag}{t}", sl[k][q], "{:d}" if q == "n" else "{:.0f}")
        for d, row in sl["matrix"].items():
            for e, x in row.items():
                macro(f"SlMat{d}{e}", x, "{:.0f}")
        off = [x for d, row in sl["matrix"].items() for e, x in row.items() if d != e]
        macro("SlMatOffMin", min(off), "{:.0f}")
        macro("SlMatOffMax", max(off), "{:.0f}")
        macro("SlMatOffBelowEighty", sum(x < 80 for x in off), "{:d}")
        macro("SlMatOffAboveNinetyFive", sum(x > 95 for x in off), "{:d}")
        macro("SlMatOffN", len(off), "{:d}")
        macro("SlMatOffNear", sum(80 <= x <= 95 for x in off), "{:d}")
        for d, v in sl["scale_table"].items():
            g = EV.get(d, d)
            macro(f"SlScale{g}Step", v["mean_step"], "{:.2f}")
            macro(f"SlScale{g}Q", v["q_model"], "{:.2f}")
            macro(f"SlScale{g}QPersist", v["q_persistence"], "{:.2f}")
        qs = [v["q_model"] for v in sl["scale_table"].values()]
        macro("SlScaleQRange", max(qs) / min(qs), "{:.0f}")
        macro("SlScaleN", len(qs), "{:d}")
        v = sl["scale_source"]["mean_step->q_model"]
        macro("SlNoiseRsqPercent", 100 * v["r2"], "{:.0f}")
        macro("SlNoiseSpearman", v["spearman"], "{:.2f}")
        macro("SlNoiseFactor", v["loo_factor"], "{:.1f}")
        macro("SlNoiseFactorMax", v["loo_factor_max"], "{:.1f}")
        macro("SlNoiseSlope", v["slope"], "{:.2f}")

    on = load("online_calibration.json")
    section("online_calibration", on)
    if on:
        def block(prefix, v):
            for m, tag in ONLINE.items():
                if m not in v:
                    continue
                p = prefix + tag
                a = v[m]
                macro(p + "Cov", a["coverage"], "{:.1f}")
                macro(p + "CellCov", a["cell_coverage"], "{:.1f}")
                macro(p + "CellMin", a["cell_coverage_min"], "{:.0f}")
                macro(p + "BelowEighty", a["cell_share_below_80"], "{:.0f}")
                macro(p + "Width", a["width"], "{:.2f}")
                macro(p + "IS", a["interval_score"], "{:.2f}")
                macro(p + "First", a["first"], "{:.1f}")
                if a["later"] is not None:
                    macro(p + "Later", a["later"], "{:.1f}")
                macro(p + "Min", a["coverage_range"][0], "{:.1f}")
                macro(p + "Max", a["coverage_range"][1], "{:.1f}")
                if "ci" in a:
                    macro(p + "Lo", a["ci"][0], "{:.1f}")
                    macro(p + "Hi", a["ci"][1], "{:.1f}")
            macro(prefix + "Cells", v["n_cells"], "{:.0f}")
            macro(prefix + "Windows", v["median_windows"], "{:,.0f}")

        for d, v in on["unseen"].items():
            block(f"OnTest{d}", v)
        for d, v in on["unseen_all"].items():
            block(f"OnAll{d}", v)
            macro(f"OnAll{d}Ratio", v["q0_over_own"], "{:.2f}")
        for d, v in on["unseen_all_persistence"].items():
            block(f"OnPers{d}", v)
        pe = on["unseen_all_persistence"]
        for m, tag in (("transferred", "Trans"), ("tracking", "Track"), ("own_cells", "Own")):
            macro(f"OnPersDev{tag}", float(np.mean([abs(pe[d][m]["coverage"] - 90) for d in FIVE])), "{:.1f}")
            macro(f"OnPers{tag}CovMin", min(pe[d][m]["coverage"] for d in FIVE), "{:.1f}")
            macro(f"OnPers{tag}CovMax", max(pe[d][m]["coverage"] for d in FIVE), "{:.1f}")
        for d, v in on["own"].items():
            block(f"OnOwn{d}", v)
        for d, v in on["field"].items():
            block(f"OnField{EV[d]}", v)
        names = {"BIT:fixed->arbitrary": "BITFixedToArb", "BIT:arbitrary->fixed": "BITArbToFixed"}
        for d, t in EV.items():
            names[f"{d}:temp_c:high->low"] = f"{t}WarmToCold"
            names[f"{d}:temp_c:low->high"] = f"{t}ColdToWarm"
        for k, v in on["shift"].items():
            block("OnShift" + names[k], v)
        own = on["own"]
        macro("OnOwnTrackBetterIS", sum(own[d]["tracking"]["interval_score"] < own[d]["own_cells"]["interval_score"]
                                        for d in own), "{:d}")
        macro("OnOwnN", len(own), "{:d}")
        for m, tag in (("own_cells", "Own"), ("tracking", "Track"), ("own_history", "Hist")):
            macro(f"OnOwnDev{tag}", float(np.mean([abs(own[d][m]["coverage"] - 90) for d in FIVE])), "{:.1f}")
            macro(f"OnOwnSpread{tag}", max(own[d][m]["coverage_range"][1] - own[d][m]["coverage_range"][0]
                                           for d in FIVE), "{:.1f}")
        al = on["unseen_all"]
        have = [d for d in FIVE if d in al]
        for m, tag in (("transferred", "Trans"), ("tracking", "Track"), ("own_history", "Hist"), ("own_cells", "Own")):
            macro(f"OnAllDev{tag}", float(np.mean([abs(al[d][m]["coverage"] - 90) for d in have])), "{:.1f}")
        better = [d for d in al if "own_cells" in al[d]
                  and al[d]["tracking"]["interval_score"] < al[d]["own_cells"]["interval_score"]]
        macro("OnAllTrackBetterIS", len(better), "{:d}")
        macro("OnAllN", len(al), "{:d}")
        macro("OnFirst", on["settings"]["first"], "{:d}")

    es = section("error_sources", load("error_sources.json"))
    if es:
        for d, v in es["groups"].items():
            g = EV.get(d, d)
            macro(f"Es{g}Fade", v["fade"], "{:.3f}")
            macro(f"Es{g}Step", v["step"], "{:.2f}")
            macro(f"Es{g}Ratio", v["ratio"], "{:.1f}")
            macro(f"Es{g}Overlap", v["overlap"], "{:.0f}")
            macro(f"Es{g}Jump", v["jump_share"], "{:.0f}")
            macro(f"Es{g}Q", v["q"], "{:.2f}")
            macro(f"Es{g}QCalm", v["q_calm"], "{:.2f}")
        g = es["groups"]
        macro("EsJumpMinNoOxford", min(g[d]["jump_share"] for d in g if d != "Oxford"), "{:.0f}")
        macro("EsJumpMaxNoOxford", max(g[d]["jump_share"] for d in g if d != "Oxford"), "{:.0f}")
        b = es["BIT_arbitrary"]
        macro("EsBITSwitchShare", b["switch_share"], "{:.0f}")
        macro("EsBITSwitchQ", b["q_switch"], "{:.1f}")
        macro("EsBITRestQ", b["q_rest"], "{:.1f}")
        macro("EsBITFixedQ", b["q_fixed"], "{:.1f}")

    fn = load("field_target_free.json")
    section("field_target_free", fn)
    if fn:
        macro("FnQ", fn["q_lab_soh_points"], "{:.2f}")
        for d, t in EV.items():
            v = fn["per_manufacturer"][d]
            four(f"Fn{t}Lab", v["lab_quantile"])
            four(f"Fn{t}LabZ", v["lab_quantile_z"])
            four(f"Fn{t}Own", v["own"])
            o = v["online"]["tracking"]
            for k, tag in (("coverage", "Cov"), ("width", "Width"), ("interval_score", "IS"), ("first", "First"), ("later", "Later")):
                macro(f"Fn{t}Track{tag}", o[k], "{:.2f}" if tag in ("Width", "IS") else "{:.1f}")
            for m, mt in (("tracking", "Track"), ("transferred", "Lab"), ("own_cells", "Own")):
                macro(f"Fn{t}{mt}Lo", v["online"][m]["ci"][0], "{:.1f}")
                macro(f"Fn{t}{mt}Hi", v["online"][m]["ci"][1], "{:.1f}")

    sel = section("data_selection", load("data_selection.json"))
    if sel:
        for d in SEVEN:
            macro(f"Sel{d}Cells", sel[d]["kept_cells"], "{:d}")
            macro(f"Sel{d}Rows", sel[d]["kept_rows"], "{:,d}")
            macro(f"Sel{d}Raw", sel[d]["raw_rows"], "{:,d}")
        macro("SelMITJoined", sel["MIT"]["joined_batteries"], "{:d}")
        tex = [r"\begin{tabular}{llrr}", r"\toprule", r"Dataset & Rule & Rows & Cells \\", r"\midrule"]
        for d in SEVEN:
            v = sel[d]
            tex.append(f"{d} & recorded & {v['raw_rows']:,d} & {v['raw_cells']:,d} \\\\")
            for k, n in v["removed"].items():
                if n["rows"]:
                    tex.append(f" & removed: {k.replace('%', chr(92) + '%')} & {n['rows']:,d} & {n['cells'] or '--'} \\\\".replace("_", r"\_"))
            tex.append(f" & kept & {v['kept_rows']:,d} & {v['kept_cells']:,d} \\\\" + (r" \addlinespace" if d != SEVEN[-1] else ""))
        with open("paper/table_selection.tex", "w", encoding="utf8") as fh:
            fh.write("\n".join(tex + [r"\bottomrule", r"\end{tabular}", ""]))
    if os.path.exists("data_layer_report.json"):
        with open("data_layer_report.json") as fh:
            c = json.load(fh)["checks"]
        macro("SelCalceMaxGap", float(re.search(r"difference ([0-9.]+)", c["calce_capacity_equals_current_integral"]["detail"])[1]), "{:.3f}")
        macro("SelChecksPassed", sum(v["pass"] for v in c.values()), "{:d}")
        macro("SelChecks", len(c), "{:d}")

    oc = section("operating_condition_test", load("operating_condition_test.json"))
    if oc:
        macro("OcSplits", oc["n_splits"], "{:d}")
        for t, tag in (("model", "Model"), ("persistence", "Pers")):
            v = oc["mean"][t]
            for k, kt, fmt in (("q_reference", "QRef", "{:.2f}"), ("q_mixed", "QMix", "{:.2f}"), ("scale_ratio", "Ratio", "{:.1f}"),
                               ("mae_reference", "MaeRef", "{:.2f}"), ("mae_mixed", "MaeMix", "{:.2f}"),
                               ("cov_reference_on_reference", "RefRef", "{:.1f}"), ("cov_reference_on_mixed", "RefMix", "{:.1f}"),
                               ("cov_mixed_on_mixed", "MixMix", "{:.1f}"), ("cov_mixed_on_reference", "MixRef", "{:.1f}")):
                macro(f"Oc{tag}{kt}", v[k], fmt)

    lf = section("label_free_transfer", load("label_free_transfer.json"))
    if lf:
        names = {"MIT": "MIT", "RWTH": "RWTH", "XJTU": "XJTU", "BIT": "BIT", "CALCE": "CALCE", "Oxford": "Oxford",
                 "NASA": "NASA", "EV1": "EvOne", "EV2": "EvTwo"}
        for g, t in names.items():
            v = lf["per_group"][g]
            for m, tag in (("own", "Own"), ("label_free", "Free"), ("guarded", "Guard"), ("pooled", "Pool"),
                           ("transfer_median", "Xfer")):
                macro(f"Lf{t}{tag}", v[m], "{:.1f}")
            for m, tag in (("w_label_free", "WFree"), ("w_guarded", "WGuard"), ("w_pooled", "WPool")):
                macro(f"Lf{t}{tag}", v[m], "{:.2f}")
        for m, tag in (("own", "Own"), ("label_free", "Free"), ("guarded", "Guard"), ("pooled", "Pool"),
                       ("transfer_median", "Xfer")):
            v = lf["overall"][m]
            macro(f"LfAll{tag}Dev", v["mean_abs_dev"], "{:.1f}")
            macro(f"LfAll{tag}Worst", v["worst"], "{:.1f}")
            macro(f"LfAll{tag}Eighty", v["share_80_plus"], "{:.0f}")
            macro(f"LfAll{tag}Median", v["median"], "{:.1f}")
            if "width_median" in v:
                macro(f"LfAll{tag}WMedian", v["width_median"], "{:.2f}")
                macro(f"LfAll{tag}WPninety", v["width_p90"], "{:.2f}")
        macro("LfCases", len(lf["rows"]), "{:d}")
    fz = load("label_free_law_frozen.json")
    if fz:
        macro("LfSlope", fz["slope"], "{:.2f}")
        macro("LfMargin", fz["guard_margin"], "{:.2f}")
        macro("LfShaShort", fz["sha256"][:12], "{}")
        macro("LfNoiseMin", 100 * min(fz["noise"]), "{:.3f}")
        macro("LfNoiseMax", 100 * max(fz["noise"]), "{:.2f}")
    xv = section("external_validation", load("external_validation.json"))
    if xv:
        add_external(macro, xv, "Xv")

    sm = section("simulation_scale_law", load("simulation_scale_law.json"))
    if sm:
        for k, t in (("A_shared_shape", "Shared"), ("B_mixed_shapes", "Mixed")):
            v = sm[k]
            macro(f"Sim{t}Pairs", v["n_pairs"], "{:d}")
            macro(f"Sim{t}MaeLaw", v["mae_law"], "{:.2f}")
            macro(f"Sim{t}MaeTheory", v["mae_gauss_theory"], "{:.2f}")
            macro(f"Sim{t}MaeNominal", v["mae_nominal"], "{:.1f}")
            macro(f"Sim{t}Slope", v["noise_scale"]["slope"], "{:.2f}")
            macro(f"Sim{t}SlopeRsq", v["noise_scale"]["r2"], "{:.3f}")
        words = {0.0: "Zero", 0.5: "Half", 1.0: "One", 2.0: "Two", 4.0: "Four"}
        for c in sm["C_hidden_model_error"]["cases"]:
            t = words[c["tau_over_sigma"]]
            macro(f"SimTau{t}Cov", c["cov_rule"], "{:.1f}")
            macro(f"SimTau{t}Guard", c["cov_guarded"], "{:.1f}")
            macro(f"SimTau{t}Width", c["width_ratio"], "{:.2f}")

    ns = section("noise_start_online", load("noise_start_online.json"))
    if ns:
        tags = {"pooled_fixed": "PoolFix", "pooled_track": "PoolTrack", "noise_fixed": "NoiseFix",
                "noise_track": "NoiseTrack", "own_cells": "Own"}
        for d in SEVEN:
            v = ns["per_dataset"][d]
            for k, t in tags.items():
                if k in v:
                    macro(f"Ns{d}{t}Cov", v[k]["coverage"], "{:.1f}")
                    macro(f"Ns{d}{t}First", v[k]["first"], "{:.1f}")
                    macro(f"Ns{d}{t}IS", v[k]["interval_score"], "{:.2f}")
                    macro(f"Ns{d}{t}Width", v[k]["width"], "{:.2f}")
                    if v[k].get("later") is not None:
                        macro(f"Ns{d}{t}Later", v[k]["later"], "{:.1f}")
                    macro(f"Ns{d}{t}CellMin", v[k]["cell_coverage_min"], "{:.0f}")
                    macro(f"Ns{d}{t}BelowEighty", v[k]["cell_share_below_80"], "{:.0f}")
            macro(f"Ns{d}StartOverOwn", v["start_over_own"], "{:.2f}")
        for k, t in tags.items():
            macro(f"NsDev{t}", ns["mean_abs_dev"][k], "{:.1f}")
            macro(f"NsFirst{t}", ns["mean_first"][k], "{:.1f}")
        cov = [ns["per_dataset"][d]["noise_track"]["coverage"] for d in SEVEN]
        macro("NsNoiseTrackMin", min(cov), "{:.1f}")
        macro("NsNoiseTrackMax", max(cov), "{:.1f}")
        macro("NsNoiseTrackAtLeastNinety", sum(c >= 90 for c in cov), "{:d}")
        pt = [ns["per_dataset"][d]["pooled_track"]["coverage"] for d in SEVEN]
        macro("NsPoolTrackAtLeastNinety", sum(c >= 90 for c in pt), "{:d}")
    lf2 = load("label_free_transfer.json")
    if lf2:
        for m, tag in (("first", "First"), ("first_guarded", "FirstGuard")):
            v = lf2["overall"][m]
            macro(f"LfAll{tag}Dev", v["mean_abs_dev"], "{:.1f}")
            macro(f"LfAll{tag}Worst", v["worst"], "{:.1f}")
            macro(f"LfAll{tag}Eighty", v["share_80_plus"], "{:.0f}")
            macro(f"LfAll{tag}Median", v["median"], "{:.1f}")
            macro(f"LfAll{tag}WMedian", v["width_median"], "{:.2f}")
            macro(f"LfAll{tag}WPninety", v["width_p90"], "{:.2f}")

    lr = section("transfer_law_robustness", load("transfer_law_robustness.json"))
    if lr:
        L = lr["law"]
        for k, tag in (("target_left_out", "TargetOut"), ("source_and_target_left_out", "BothOut"),
                       ("source_left_out", "SourceOut")):
            macro(f"Lr{tag}RsqPercent", 100 * L[k]["r2"], "{:.0f}")
            macro(f"Lr{tag}Mae", L[k]["mae"], "{:.1f}")
            macro(f"Lr{tag}Rmse", L[k]["rmse"], "{:.1f}")
            macro(f"Lr{tag}Pninety", L[k]["p90_abs_error"], "{:.0f}")
        macro("LrNominalMae", L["nominal_90"]["mae"], "{:.1f}")
        macro("LrNominalPninety", L["nominal_90"]["p90_abs_error"], "{:.0f}")
        macro("LrSourceOutN", L["source_left_out"]["n"], "{:d}")
        for d, v in L["per_population"].items():
            t = EV.get(d, d)
            macro(f"LrPop{t}RsqPercent", 100 * v["r2"], "{:.0f}")
            macro(f"LrPop{t}Mae", v["mae"], "{:.1f}")
            macro(f"LrPop{t}N", v["n"], "{:d}")
        worst = min(L["per_population"], key=lambda d: L["per_population"][d]["r2"])
        macro("LrWorstPopRsqPercent", 100 * L["worst_population_r2"], "{:.0f}")
        macro("LrWorstPop", worst, "{}")
        cb = lr["cluster_bootstrap"]
        macro("LrBootB", cb["B"], "{:,d}")
        macro("LrBootRsqLo", 100 * cb["r2"]["lo"], "{:.0f}")
        macro("LrBootRsqHi", 100 * cb["r2"]["hi"], "{:.0f}")
        macro("LrBootMaeLo", cb["mae"]["lo"], "{:.1f}")
        macro("LrBootMaeHi", cb["mae"]["hi"], "{:.1f}")
        for k, tag in (("quantile_ratio", "Quant"), ("mae_ratio", "MaeRatio"), ("variance_ratio", "VarRatio")):
            v = lr["alternatives"][k]
            macro(f"Lr{tag}RsqPercent", 100 * v["r2"], "{:.0f}")
            macro(f"Lr{tag}AdjRsqPercent", 100 * v["adj_r2"], "{:.1f}")
            macro(f"Lr{tag}CvRsqPercent", 100 * v["lodo"]["r2"], "{:.0f}")
            macro(f"Lr{tag}CvMae", v["lodo"]["mae"], "{:.1f}")
            macro(f"Lr{tag}CvPninety", v["lodo"]["p90_abs_error"], "{:.0f}")
            macro(f"Lr{tag}Spearman", v["spearman"], "{:.2f}")

    wl = section("window_length_check", load("window_length_check.json"))
    if wl:
        words = {"10": "Ten", "20": "Twenty", "30": "Thirty", "50": "Fifty"}
        for w, v in wl.items():
            t = words[w]
            macro(f"Wl{t}LawRsqPercent", 100 * v["law"]["r2"], "{:.0f}")
            macro(f"Wl{t}LawMae", v["law"]["mae"], "{:.1f}")
            macro(f"Wl{t}NoiseRsqPercent", 100 * v["noise_fit"]["r2"], "{:.0f}")
            macro(f"Wl{t}NoiseSlope", v["noise_fit"]["slope"], "{:.2f}")
            macro(f"Wl{t}NoiseLoo", v["noise_fit"]["loo_factor"], "{:.2f}")
            macro(f"Wl{t}OwnMin", v["own_coverage_range"][0], "{:.1f}")
            macro(f"Wl{t}OwnMax", v["own_coverage_range"][1], "{:.1f}")
            macro(f"Wl{t}Mae", v["mae_mean_over_datasets"], "{:.2f}")
            for d in SEVEN:
                p = v["per_dataset"][d]
                macro(f"Wl{t}{d}Cov", p["coverage"], "{:.1f}")
                macro(f"Wl{t}{d}Thin", p["coverage_thinned"], "{:.1f}")
                macro(f"Wl{t}{d}CellMin", p["cell_coverage_min"], "{:.0f}")
                macro(f"Wl{t}{d}CellPten", p["cell_coverage_p10"], "{:.0f}")
        lr2 = [100 * v["law"]["r2"] for v in wl.values()]
        nr2 = [100 * v["noise_fit"]["r2"] for v in wl.values()]
        macro("WlLawRsqMin", min(lr2), "{:.0f}")
        macro("WlLawRsqMax", max(lr2), "{:.0f}")
        macro("WlNoiseRsqMin", min(nr2), "{:.0f}")
        macro("WlNoiseRsqMax", max(nr2), "{:.0f}")

    et = section("efficiency_tradeoff", load("efficiency_tradeoff.json"))
    if et:
        kw = {"1.0": "One", "1.5": "OneHalf", "2.0": "Two", "3.0": "Three", "margin": "Margin"}
        ew = {"0.05": "Slow", "0.1": "Base", "0.2": "Fast", "0.4": "Faster", "fixed": "Fixed"}
        for key, v in et["summary"].items():
            k, e = key.split("|")
            t = f"Et{kw[k]}{ew[e]}"
            macro(t + "Cov", v["coverage"], "{:.1f}")
            macro(t + "Min", v["min_coverage"], "{:.1f}")
            macro(t + "First", v["first"], "{:.1f}")
            macro(t + "ISRel", v["is_over_protocol"], "{:.2f}")
            macro(t + "WOwn", v["width_over_own"], "{:.2f}")
            macro(t + "NinetyN", v["n_at_least_90"], "{:d}")
            macro(t + "EightyFiveN", v["n_at_least_85"], "{:d}")

    nm = section("noise_mechanism", load("noise_mechanism.json"))
    if nm:
        for d, v in nm["dataset"].items():
            macro(f"Nm{d}F", v["F"], "{:.2f}")
        for d, v in nm["stage"].items():
            for b, x in v.items():
                tag = {">=0.95": "A", "0.90-0.95": "B", "0.85-0.90": "C", "<0.85": "D"}[b]
                macro(f"NmStage{d}{tag}", x["F"], "{:.2f}")
        for d, v in nm["condition"].items():
            for c, x in v.items():
                tag = SHORT.get(c, {"2C": "Two", "3C": "Three", "4C": "Four", "24C": "TwentyFour",
                                    "43C": "FortyThree"}.get(c, c))
                macro(f"NmCond{d}{tag}", x["F"], "{:.2f}")
        for c, x in nm["chemistry"].items():
            tag = {"LFP": "Lfp", "NMC/NCM": "Nmc", "LCO": "Lco", "LFP (HUST, external)": "Hust",
                   "NCA/NCM (Tongji, external)": "Tongji"}[c]
            macro(f"NmChem{tag}", x["F"], "{:.2f}")
        pc = nm["per_cell"]
        macro("NmCells", pc["n_cells"], "{:d}")
        macro("NmWithinMargin", pc["share_within_margin"], "{:.0f}")
        macro("NmFMedian", pc["F_median"], "{:.2f}")
        macro("NmFPten", pc["F_p10"], "{:.2f}")
        macro("NmFPninety", pc["F_p90"], "{:.2f}")
        for k, tag in (("noise", "Noise"), ("fade", "Fade"), ("smooth", "Smooth")):
            macro(f"NmSpearman{tag}", pc[f"spearman_{k}"], "{:.2f}")
            macro(f"NmSpearman{tag}Within", pc[f"spearman_{k}_within_median"], "{:.2f}")
        for k, tag in (("rough", "Rough"), ("middle", "Mid"), ("smooth", "Smooth")):
            macro(f"NmTert{tag}F", pc["smooth_tertiles"][k]["F_median"], "{:.2f}")
            macro(f"NmTert{tag}Within", pc["smooth_tertiles"][k]["share_within_margin"], "{:.0f}")
        macro("NmMargin", nm["law"]["guard_margin"], "{:.2f}")

    fr = section("field_repeats", load("field_repeats.json"))
    if fr:
        for d, t in EV.items():
            macro(f"Fr{t}Repeat", fr[d]["repeat_share"], "{:.0f}")

    xt = section("external_validation_tongji", load("external_validation_tongji.json"))
    if xt:
        add_external(macro, xt, "Xt")
        chem = {"NCA": "Nca", "NCM": "Ncm", "NCMNCA": "Blend"}
        temp = {"25C": "TwentyFive", "35C": "ThirtyFive", "45C": "FortyFive"}
        done = []
        for g, v in xt.get("groups", {}).items():
            if "skipped" in v:
                continue
            c, t = g.split()
            p = f"XtG{chem[c]}{temp[t]}"
            macro(p + "Cells", v["n_cells"], "{:d}")
            macro(p + "Noise", 100 * v["noise"], "{:.3f}")
            macro(p + "F", v["F"], "{:.2f}")
            for k, tag in (("label_free", "Free"), ("guarded", "Guard"), ("pooled", "Pool"), ("own", "Own")):
                macro(f"{p}{tag}Cov", v[k]["coverage"], "{:.1f}")
            macro(p + "GuardWOwn", v["guarded"]["width"] / v["own"]["width"], "{:.2f}")
            macro(p + "TrackCov", v["guarded_track"]["coverage"], "{:.1f}")
            macro(p + "TrackCellMin", v["guarded_track"]["cell_coverage_min"], "{:.0f}")
            done.append(v)
        if done:
            macro("XtGroupsN", len(done), "{:d}")
            for k, tag in (("label_free", "Free"), ("guarded", "Guard"), ("own", "Own")):
                c = [v[k]["coverage"] for v in done]
                macro(f"XtGroup{tag}Min", min(c), "{:.1f}")
                macro(f"XtGroup{tag}Max", max(c), "{:.1f}")
            c = [v["guarded_track"]["coverage"] for v in done]
            macro("XtGroupTrackMin", min(c), "{:.1f}")
            macro("XtGroupTrackMax", max(c), "{:.1f}")
            macro("XtGroupTrackAtLeastNinety", sum(x >= 90 for x in c), "{:d}")
            f = [v["F"] for v in done]
            macro("XtGroupFMin", min(f), "{:.2f}")
            macro("XtGroupFMax", max(f), "{:.2f}")
        p0 = xt["protocol"]["guarded_track"]
        macro("XtTrackCellsBelowEighty", p0["cell_share_below_80"], "{:.0f}")
        pc = p0["per_cell"]
        low = [c for c in pc if c["coverage"] < 80]
        macro("XtTrackLowCells", len(low), "{:d}")
        macro("XtTrackTestCells", len(pc), "{:d}")
        if low:
            macro("XtTrackLowWinMin", min(c["windows"] for c in low), "{:d}")
            macro("XtTrackLowWinMax", max(c["windows"] for c in low), "{:d}")
            macro("XtTrackLowBatches", len({c["cell"].rsplit("-#", 1)[0] for c in low}), "{:d}")
        long_ = [c for c in pc if c["windows"] >= 50]
        macro("XtTrackLongCells", len(long_), "{:d}")
        macro("XtTrackLongMin", min(c["coverage"] for c in long_), "{:.1f}")
    sel = load("tongji_selection.json")
    if sel:
        for k, tag in (("no discharge", "NoDis"), ("partial discharge (above cut-off)", "Partial"),
                       ("other discharge current", "Current"), ("discharge not from the charged state", "Start"),
                       ("interrupted discharge", "Interrupt"), ("discharge does not return the charge", "Balance")):
            macro(f"XtSel{tag}", sel[k], "{:,d}")
        macro("XtSelReference", sel["other discharge current"] + sel["discharge not from the charged state"]
              + sel["interrupted discharge"] + sel["discharge does not return the charge"], "{:,d}")
    xf = load("external_validation_tongji_firstrun.json")
    if xf:
        s = xf["summary"]
        macro("XtFirstFreeCov", s["label_free"]["coverage"], "{:.1f}")
        macro("XtFirstFreeWOwn", s["label_free"]["width_over_own"], "{:.0f}")
        macro("XtFirstNoise", 100 * s["noise"], "{:.2f}")
        macro("XtFirstTrackCov", xf["protocol"]["guarded_track"]["coverage"], "{:.1f}")
        macro("XtFirstMae", s["mae_points"], "{:.2f}")

    dc = section("decision_consequences", load("decision_consequences.json"))
    if dc:
        thr = {"derate_85": "Derate", "replace_80": "Replace"}
        meth = {"point": "Point", "pooled_fixed": "PoolFix", "pooled_track": "PoolTrack", "noise_fixed": "NoiseFix",
                "noise_track": "NoiseTrack", "own_cells": "Own"}
        met = {"missed": ("Missed", "{:.1f}"), "missed_max": ("MissedMax", "{:.1f}"),
               "late_cells": ("Late", "{:.0f}"), "late_cells_max": ("LateMax", "{:.0f}"),
               "median_delay": ("Delay", "{:.1f}"), "median_delay_max": ("DelayMax", "{:.0f}"),
               "early_life_lost": ("Lost", "{:.0f}"),
               "healthy_hit": ("Healthy", "{:.0f}")}
        macro("DcSmooth", dc["smooth"], "{:d}")
        macro("DcMinCross", dc["min_cross"], "{:d}")
        for g, G in (("laboratory", "Lab"), ("external", "Ext")):
            for t, T in thr.items():
                macro(f"Dc{G}{T}NPop", len(dc[g][t]["populations"]), "{:d}")
                for m, M in meth.items():
                    for k, (K, fmt) in met.items():
                        v = dc[g][t][m].get(k)
                        if v is not None:
                            macro(f"Dc{G}{T}{M}{K}", v, fmt)
        for d, v in dc["per_population"].items():
            for t, T in thr.items():
                macro(f"DcPop{d}{T}Cross", v[t]["noise_track"]["n_cross"], "{:.0f}")
                for m, M in meth.items():
                    for k, (K, fmt) in met.items():
                        x = v[t][m].get(k)
                        if x is not None:
                            macro(f"DcPop{d}{T}{M}{K}", x, fmt)
    npop = section("law_new_population", load("law_new_population.json"))
    if npop:
        L = npop["law"]
        macro("NpN", L["n"], "{:d}")
        macro("NpMean", L["mean"], "{:.1f}")
        macro("NpMin", L["min"], "{:.1f}")
        macro("NpMax", L["max"], "{:.1f}")
        macro("NpOrderLevel", L["order_bound_level"], "{:.0f}")
        macro("NpNormalBound", L["normal_bound_90"], "{:.1f}")
        macro("NpWorst", npop["worst"], "{}")
        macro("NpSecond", sorted(npop["per_population_mae"], key=npop["per_population_mae"].get)[-2], "{}")
        macro("NpBest", npop["best"], "{}")
        for p, v in npop["per_population_mae"].items():
            macro(f"NpPop{EV.get(p, p)}Mae", v, "{:.1f}")

    # SOH points per standardized unit, from the tracked figure inputs (no cache needed)
    _fi = os.path.join("outputs", "figure_inputs.npz")
    if os.path.exists(_fi):
        _std = np.load(_fi)["soh_std"].astype(float)
        assert np.allclose(_std, _std[0]), "one common SOH scale expected"
        macro("SohPointsPerZ", 100 * float(_std[0]), "{:.2f}")
