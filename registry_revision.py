"""
Registry section for the analyses added in the revision: interval_metrics, exchangeability_check,
lodo_transfer_summary, charging_sensitivity, transfer_law, online_calibration, data_selection,
operating_condition_test, label_free_transfer, external_validation, simulation_scale_law, noise_start_online,
transfer_law_robustness, window_length_check, efficiency_tradeoff, noise_mechanism, external_validation_tongji, decision_consequences, law_new_population,
deployment_checks, horizon_calibration, review_baselines, lodo_balanced_summary, review_round3,
horizon_lodo_calibration.
Called by make_results_registry.py with its own macro(), load() and registry. Macro prefixes: Im, Ex,
Tr, Cs, Fi, Nz, Sl, On, Es, Fn, Sel, Oc, Lf, Xv, Sim, Ns, Lr, Wl, Et, Nm, Xt, Dc, Np, Dk, Hc, Rb, Bal, Rv, Hl, De, Lc, Bm.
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
    for k, tag in (("label_free", "Free"), ("guarded", "Guard"), ("pooled", "Pool")):
        macro(f"{P}{tag}ISOwn", s[k]["interval_score"] / s["own"]["interval_score"], "{:.2f}")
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

    dk = section("deployment_checks", load("deployment_checks.json"))
    if dk:
        word = {1: "One", 5: "Five", 10: "Ten", 25: "TwentyFive", 50: "Fifty", 0: "Never"}
        for k, K in word.items():
            v = dk["laboratory"]["sparse"][str(k)]
            macro(f"DkSparse{K}Cov", v["coverage"], "{:.1f}")
            macro(f"DkSparse{K}Min", v["min"], "{:.1f}")
            macro(f"DkSparse{K}Max", v["max"], "{:.1f}")
            macro(f"DkSparse{K}NinetyN", v["n_at_least_90"], "{:d}")
            macro(f"DkSparse{K}WOwn", v["width_over_own"], "{:.1f}")
            for d, pv in dk["per_population"].items():
                macro(f"DkSparse{K}{d}Cov", pv["sparse"][str(k)]["coverage"], "{:.1f}")
        for d, pv in dk["per_population"].items():
            macro(f"DkRange{d}Flagged", pv["range"]["flagged_share"], "{:.0f}")
            for part, P in (("flagged", "Flag"), ("in_range", "In")):
                if part in pv["range"]:
                    macro(f"DkRange{d}{P}FreeFixed", pv["range"][part]["free_fixed"], "{:.1f}")
                    macro(f"DkRange{d}{P}FreeUpd", pv["range"][part]["free_updated"], "{:.1f}")
            if pv["late"]["coverage"] is not None:
                macro(f"DkLate{d}Cov", pv["late"]["coverage"], "{:.1f}")
                macro(f"DkLate{d}Share", pv["late"]["share"], "{:.0f}")
                macro(f"DkLate{d}WOwn", pv["late"]["width_over_own"], "{:.1f}")
        for part, P in (("flagged", "Flag"), ("in_range", "In")):
            v = dk["range_pooled"][part]
            macro(f"DkRange{P}Cells", v["cells"], "{:.0f}")
            macro(f"DkRange{P}FreeFixed", v["free_fixed"], "{:.1f}")
            macro(f"DkRange{P}FreeUpd", v["free_updated"], "{:.1f}")
        names = {"0-20": "A", "20-50": "B", "50-100": "C", "100-200": "D", "200-500": "E", "500-1000000000": "F"}
        for b, B in names.items():
            v = dk["laboratory"]["startup"][b]
            macro(f"DkStart{B}Cov", v["coverage"], "{:.1f}")
            macro(f"DkStart{B}WOwn", v["width_over_own"], "{:.1f}")
            macro(f"DkStart{B}NPop", v["n_populations"], "{:d}")
        macro("DkLateAfter", dk["late_after"], "{:d}")
        macro("DkLateMin", dk["laboratory"]["late"]["min"], "{:.1f}")
        macro("DkLateMax", dk["laboratory"]["late"]["max"], "{:.1f}")
        macro("DkLateNPop", len(dk["laboratory"]["late"]["populations"]), "{:d}")
        law = load("label_free_law_frozen.json")
        for d, v in dk["fleet"].items():
            m, E = v["mean"], EV[d]
            macro(f"DkFleet{E}Repeat", m["repeat_share_test"], "{:.0f}")
            macro(f"DkFleet{E}NoiseRatio", m["noise_ratio"], "{:.2f}")
            macro(f"DkFleet{E}QRatio", m["q_ratio"], "{:.2f}")
            if law:
                macro(f"DkFleet{E}RuleRatio", m["noise_ratio"] ** law["slope"], "{:.2f}")
            macro(f"DkFleet{E}OwnCovAll", m["own_cov_all"], "{:.1f}")
            macro(f"DkFleet{E}OwnCovNew", m["own_cov_nonrepeat"], "{:.1f}")
            macro(f"DkFleet{E}OwnCovRep", m["own_cov_repeat"], "{:.1f}")
            macro(f"DkFleet{E}OwnNewCovNew", m["own_nonrepeat_cov_nonrepeat"], "{:.1f}")
            macro(f"DkFleet{E}LabCovAll", v["lab_pooled"]["all"], "{:.1f}")
            macro(f"DkFleet{E}LabCovNew", v["lab_pooled"]["nonrepeat"], "{:.1f}")

    hc = section("horizon_calibration", load("horizon_calibration.json"))
    if hc:
        HW = {"1": "One", "5": "Five", "10": "Ten", "25": "TwentyFive", "50": "Fifty"}
        HM = {"pooled": "Pool", "pooled_online": "PoolOn", "pooled_scaled": "PoolSc", "rough": "Rough",
              "rough_online": "RoughOn", "rough_scaled": "RoughSc", "own": "Own"}
        for h, H in HW.items():
            if h not in hc["results"]:
                continue
            r = hc["results"][h]
            for m, M in HM.items():
                v = r["summary"][m]
                macro(f"Hc{H}{M}Cov", v["coverage"], "{:.1f}")
                macro(f"Hc{H}{M}Min", v["min"], "{:.1f}")
                macro(f"Hc{H}{M}NinetyN", v["n_at_least_90"], "{:d}")
                macro(f"Hc{H}{M}First", v["first"], "{:.1f}")
                macro(f"Hc{H}{M}ISRel", v["is_over_own"], "{:.2f}")
    rb = section("review_baselines", load("review_baselines.json"))
    if rb:
        R = rb["relation"]
        macro("RbN", R["n"], "{:d}")
        macro("RbNUnsat", R["n_unsaturated"], "{:d}")
        macro("RbCovMedian", R["coverage_median"], "{:.1f}")
        macro("RbCovQLo", R["coverage_q25"], "{:.1f}")
        macro("RbCovQHi", R["coverage_q75"], "{:.1f}")
        macro("RbSatHigh", R["share_saturated_high"], "{:.0f}")
        macro("RbGRsq", 100 * R["G"]["r2"], "{:.0f}")
        macro("RbGMae", R["G"]["mae"], "{:.1f}")
        macro("RbGMaeUnsat", R["G"]["mae_unsaturated"], "{:.1f}")
        macro("RbGRsqUnsat", 100 * R["G"]["r2_unsaturated"], "{:.0f}")
        macro("RbLogRsq", 100 * R["logistic_in_sample"]["r2"], "{:.0f}")
        macro("RbLogMae", R["logistic_in_sample"]["mae"], "{:.1f}")
        macro("RbLogMaeUnsat", R["logistic_in_sample"]["mae_unsaturated"], "{:.1f}")
        macro("RbLogOutRsq", 100 * R["logistic_target_out"]["r2"], "{:.0f}")
        macro("RbLogOutMae", R["logistic_target_out"]["mae"], "{:.1f}")
        macro("RbLogOutMaeUnsat", R["logistic_target_out"]["mae_unsaturated"], "{:.1f}")
        macro("RbNomMaeUnsat", R["nominal"]["mae_unsaturated"], "{:.1f}")
        KD = {"dataset": "Dataset", "condition": "Condition", "field": "Field", "unseen": "Unseen"}
        for k, K in KD.items():
            c = R["composition"][k]
            macro(f"RbComp{K}N", c["transfers"], "{:d}")
            macro(f"RbComp{K}Pairs", c["ordered_pairs"], "{:d}")
            macro(f"RbComp{K}Splits", c["splits"], "{:d}")
            macro(f"RbComp{K}Pops", c["populations"], "{:d}")
        # how each count arises: ordered pairs grouped by the number of splits (or seeds) they are repeated over
        tl = load("transfer_law.json")
        if tl:
            for k, K in KD.items():
                reps = {}
                for p in tl["pairs"]:
                    if p["kind"] == k:
                        reps.setdefault((p["source"], p["target"]), set()).add(p["split"])
                by = {}
                for s in reps.values():
                    by[len(s)] = by.get(len(s), 0) + 1
                assert sum(n * r for r, n in by.items()) == R["composition"][k]["transfers"], k
                macro(f"RbComp{K}Breakdown", " + ".join(f"{n}$\\times${r}" for r, n in sorted(by.items(), reverse=True)), "{}")
        tp = R["transfers_per_target"]
        macro("RbPerTargetMin", min(tp.values()), "{:d}")
        macro("RbPerTargetMax", max(tp.values()), "{:d}")
        for d, P in (("HUST", "Xv"), ("Tongji", "Xt")):
            macro(f"Rb{d}MaeUnsat", R[d]["mae_unsaturated_lt99"], "{:.1f}")
            macro(f"Rb{d}NUnsat", R[d]["n_unsaturated_lt99"], "{:d}")
        LM = {"pooled": "Pool", "normalized": "Norm", "weighted": "Wcp", "pooled_online": "PoolOn", "protocol": "Prot", "rough_aci": "Aci",
              "rough_history": "Hist", "own": "Own", "persistence_pooled": "PersPool",
              "persistence_protocol": "PersProt", "persistence_own": "PersOwn"}
        for m, M in LM.items():
            v = rb["laboratory_summary"][m]
            macro(f"RbLab{M}Cov", v["coverage"], "{:.1f}")
            macro(f"RbLab{M}Min", v["min"], "{:.1f}")
            macro(f"RbLab{M}Max", v["max"], "{:.1f}")
            macro(f"RbLab{M}NinetyN", v["n_at_least_90"], "{:d}")
            macro(f"RbLab{M}First", v["first"], "{:.1f}")
            macro(f"RbLab{M}ISRel", v["is_over_own"], "{:.2f}")
            macro(f"RbLab{M}WOwn", v["width_over_own"], "{:.2f}")
        macro("RbLabPersProtISNet", rb["laboratory_summary"]["persistence_protocol_is_over_network_own"], "{:.2f}")
        pr = [v["protocol"]["is_over_own"] for v in rb["laboratory"].values()]
        macro("RbLabProtISRelMin", min(pr), "{:.2f}")
        macro("RbLabProtISRelMax", max(pr), "{:.2f}")
        for d, v in rb["laboratory"].items():
            macro(f"RbLab{d}MaeNet", v["mae_network"], "{:.2f}")
            macro(f"RbLab{d}MaePers", v["mae_persistence"], "{:.2f}")
            for m, M in LM.items():
                macro(f"RbLab{d}{M}Cov", v[m]["coverage"], "{:.1f}")
        EM = {"pooled": "Pool", "normalized": "Norm", "weighted": "Wcp", "protocol": "Prot", "rough_aci": "Aci",
              "rough_history": "Hist", "pooled_online": "PoolOn", "own": "Own", "persistence_protocol": "PersProt"}
        for d, v in rb["external"].items():
            for m, M in EM.items():
                macro(f"Rb{d}{M}Cov", v[m]["coverage"], "{:.1f}")
                macro(f"Rb{d}{M}ISRel", v[m]["is_over_own"], "{:.2f}")
                macro(f"Rb{d}{M}First", v[m]["first"], "{:.1f}")
            macro(f"Rb{d}MaeNet", v["mae_network"], "{:.3f}")
            macro(f"Rb{d}MaePers", v["mae_persistence"], "{:.3f}")
        F = rb["fleet"]
        macro("RbFleetMargin", F["margin_lab_only"], "{:.2f}")
        FM = {"pooled": "Pool", "pooled_online": "PoolOn", "rough_fixed": "RoughFix", "protocol": "Prot", "own": "Own"}
        fo = load("field_target_free.json")
        for d in ("EV1", "EV2"):
            # absolute width and IS of the protocol on the fleet, from its ratios to the field vehicles' own
            # interval (the same own reference as the rows of Table 5)
            own = fo["per_manufacturer"][d]["own"]
            macro(f"RbFleet{EV[d]}ProtWidth", F[d]["protocol"]["width_over_own"] * own["width"], "{:.2f}")
            macro(f"RbFleet{EV[d]}ProtIS", F[d]["protocol"]["is_over_own"] * own["interval_score"], "{:.2f}")
            macro(f"RbFleet{EV[d]}Vehicles", F[d]["vehicles"], "{:d}")
            for m, M in FM.items():
                macro(f"RbFleet{EV[d]}{M}Cov", F[d][m]["coverage"], "{:.1f}")
                macro(f"RbFleet{EV[d]}{M}First", F[d][m]["first"], "{:.1f}")
                macro(f"RbFleet{EV[d]}{M}ISRel", F[d][m]["is_over_own"], "{:.2f}")
        T = {"derate_85": "Derate", "replace_80": "Replace"}
        DM = {"pooled_one": "PoolOne", "protocol_one": "ProtOne", "own_one": "OwnOne", "pooled": "Pool",
              "protocol": "Prot", "own": "Own"}
        DK = {"missed": "Missed", "late_cells": "Late", "early_life_lost": "Lost"}
        for t, Tn in T.items():
            for m, M in DM.items():
                for k, K in DK.items():
                    macro(f"RbDec{Tn}{M}{K}", rb["decisions_one_sided_summary"][t][m][k], "{:.1f}" if k == "missed" else "{:.0f}")
            for m, M in (("pooled", "Pool"), ("protocol", "Prot"), ("own", "Own")):
                macro(f"RbRaw{Tn}{M}Missed", rb["decisions_raw_summary"][t][m], "{:.1f}")
        for m, M in (("pooled_one", "PoolOne"), ("protocol_one", "ProtOne"), ("own_one", "OwnOne")):
            macro(f"RbOneSided{M}Cov", rb["decisions_one_sided_summary"]["coverage_one_sided"][m], "{:.1f}")
        pc = rb["per_cell"]
        for d, v in pc.items():
            macro(f"RbCell{d}N", v["cells"], "{:d}")
            for k, K in (("p5", "PFive"), ("p25", "PQuart"), ("median", "Median"), ("min", "Min"), ("below_85", "BelowEightyFive")):
                macro(f"RbCell{d}{K}", v[k], "{:.0f}" if k == "below_85" else "{:.1f}")
        macro("RbCellMin", min(v["min"] for v in pc.values()), "{:.1f}")
        macro("RbCellWorst", min(pc, key=lambda d: pc[d]["min"]), "{}")
    for name, P in (("external_validation.json", "Xv"), ("external_validation_tongji.json", "Xt")):
        xv = load(name)
        if xv:
            macro(f"{P}FRatio", float(np.mean([r["q_own"] / r["q_label_free"] for r in xv["runs"]])), "{:.2f}")
    bal = section("lodo_balanced_summary", load("lodo_balanced_summary.json"))
    if bal:
        for k, v in bal["summary"].items():
            macro(f"Bal{k}", v, "{:.0f}" if k.endswith("N") else "{:.2f}" if "Rel" in k or "Mae" in k else "{:.1f}")
        for d, v in bal["per_dataset"].items():
            for k, x in v.items():
                macro(f"Bal{d}{k}", x, "{:.2f}" if "Mae" in k or "Rel" in k else "{:.1f}")

    rv = section("review_round3", load("review_round3.json"))
    if rv:
        A = rv["relation_accuracy"]
        for k, tag in (("within5_unsat", "WithinFiveUnsat"), ("within10_unsat", "WithinTenUnsat"),
                       ("within5_all", "WithinFiveAll"), ("within10_all", "WithinTenAll"),
                       ("abs_err_unsat_p50", "MedErrUnsat"), ("abs_err_unsat_p90", "PNinetyErrUnsat"),
                       ("nominal_within10_unsat", "NomWithinTenUnsat")):
            macro(f"RvRel{tag}", A[k], "{:.0f}" if "within" in k else "{:.1f}")
        u = A["under80"]
        macro("RvUnderN", u["n"], "{:d}")
        macro("RvUnderFlagged", u["flagged"], "{:d}")
        macro("RvUnderSens", u["sensitivity"], "{:.0f}")
        macro("RvUnderSpec", u["specificity"], "{:.0f}")
        macro("RvUnderFalse", u["false_alarm"], "{:d}")
        for k, tag in (("0-50", "A"), ("50-80", "B"), ("80-95", "C"), ("95-100", "D")):
            b = A["bands"][k]
            macro(f"RvBand{tag}N", b["n"], "{:d}")
            macro(f"RvBand{tag}Med", b["observed_median"], "{:.0f}")
            macro(f"RvBand{tag}PTen", b["observed_p10"], "{:.0f}")
            macro(f"RvBand{tag}PNinety", b["observed_p90"], "{:.0f}")
        for k, tag in (("nu", "Nu"), ("nu_excl_last", "Excl"), ("nu_first_half", "Half")):
            macro(f"RvSp{tag}", rv["spearman"][k], "{:.2f}")
            v = rv["laboratory"]["variants"][k]
            for m, M in (("start", "Start"), ("protocol", "Prot")):
                macro(f"RvVar{tag}{M}Cov", v[m]["coverage"], "{:.1f}")
                macro(f"RvVar{tag}{M}Min", v[m]["min"], "{:.1f}")
                macro(f"RvVar{tag}{M}NinetyN", v[m]["n_at_least_90"], "{:d}")
                macro(f"RvVar{tag}{M}ISRel", v[m]["is_over_own"], "{:.2f}")
            macro(f"RvVar{tag}Slope", v["slope_mean"], "{:.2f}")
        macro("RvSpN", len(rv["spearman"]["populations"]), "{:d}")
        F = rv["fleet"]
        macro("RvFleetMargin", F["margin_lab_only"], "{:.2f}")
        for d, t in EV.items():
            macro(f"RvFleet{t}Vehicles", F[d]["vehicles"], "{:d}")
            for m, M in (("protocol", "Prot"), ("pooled_online", "PoolOn"), ("rough_fixed", "RoughFix"), ("pooled", "Pool")):
                v = F[d][m]
                for k, tag in (("coverage", "Cov"), ("lo", "Lo"), ("hi", "Hi"), ("first", "First"),
                               ("first_lo", "FirstLo"), ("first_hi", "FirstHi")):
                    macro(f"RvFleet{t}{M}{tag}", v[k], "{:.1f}")
                macro(f"RvFleet{t}{M}Below", v["vehicles_below_80"], "{:d}")
        LD = {"normalized": "Norm", "normalized_fitted": "NormFit", "population_rule": "Pop",
              "population_rule_margin": "PopMargin", "cell_rule": "Cell", "cell_rule_margin": "CellMargin",
              "cell_rule_update": "CellUpdate", "protocol": "Prot"}
        for m, M in LD.items():
            v = rv["laboratory"]["ladder"][m]
            macro(f"RvLab{M}Cov", v["coverage"], "{:.1f}")
            macro(f"RvLab{M}Min", v["min"], "{:.1f}")
            macro(f"RvLab{M}NinetyN", v["n_at_least_90"], "{:d}")
            macro(f"RvLab{M}First", v["first"], "{:.1f}")
            macro(f"RvLab{M}ISRel", v["is_over_own"], "{:.2f}")
            macro(f"RvLab{M}WOwn", v["width_over_own"], "{:.2f}")
        LE = dict(LD, population_rule_all_windows="PopAll", protocol_cell_start="ProtCell")
        for d, e in rv["external"].items():
            for m, M in LE.items():
                macro(f"Rv{d}{M}Cov", e[m]["coverage"], "{:.1f}")
                macro(f"Rv{d}{M}ISRel", e[m]["is_over_own"], "{:.2f}")
                macro(f"Rv{d}{M}First", e[m]["first"], "{:.1f}")
                if "lo" in e[m]:
                    macro(f"Rv{d}{M}Lo", e[m]["lo"], "{:.1f}")
                    macro(f"Rv{d}{M}Hi", e[m]["hi"], "{:.1f}")
            # absolute interval score on the protocol half: the protocol row of review_round3 and the
            # guarded_track row of the external test score the same errors, so their ratio fixes the own-cell IS
            xv = load({"HUST": "external_validation.json", "Tongji": "external_validation_tongji.json"}[d])
            is_own0 = xv["protocol"]["guarded_track"]["interval_score"] / e["protocol"]["is_over_own"]
            for m, M in (("cell_rule", "Cell"), ("cell_rule_margin", "CellMargin"), ("protocol_cell_start", "ProtCell")):
                macro(f"Rv{d}{M}IS", e[m]["is_over_own"] * is_own0, "{:.3f}")
        ST = {"1.0": "One", "1.5": "OneHalf", "2.0": "Two", "3.0": "Three", "margin": "Margin", "pooled": "Pooled",
              "own": "Own"}
        ET = {"fixed": "Fixed", "0.05": "Slow", "0.1": "Base", "0.2": "Fast", "0.4": "Faster", "aci": "Aci",
              "own_history": "Hist"}
        for k, v in rv["laboratory"]["frontier"].items():
            s, e = k.split("|")
            P = f"RvFr{ST[s]}{ET[e]}"
            macro(P + "Cov", v["coverage"], "{:.1f}")
            macro(P + "Min", v["min"], "{:.1f}")
            macro(P + "NinetyN", v["n_at_least_90"], "{:d}")
            macro(P + "First", v["first"], "{:.1f}")
            macro(P + "ISRel", v["is_over_own"], "{:.2f}")
            macro(P + "WOwn", v["width_over_own"], "{:.2f}")

    fv = section("review_round5", load("review_round5.json"))
    if fv:
        D = fv["diagnostic"]
        macro("FvN", D["n"], "{:d}")
        macro("FvNGroups", D["n_groups"], "{:d}")
        macro("FvNUnder", D["n_under80"], "{:d}")
        macro("FvRatioErrMed", D["ratio_error"]["median_factor"], "{:.2f}")
        macro("FvRatioErrPninety", D["ratio_error"]["p90_factor"], "{:.2f}")
        KN = {"dataset": "Dataset", "condition": "Condition", "field": "Field", "unseen": "Unseen"}
        for k, K in KN.items():
            v = D["median_by_kind"][k]
            macro(f"FvKind{K}N", v["n"], "{:d}")
            for a, A in (("median", "Median"), ("q25", "QLo"), ("q75", "QHi"), ("below80", "Below"),
                         ("above95", "Above")):
                macro(f"FvKind{K}{A}", v[a], "{:.1f}" if A in ("Median", "QLo", "QHi") else "{:.0f}")
        PN = {"G": "G", "nominal": "Nom", "half_normal": "Hn", "laplace": "Lap", "logistic_cv": "Log",
              "isotonic_cv": "Iso"}
        for nm, NM in (("oracle", "Or"), ("realistic", "Re")):
            for p, P in PN.items():
                v = D[nm][p]
                macro(f"Fv{NM}{P}MaeUnsat", v["mae_unsat"], "{:.1f}")
                macro(f"Fv{NM}{P}WithinTen", v["within10_unsat"], "{:.0f}")
                macro(f"Fv{NM}{P}Rsq", 100 * v["r2_all"], "{:.0f}")
                for f, Fl in (("fixed80", "Fix"), ("cv_youden", "Cv")):
                    macro(f"Fv{NM}{P}Sens{Fl}", v["flag"][f]["sensitivity"], "{:.0f}")
                    macro(f"Fv{NM}{P}Spec{Fl}", v["flag"][f]["specificity"], "{:.0f}")
        macro("FvReGMaeLo", D["realistic"]["G"]["mae_unsat_ci"][0], "{:.1f}")
        macro("FvReGMaeHi", D["realistic"]["G"]["mae_unsat_ci"][1], "{:.1f}")
        M = fv["margin"]
        macro("FvMarginK", M["K"], "{:d}")
        macro("FvMarginProb", 100 * M["exceed_prob_max_of_K"], "{:.0f}")
        for d in ("HUST", "Tongji"):
            macro(f"Fv{d}F", M[d]["F"], "{:.2f}")
            macro(f"Fv{d}PiNinety", M[d]["pi90"], "{:.2f}")
            macro(f"Fv{d}PiNinetyFive", M[d]["pi95"], "{:.2f}")
        SN = {"pooled": "Pool", "balanced": "Bal", "balanced_margin": "BalMargin", "p75": "PSf",
              "normalized": "Norm", "protocol": "Rough"}
        MN = {"fixed": "Fix", "update": "Up"}
        L = fv["laboratory"]
        for s, S in SN.items():
            for md, MD in MN.items():
                v = L["summary"][f"{s}|{md}"]
                t = f"FvLab{S}{MD}"
                macro(t + "Cov", v["coverage"], "{:.1f}")
                macro(t + "Min", v["min"], "{:.1f}")
                macro(t + "NinetyN", v["n_at_least_90"], "{:d}")
                macro(t + "First", v["first"], "{:.1f}")
                macro(t + "ISRel", v["is_over_own"], "{:.2f}")
                macro(t + "WOwn", v["width_over_own"], "{:.2f}")
                pr = [L["per_dataset"][d][f"{s}|{md}"]["is_over_own"] for d in L["per_dataset"]]
                macro(t + "ISRelMin", min(pr), "{:.2f}")
                macro(t + "ISRelMax", max(pr), "{:.2f}")
                for d in L["per_dataset"]:
                    macro(f"FvLab{d}{S}{MD}Cov", L["per_dataset"][d][f"{s}|{md}"]["coverage"], "{:.1f}")
        macro("FvBalMarginFactorMin", min(L["balanced_margin_factor"].values()), "{:.1f}")
        macro("FvBalMarginFactorMax", max(L["balanced_margin_factor"].values()), "{:.1f}")
        CN = {"protocol|update": "Rough", "pooled|update": "Pool", "balanced|update": "Bal",
              "balanced_margin|update": "BalMargin", "p75|update": "PSf", "normalized|update": "Norm",
              "protocol|fixed": "RoughFix", "pooled|fixed": "PoolFix"}
        for k, K in CN.items():
            if k not in L["cells"]:
                continue
            v = L["cells"][k]
            t = f"FvCell{K}"
            macro(t + "MeanLo", v["mean"]["lo"], "{:.1f}")
            macro(t + "MeanHi", v["mean"]["hi"], "{:.1f}")
            macro(t + "MinLo", v["min"]["lo"], "{:.1f}")
            macro(t + "MinHi", v["min"]["hi"], "{:.1f}")
            macro(t + "Weighted", v["cell_weighted_mean"], "{:.1f}")
            macro(t + "Worst", v["cell_min"], "{:.1f}")
            macro(t + "Below", v["cells_below80"], "{:d}")
            for d, x in v["per_dataset"].items():
                macro(f"{t}{d}Lo", x["lo"], "{:.1f}")
                macro(f"{t}{d}Hi", x["hi"], "{:.1f}")
                macro(f"{t}{d}Weighted", x["cell_weighted"], "{:.1f}")
                macro(f"{t}{d}Worst", x["cell_min"], "{:.1f}")
                macro(f"{t}{d}Cells", x["n_cells"], "{:d}")
        worst = min(L["cells"]["protocol|update"]["per_dataset"].items(), key=lambda kv: kv[1]["cell_min"])
        macro("FvCellRoughWorstName", worst[0], "{}")
        for d, e in fv["external"].items():
            for s, S in SN.items():
                for md, MD in MN.items():
                    v = e[f"{s}|{md}"]
                    t = f"Fv{d}{S}{MD}"
                    macro(t + "Cov", v["coverage"], "{:.1f}")
                    macro(t + "Lo", v["lo"], "{:.1f}")
                    macro(t + "Hi", v["hi"], "{:.1f}")
                    macro(t + "ISRel", v["is_over_own"], "{:.2f}")
        for t, T in (("derate_85", "Derate"), ("replace_80", "Replace")):
            macro(f"FvDec{T}BreakEven", fv["decisions"][t]["break_even_protocol_vs_pooled_update"], "{:.1f}")

    sx = section("review_round6", load("review_round6.json"))
    if sx:
        SN6 = {"pooled": "Pool", "balanced": "Bal", "balanced_margin": "BalMargin", "p75": "PSf",
               "normalized": "Norm", "protocol": "Rough", "first_free": "FirstFree", "pre_free": "PreFree", "pre_guard": "PreGuard", "own": "Own"}
        MN6 = {"fixed": "Fix", "update": "Up"}
        L = sx["laboratory"]
        for s, S in SN6.items():
            for md, MD in MN6.items():
                k = f"{s}|{md}"
                if k not in L["summary"]:
                    continue
                v = L["summary"][k]
                t = f"SxLab{S}{MD}"
                for a, A, f in (("coverage", "Cov", "{:.1f}"), ("min", "Min", "{:.1f}"), ("n_at_least_90", "NinetyN", "{:d}"),
                                ("first", "First", "{:.1f}"), ("is_over_own", "ISRel", "{:.2f}"),
                                ("cells_below80", "Below", "{:d}"), ("mean_lo", "MeanLo", "{:.1f}"),
                                ("mean_hi", "MeanHi", "{:.1f}"), ("min_lo", "MinLo", "{:.1f}"), ("min_hi", "MinHi", "{:.1f}")):
                    macro(t + A, v[a], f)
                for d, x in L["cells"][k]["per_dataset"].items():
                    macro(f"SxLab{d}{S}{MD}Cov", L["per_dataset"][d][k]["coverage"], "{:.1f}")  # mean over seeds
                    macro(f"SxLab{d}{S}{MD}Lo", x["lo"], "{:.1f}")
                    macro(f"SxLab{d}{S}{MD}Hi", x["hi"], "{:.1f}")
                    macro(f"SxLab{d}{S}{MD}Worst", x["cell_min"], "{:.1f}")
                    macro(f"SxLab{d}{S}{MD}Below", x["cells_below80"], "{:d}")
                    macro(f"SxLab{d}{S}{MD}ISRel", L["per_dataset"][d][k]["is_over_own"], "{:.2f}")
        KT = {0.5: "Half", 0.75: "ThreeQ", 1.0: "One", 1.25: "OneQ", 1.5: "OneHalf", 1.75: "OneThreeQ", 2.0: "Two",
              2.5: "TwoHalf", 3.0: "Three", 4.0: "Four"}
        WN = {"pooled": "Pool", "balanced": "Bal", "normalized": "Norm", "rough": "Rough"}
        for w, Wn in WN.items():
            for kk, K in KT.items():
                v = L["summary"][f"sweep|{w}|{kk:g}"]
                t = f"SxSw{Wn}{K}"
                for a, A, f in (("coverage", "Cov", "{:.1f}"), ("min", "Min", "{:.1f}"), ("n_at_least_90", "NinetyN", "{:d}"),
                                ("is_over_own", "ISRel", "{:.2f}"), ("cells_below80", "Below", "{:d}"),
                                ("min_lo", "MinLo", "{:.1f}"), ("min_hi", "MinHi", "{:.1f}")):
                    macro(t + A, v[a], f)
            c = sx["cv_multiplier"][w]
            t = f"SxCv{Wn}"
            for a, A, f in (("coverage", "Cov", "{:.1f}"), ("min", "Min", "{:.1f}"), ("n_at_least_90", "NinetyN", "{:d}"),
                            ("is_over_own", "ISRel", "{:.2f}")):
                macro(t + A, c[a], f)
            ks = [x["k"] for x in c["per_dataset"].values()]
            macro(t + "KMin", min(ks), "{:g}")
            macro(t + "KMax", max(ks), "{:g}")
        macro("SxKMax", max(KT), "{:g}")
        for d, e in sx["external"].items():
            macro(f"SxExt{d}Halves", e["n_halves"], "{:d}")
            for s, S in SN6.items():
                for md, MD in MN6.items():
                    v = e[f"{s}|{md}"]
                    t = f"SxExt{d}{S}{MD}"
                    macro(t + "Cov", v["coverage"], "{:.1f}")
                    macro(t + "Lo", v["lo"], "{:.1f}")
                    macro(t + "Hi", v["hi"], "{:.1f}")
                    macro(t + "First", v["first"], "{:.1f}")
                    macro(t + "ISRel", v["is_over_own"], "{:.2f}")
                    macro(t + "IS", 100 * v["is"], "{:.3f}")
            for kk, K in (("1", "One"), ("5", "Five"), ("10", "Ten"), ("25", "TwentyFive"), ("50", "Fifty"), ("0", "Never")):
                macro(f"SxExt{d}Sparse{K}Cov", e[f"sparse|{kk}"]["coverage"], "{:.1f}")
        dif = [(d, k, abs(v["coverage"] - v["first_half_coverage"])) for d, e in sx["external"].items()
               for k, v in e.items() if isinstance(v, dict)]
        macro("SxExtDiffUpMax", max(x for d, k, x in dif if k.endswith("|update")), "{:.1f}")
        macro("SxExtDiffFixMax", max(x for d, k, x in dif if k.endswith("|fixed") and not k.startswith("own")), "{:.1f}")
        macro("SxExtDiffTongjiOwn", [x for d, k, x in dif if d == "Tongji" and k == "own|fixed"][0], "{:.1f}")
        GN = {"MIT": "MIT", "RWTH": "RWTH", "XJTU": "XJTU", "BIT": "BIT", "CALCE": "CALCE", "Oxford": "Oxford",
              "NASA": "NASA", "EV1": "EvOne", "EV2": "EvTwo"}
        mg = load("review_round5.json")["margin"]
        for x in mg["loo"]:
            t = f"SxLoo{GN[x['group']]}"
            macro(t + "Factor", x["factor"], "{:.2f}")
            macro(t + "PiNinety", x["pi90"], "{:.2f}")
            macro(t + "PiNinetyFive", x["pi95"], "{:.2f}")
            macro(t + "Margin", x["max_loo_margin"], "{:.2f}")
        for k, K in (("pi90", "PiNinety"), ("pi95", "PiNinetyFive"), ("max_loo_margin", "Margin")):
            macro(f"SxLooExceed{K}", mg["loo_exceed"][k], "{:d}")
        lm = sx["lab_margins"]
        macro("SxMarginMin", lm["min"], "{:.1f}")
        macro("SxMarginMax", lm["max"], "{:.1f}")
        for d, x in lm["per_dataset"].items():
            macro(f"SxMargin{d}", x, "{:.1f}")
        ck = sx["checks"]
        macro("SxCheckRatioPninety", ck["ratio_error_p90_factor"], "{:.4f}")
        macro("SxCheckMargin", ck["frozen_margin"], "{:.4f}")
        macro("SxCheckPoolLo", ck["pool_fixed_mean_lo"], "{:.2f}")
        macro("SxCheckQLo", ck["transfer_coverage_q25"], "{:.2f}")

    hl = section("horizon_lodo_calibration", load("horizon_lodo_calibration.json"))
    if hl:
        HN = {"5": "Five", "10": "Ten", "25": "TwentyFive", "50": "Fifty"}
        HM = {"pooled": "Pool", "pooled_online": "PoolOn", "pooled_scaled": "PoolSc", "rough": "Rough",
              "rough_online": "RoughOn", "rough_scaled": "RoughSc", "own": "Own"}
        for h, H in HN.items():
            if h not in hl["summary"]:
                continue
            s = hl["summary"][h]
            macro(f"Hl{H}MaeNet", s["mae_network"], "{:.2f}")
            macro(f"Hl{H}MaePers", s["mae_persistence"], "{:.2f}")
            macro(f"Hl{H}N", len(s["datasets"]), "{:d}")
            macro(f"Hl{H}Datasets", ", ".join(s["datasets"]), "{}")
            for m, M in HM.items():
                v = s[m]
                for k, tag, f in (("coverage", "Cov", "{:.1f}"), ("min", "Min", "{:.1f}"), ("n_at_least_90", "NinetyN", "{:d}"),
                                  ("first", "First", "{:.1f}"), ("is_over_own", "ISRel", "{:.2f}"),
                                  ("shared_coverage", "SharedCov", "{:.1f}"), ("shared_min", "SharedMin", "{:.1f}")):
                    macro(f"Hl{H}{M}{tag}", v[k], f)
            for d, x in hl["per_dataset"][h].items():
                macro(f"Hl{H}{d}Cells", x["cells"], "{:d}")
                macro(f"Hl{H}{d}MaeNet", x["mae_network"], "{:.2f}")
                macro(f"Hl{H}{d}MaePers", x["mae_persistence"], "{:.2f}")
                for m, M in HM.items():
                    macro(f"Hl{H}{d}{M}Cov", x[m]["coverage"], "{:.1f}")
                    macro(f"Hl{H}{d}{M}First", x[m]["first"], "{:.1f}")
                    if x["shared_predictor"]:
                        macro(f"Hl{H}{d}{M}SharedCov", x["shared_predictor"][m], "{:.1f}")

    lt = section("review_round8", load("review_round8.json"))
    if lt:  # late measured outcomes (Lt<Step><Every><Late>...)
        LN = {0: "Zero", 5: "Five", 10: "Ten", 25: "TwentyFive", 50: "Fifty", 100: "Hundred"}
        EN = {1: "One", 10: "Ten"}
        for key, v in lt["laboratory"]["summary"].items():
            if key == "fixed":
                t = "LtFixed"
            else:
                st, ev, la = key.split("|")
                t = f"Lt{'Full' if st == 'full' else 'Sc'}{EN[int(ev)]}{LN[int(la)]}"
            macro(t + "Cov", v["coverage"], "{:.1f}")
            macro(t + "Min", v["min"], "{:.1f}")
            macro(t + "NinetyN", v["n_at_least_90"], "{:d}")
            macro(t + "ISRel", v["is_over_own"], "{:.2f}")
            macro(t + "WOwn", v["width_over_own"], "{:.1f}")
            macro(t + "Worst", v["worst"], "{}")
            for d, e in lt["external"].items():
                macro(t + d + "Cov", e[key]["coverage"], "{:.1f}")
        for d, e in lt["external"].items():
            full = [e[f"full|1|{la}"]["coverage"] for la in LN]
            macro(f"Lt{d}FullOneMin", min(full), "{:.1f}")
            macro(f"Lt{d}FullOneMax", max(full), "{:.1f}")

    de = section("decision_energy", load("decision_energy.json"))
    if de:  # simulated energy-service consequences of the threshold decisions (De<Lab|Ext><T><Method><Metric>)
        DT = {"derate_85": "Derate", "replace_80": "Replace"}
        DM = {"point": "Point", "pooled_fixed": "PoolFixed", "pooled_track": "PoolTrack", "noise_fixed": "NoiseFixed",
              "noise_track": "NoiseTrack", "own_cells": "Own"}
        DK = {"missed": ("Missed", "{:.1f}"), "late_cells": ("Late", "{:.1f}"), "exposure_efc": ("Expo", "{:.2f}"),
              "service_lost": ("Lost", "{:.1f}"), "healthy_retired": ("Retired", "{:.1f}"),
              "healthy_lost": ("HLost", "{:.1f}"), "width": ("Width", "{:.1f}")}
        for g, G in (("laboratory", "Lab"), ("external", "Ext")):
            for t, T in DT.items():
                macro(f"De{G}{T}NPop", len(de[g][t]["populations"]), "{:d}")
                for m, M in DM.items():
                    s = de[g][t][m]
                    for k, (K, f) in DK.items():
                        if s.get(k) is None:
                            continue
                        macro(f"De{G}{T}{M}{K}", s[k], f)
                        macro(f"De{G}{T}{M}{K}Max", s[k + "_max"], f)
                        macro(f"De{G}{T}{M}{K}Lo", s[k + "_ci"][0], f)
                        macro(f"De{G}{T}{M}{K}Hi", s[k + "_ci"][1], f)
                for d, P in de[g]["per_population"].items():
                    macro(f"De{d}{T}NCross", round(P[t]["point"]["n_cross"]), "{:d}")
                    macro(f"De{d}{T}NHealthy", round(P[t]["point"]["n_healthy"]), "{:d}")
                    for m, M in DM.items():
                        for k, (K, f) in DK.items():
                            if P[t][m].get(k) is not None:
                                macro(f"De{d}{T}{M}{K}", P[t][m][k], f)

    lc = section("loco_transfer", load("loco_transfer.json"))
    if lc:  # leave one chemistry out (Lc<Group><Dataset><Method><Metric>)
        LM = {"pooled_fixed": "PoolFixed", "pooled_track": "PoolTrack", "noise_fixed": "NoiseFixed",
              "noise_track": "NoiseTrack", "own_cells": "Own"}
        covs = []
        for G, v in lc["results"].items():
            for d, r in v.items():
                macro(f"Lc{G}{d}Margin", r["margin"], "{:.2f}")
                for m, M in LM.items():
                    if m not in r:
                        continue
                    macro(f"Lc{G}{d}{M}Cov", r[m]["coverage"], "{:.1f}")
                    macro(f"Lc{G}{d}{M}First", r[m]["first"], "{:.1f}")
                    macro(f"Lc{G}{d}{M}Width", r[m]["width"], "{:.2f}")
                    if "own_cells" in r:
                        macro(f"Lc{G}{d}{M}ISRel", r[m]["interval_score"] / r["own_cells"]["interval_score"], "{:.2f}")
                covs.append(r["noise_track"]["coverage"])
                if d in lc["lodo_noise_track"]:
                    macro(f"Lc{G}{d}LodoCov", lc["lodo_noise_track"][d], "{:.1f}")
        macro("LcNoiseTrackMin", min(covs), "{:.1f}")
        macro("LcNoiseTrackMax", max(covs), "{:.1f}")
        macro("LcN", len(covs), "{:d}")
        macro("LcSeeds", len(lc["seeds"]), "{:d}")

    bm = section("bms_footprint", load("bms_footprint.json"))
    if bm:  # computational footprint on one desktop CPU thread (not an embedded device)
        macro("BmStartUs", bm["start_us"], "{:.1f}")
        macro("BmUpdateUs", bm["update_us"], "{:.1f}")
        macro("BmUpdateLateUs", bm["update_late_d25_us"], "{:.1f}")
        macro("BmStateBytes", bm["state_bytes_per_cell"]["total_no_lag"], "{:d}")
        macro("BmLagBytes", bm["state_bytes_per_cell"]["lag_queue_float32_d25"], "{:d}")
        p = bm["predictor"]
        macro("BmParams", p["params"], "{:,d}")
        macro("BmWeightsKb", p["weights_kb_float32"], "{:.0f}")
        macro("BmMFlops", p["flops_per_pass"] / 1e6, "{:.2f}")
        macro("BmMMacs", p["macs_per_pass"] / 1e6, "{:.2f}")
        macro("BmPassMs", p["pass_ms"], "{:.2f}")
        macro("BmMcMs", p["mc_mean_ms"], "{:.1f}")
        macro("BmPeakMb", bm["process_peak_working_set_mb"], "{:.0f}")

    cm = section("decision_cost_model", load("decision_cost_model.json"))
    if cm:  # break-even late-cost ratios of the protocol against each other half-width (Cm<Fc|Tp>...)
        CT = {"derate_85": "Derate", "replace_80": "Replace"}
        CM = {"point": "Point", "pooled_fixed": "PoolFixed", "pooled_track": "PoolTrack", "own_cells": "Own"}

        def rr(name, v):  # break-even ratios: infinity (never cheaper) printed as a symbol
            if v == float("inf"):
                macro(name, "$\\infty$", "{}")
            else:
                macro(name, v, "{:.1f}")
        for t, T in CT.items():
            for m, M in CM.items():
                rr(f"CmFc{T}{M}", cm["forecast_counts"][t]["break_even"][m])
                for var, V_ in (("crossing", "Cross"), ("all_cells", "All")):
                    b = cm["throughput"]["laboratory"][t]["break_even"][var][m]
                    rr(f"CmTp{T}{V_}{M}", b["r_star"])
                    rr(f"CmTp{T}{V_}{M}Lo", b["lo"])
                    rr(f"CmTp{T}{V_}{M}Hi", b["hi"])
            for m, M in {**CM, "noise_track": "NoiseTrack"}.items():
                v = cm["throughput"]["laboratory"][t]["methods"][m]
                macro(f"CmTp{T}{M}HealthyForgone", v["forgone_all"], "{:.1f}")
                macro(f"CmTp{T}{M}LateAll", v["late_all"], "{:.1f}")
            macro(f"CmTp{T}NPop", len(cm["throughput"]["laboratory"][t]["populations"]), "{:d}")
        macro("CmBoot", cm["bootstrap"], "{:d}")

    # SOH points per standardized unit, from the tracked figure inputs (no cache needed)
    _fi = os.path.join("outputs", "figure_inputs.npz")
    if os.path.exists(_fi):
        _std = np.load(_fi)["soh_std"].astype(float)
        assert np.allclose(_std, _std[0]), "one common SOH scale expected"
        macro("SohPointsPerZ", 100 * float(_std[0]), "{:.2f}")
