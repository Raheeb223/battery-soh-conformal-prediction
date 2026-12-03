"""
End-to-end pipeline driver: the run order in REPRODUCIBILITY.md as executable code.

SAFE BY DEFAULT: running this with no arguments only PRINTS the plan (what
would run, and whether its output already exists) -- it does not retrain or
overwrite anything. To avoid silently overwriting a verified result or retraining without a
reason, every step is skipped by default if its primary output file already
exists. Use --execute
to actually run, and --force to rerun steps whose output already exists
(use deliberately, not as a default habit -- a forced rerun of a GPU
training step takes real time and will overwrite a result someone may be
relying on being stable).

Run:
    python run_all.py                 # print the plan only, run nothing
    python run_all.py --execute       # run every step whose output is missing
    python run_all.py --execute --only preprocessing train   # run specific steps
    python run_all.py --execute --force --only lodo_transfer # force a rerun
"""
import argparse
import os
import subprocess
import sys

import config

STEPS = [
    # (name, command, primary output that marks the step as done)
    ("extract_cycles", [sys.executable, "extract_cycles.py"], os.path.join(config.CACHE_DIR, "raw_cycles/RWTH.pkl")),
    ("preprocessing", [sys.executable, "preprocessing.py"], os.path.join(config.CACHE_DIR, "processed.npz")),
    ("data_layer", [sys.executable, "tests/check_data_layer.py"], "data_layer_report.json"),
    ("experiments", [sys.executable, "experiments.py"], os.path.join(config.OUTPUT_DIR, "experiment_summary.json")),
    ("val_predictions", [sys.executable, "generate_val_predictions.py"], os.path.join(config.OUTPUT_DIR, "conformal_groupwise_predictions_val.npz")),
    ("repeated_split", [sys.executable, "repeated_split_experiment.py"], os.path.join(config.OUTPUT_DIR, "repeated_split_summary.json")),
    ("split_replication", [sys.executable, "split_replication.py"], os.path.join(config.OUTPUT_DIR, "split_replication.json")),
    ("deep_ensemble", [sys.executable, "deep_ensemble.py"], os.path.join(config.OUTPUT_DIR, "deep_ensemble.json")),
    ("deep_ensemble_splits", [sys.executable, "deep_ensemble_splits.py"], os.path.join(config.OUTPUT_DIR, "deep_ensemble_splits.json")),
    ("horizon_experiment", [sys.executable, "horizon_experiment.py"], os.path.join(config.OUTPUT_DIR, "horizon_experiment.json")),
    ("train_cqr", [sys.executable, "train_cqr.py"], os.path.join(config.OUTPUT_DIR, "cqr_groupwise_results.json")),
    ("lodo_transfer", [sys.executable, "lodo_transfer.py"], os.path.join(config.OUTPUT_DIR, "transfer_NASA_seed44.npz")),
    ("transfer_da", [sys.executable, "transfer_da_sensitivity.py"], os.path.join(config.OUTPUT_DIR, "transfer_da_CALCE_seed44.npz")),
    ("field_preprocessing", [sys.executable, "field_preprocessing.py"], os.path.join(config.CACHE_DIR, "field_processed.npz")),
    ("field_check", [sys.executable, "field_check.py"], os.path.join(config.OUTPUT_DIR, "field_check.json")),
    ("baseline_conformal_coverage", [sys.executable, "baseline_conformal_coverage.py"], os.path.join(config.OUTPUT_DIR, "baseline_conformal_results.json")),
    ("persistence_baselines", [sys.executable, "persistence_baselines.py"], os.path.join(config.OUTPUT_DIR, "persistence_baselines.json")),
    ("hierarchical_calibration", [sys.executable, "hierarchical_calibration_v2.py"], os.path.join(config.OUTPUT_DIR, "hierarchical_calibration_v2.json")),
    ("borrowing_variants", [sys.executable, "borrowing_variants.py"], os.path.join(config.OUTPUT_DIR, "borrowing_variants.json")),
    ("hgc_cp_validation_only", [sys.executable, "hgc_cp_validation_only.py"], os.path.join(config.OUTPUT_DIR, "hgc_cp_validation_only.json")),
    ("calibration_size_sensitivity", [sys.executable, "calibration_size_sensitivity.py"], os.path.join(config.OUTPUT_DIR, "calibration_size_sensitivity.json")),
    ("budget_across_splits", [sys.executable, "budget_across_splits.py"], os.path.join(config.OUTPUT_DIR, "budget_across_splits.json")),
    ("predictor_consistent_recalibration", [sys.executable, "predictor_consistent_recalibration.py"], os.path.join(config.OUTPUT_DIR, "predictor_consistent_recalibration.json")),
    ("pooled_vs_groupwise_bootstrap", [sys.executable, "pooled_vs_groupwise_bootstrap.py"], os.path.join(config.OUTPUT_DIR, "pooled_vs_groupwise_bootstrap.json")),
    ("deterministic_predictor", [sys.executable, "deterministic_predictor_comparison.py"], os.path.join(config.OUTPUT_DIR, "deterministic_predictor_results.json")),
    ("deployability", [sys.executable, "deployability_benchmark.py"], os.path.join(config.OUTPUT_DIR, "deployability_results.json")),
    ("interval_metrics", [sys.executable, "interval_metrics.py"], os.path.join(config.OUTPUT_DIR, "interval_metrics.json")),
    ("exchangeability_check", [sys.executable, "exchangeability_check.py"], os.path.join(config.OUTPUT_DIR, "exchangeability_check.json")),
    ("charging_metadata", [sys.executable, "charging_metadata.py"], os.path.join(config.OUTPUT_DIR, "charging_metadata.json")),
    ("charging_sensitivity", [sys.executable, "charging_sensitivity.py"], os.path.join(config.OUTPUT_DIR, "charging_sensitivity.json")),
    ("error_sources", [sys.executable, "error_sources.py"], os.path.join(config.OUTPUT_DIR, "error_sources.json")),
    ("operating_condition_test", [sys.executable, "operating_condition_test.py"], os.path.join(config.OUTPUT_DIR, "operating_condition_test.json")),
    ("lodo_transfer_summary", [sys.executable, "lodo_transfer_summary.py"], os.path.join(config.OUTPUT_DIR, "lodo_transfer_summary.json")),
    ("transfer_law", [sys.executable, "transfer_law.py"], os.path.join(config.OUTPUT_DIR, "transfer_law.json")),
    ("online_calibration", [sys.executable, "online_calibration.py"], os.path.join(config.OUTPUT_DIR, "online_calibration.json")),
    ("field_target_free", [sys.executable, "field_target_free.py"], os.path.join(config.OUTPUT_DIR, "field_target_free.json")),
    ("label_free_transfer", [sys.executable, "label_free_transfer.py"], os.path.join(config.OUTPUT_DIR, "label_free_transfer.json")),
    # the frozen rule is written once and never refitted (the script refuses to overwrite it)
    ("freeze_label_free_law", [sys.executable, "freeze_label_free_law.py"], os.path.join(config.OUTPUT_DIR, "label_free_law_frozen.json")),
    ("external_validation", [sys.executable, "external_validation.py"], os.path.join(config.OUTPUT_DIR, "external_validation.json")),
    ("simulation_scale_law", [sys.executable, "simulation_scale_law.py"], os.path.join(config.OUTPUT_DIR, "simulation_scale_law.json")),
    ("noise_start_online", [sys.executable, "noise_start_online.py"], os.path.join(config.OUTPUT_DIR, "noise_start_online.json")),
    ("field_repeats", [sys.executable, "field_repeats.py"], os.path.join(config.OUTPUT_DIR, "field_repeats.json")),
    ("transfer_law_robustness", [sys.executable, "transfer_law_robustness.py"], os.path.join(config.OUTPUT_DIR, "transfer_law_robustness.json")),
    ("window_length_check", [sys.executable, "window_length_check.py"], os.path.join(config.OUTPUT_DIR, "window_length_check.json")),
    ("efficiency_tradeoff", [sys.executable, "efficiency_tradeoff.py"], os.path.join(config.OUTPUT_DIR, "efficiency_tradeoff.json")),
    ("noise_mechanism", [sys.executable, "noise_mechanism.py"], os.path.join(config.OUTPUT_DIR, "noise_mechanism.json")),
    ("external_validation_tongji", [sys.executable, "external_validation.py", "--dataset", "tongji"],
     os.path.join(config.OUTPUT_DIR, "external_validation_tongji.json")),
    ("decision_consequences", [sys.executable, "decision_consequences.py"],
     os.path.join(config.OUTPUT_DIR, "decision_consequences.json")),
    ("law_new_population", [sys.executable, "law_new_population.py"],
     os.path.join(config.OUTPUT_DIR, "law_new_population.json")),
    ("deployment_checks", [sys.executable, "deployment_checks.py"],
     os.path.join(config.OUTPUT_DIR, "deployment_checks.json")),
    ("horizon_calibration", [sys.executable, "horizon_calibration.py"],
     os.path.join(config.OUTPUT_DIR, "horizon_calibration.json")),
    ("lodo_balanced", [sys.executable, "lodo_balanced.py"],
     os.path.join(config.OUTPUT_DIR, "transfer_balanced_NASA_seed42.npz")),
    ("lodo_balanced_summary", [sys.executable, "lodo_balanced_summary.py"],
     os.path.join(config.OUTPUT_DIR, "lodo_balanced_summary.json")),
    ("review_baselines", [sys.executable, "review_baselines.py"],
     os.path.join(config.OUTPUT_DIR, "review_baselines.json")),
    ("review_round3", [sys.executable, "review_round3.py"],
     os.path.join(config.OUTPUT_DIR, "review_round3.json")),
    ("lodo_horizon", [sys.executable, "lodo_horizon.py"],
     os.path.join(config.OUTPUT_DIR, "lodo_horizon50_CALCE.npz")),
    ("horizon_lodo_calibration", [sys.executable, "horizon_lodo_calibration.py"],
     os.path.join(config.OUTPUT_DIR, "horizon_lodo_calibration.json")),
    ("review_round5", [sys.executable, "review_round5.py"],
     os.path.join(config.OUTPUT_DIR, "review_round5.json")),
    ("review_round6", [sys.executable, "review_round6.py"],
     os.path.join(config.OUTPUT_DIR, "review_round6.json")),
    ("results_registry", [sys.executable, "make_results_registry.py"],
     None),  # always safe/cheap to rerun -- just aggregates existing JSON
]

# Steps that train a model on the GPU and take non-trivial wall-clock time --
# flagged so --execute without --only prints a warning before launching all
# of them back to back.
GPU_HEAVY = {"experiments", "repeated_split", "deep_ensemble", "deep_ensemble_splits", "horizon_experiment",
             "train_cqr", "lodo_transfer", "transfer_da", "field_check", "lodo_balanced", "lodo_horizon"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="actually run steps (default: print plan only)")
    parser.add_argument("--force", action="store_true", help="rerun a step even if its output already exists")
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these step names")
    args = parser.parse_args()

    steps = [s for s in STEPS if args.only is None or s[0] in args.only]
    if args.only:
        unknown = set(args.only) - {s[0] for s in STEPS}
        if unknown:
            print(f"[!] unknown step name(s): {unknown}. Valid: {[s[0] for s in STEPS]}")
            return

    gpu_heavy_in_plan = [s[0] for s in steps if s[0] in GPU_HEAVY]
    if args.execute and gpu_heavy_in_plan and not args.only:
        print(f"[!] about to run {len(gpu_heavy_in_plan)} GPU-heavy step(s) back to back: "
              f"{gpu_heavy_in_plan}. This can take many hours; --only runs "
              f"one at a time.")

    for name, cmd, output_check, *stdout_log in steps:
        exists = output_check is not None and os.path.exists(output_check)
        skip = exists and not args.force
        status = "SKIP (output exists)" if skip else ("RUN" if args.execute else "WOULD RUN")
        print(f"[{status}] {name:40s} -> {' '.join(cmd)}" + (f" > {stdout_log[0]}" if stdout_log else ""))
        if args.execute and not skip:
            if stdout_log:
                with open(stdout_log[0], "w", encoding="utf-8") as fh:
                    result = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
            else:
                result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"[!] {name} exited with code {result.returncode} -- stopping (fix before continuing).")
                return

    if not args.execute:
        print("\n(dry run only -- pass --execute to actually run these steps)")


if __name__ == "__main__":
    main()
