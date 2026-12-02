# Changes that affect reported results

The current values are in `results_registry.json`. Everything below was rerun from the raw data after
these changes; no number from an earlier version is reused.

## Data

- **Cycle selection by physical rules.** Which cycles measure capacity is decided by rules on current,
  voltage limits, and recorded time in the loaders and `selection.py`, with per-cycle capacities
  extracted once by `extract_cycles.py`. The rows each rule removes are recorded.
- **MIT.** Batteries tested in two batches had two records; they are joined into one record with one
  reference, so no battery can be in two sets.
- **XJTU.** In batches 3–6 most discharges change the current or stop early, and in batch 6 most are timed
  discharges that measure no capacity. Each batch now keeps the one full discharge it repeats.
- **CALCE.** Capacity is the rise of the charge counter within a cycle (the counter restarts in some files
  and not in others), checked against the integral of the measured current; duplicated cycles are removed.
  Loader: `calce_loader.py`.
- **RWTH.** The partial first cycle of each session is removed, and capacity is that of the 3.5–3.9 V
  window in which the cells were aged; a cell with a faulty reference and empty raw files are handled
  explicitly.
- **NASA.** The cells with one discharge current and one ambient temperature each are used; aborted
  discharges are removed.
- **Standardization.** One mean and standard deviation for all datasets, from training cells only, so
  every error is on one SOH scale and a left-out dataset needs none of its own statistics.

## Model

- The network predicts the change from the last SOH value, sees the window and its difference from that
  value, and is trained on the absolute error; these choices were made on validation cells.

## Analyses added

- Error-scale law over all transfers (`transfer_law.py`) and what sets the scale (`error_sources.py`).
- Interval score, widths, and cell-bootstrap intervals in SOH points (`interval_metrics.py`).
- Dependence between windows (`exchangeability_check.py`).
- Operating conditions (`charging_metadata.py`, `charging_sensitivity.py`, `operating_condition_test.py`).
- Leave-one-dataset-out models standardized on source cells only, with DANN, MMD, and fine-tuning
  (`lodo_transfer.py`, `transfer_da_sensitivity.py`, `lodo_transfer_summary.py`).
- Online updating (`online_calibration.py`) and its start from the history noise (`noise_start_online.py`).
- Half-width from the history noise without target labels (`label_free_transfer.py`), the rule fixed
  before the external test (`freeze_label_free_law.py`), and the external test on HUST
  (`hust_loader.py`, `external_validation.py`).
- Controlled simulation (`simulation_scale_law.py`).
- Robustness of the error-scale law: the curve without the source and the target population of each
  transfer, a two-way cluster bootstrap over populations, and other scale ratios as predictors
  (`transfer_law_robustness.py`).
- The network retrained with input windows of 10, 30, and 50 cycles: own calibration, per-cell coverage,
  non-overlapping windows, the law, and the noise relation (`window_length_check.py`).
- Width against safety of the noise start: start multiple and update step (`efficiency_tradeoff.py`).
- When the history noise stands for the error: ratio of the observed to the rule's error quantile by
  ageing stage, charging condition, temperature, and chemistry (`noise_mechanism.py`).
- Second external test on the Tongji NCA/NCM dataset with the same fixed rule and protocol
  (`tongji_loader.py`, `external_validation.py --dataset tongji`); its plan was written before the files
  were downloaded (`outputs/external2_plan.json`).
- What the intervals change in decisions: derating at 85% and replacement at 80% SOH taken on the
  lower bound, scored as missed forecasts, late cells, and service given up, on the seven left-out
  datasets and both external datasets (`decision_consequences.py`).
- How far the error-scale law extends: its error on each of the eleven populations it was not fitted on,
  with an order-statistic and a normal prediction bound for the next population (`law_new_population.py`).
- Every reported bootstrap interval now uses 10,000 resamples (`config.N_BOOT`); only the interval
  bounds changed.

## Analyses removed

- MWHC, the nested HGC-CP hyperparameter search scored on test windows, the dataset-level Wilcoxon test,
  and the earlier leave-one-dataset-out scripts were removed; their questions are answered by the
  analyses above (HGC-CP with its design chosen on validation data only remains in
  `hgc_cp_validation_only.py`).

## Checks

- `tests/check_headline_numbers.py` rebuilds the source split of every left-out model from its rule and
  checks that the standardization uses source cells only.
- The registry marks a value as undefined, not missing, where it cannot exist (the intraclass
  correlation of a dataset with one cell).
