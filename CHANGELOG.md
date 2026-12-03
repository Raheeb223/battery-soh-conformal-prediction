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
- What the protocol needs and costs in use (`deployment_checks.py`): the online update with SOH measured
  only after every k-th forecast; an outcome-free flag for history noise below the fitted range, with the
  rule's coverage without its margin for flagged and unflagged cells; coverage and width against the number
  of forecasts a cell has had; and the fleet results with exactly repeated labels removed.
- Second review round. The error-scale law is now called an empirical scale-ratio relation and is
  compared with a logistic curve fitted to the coverages; errors on unsaturated transfers, the median and
  interquartile range of coverage, and the composition of the 333 transfers are reported
  (`review_baselines.py`). New baselines: normalized (locally adaptive) and weighted conformal prediction,
  ACI and own-history calibration from the roughness start, persistence calibrated by the protocol, the
  protocol on the fleet, one-sided lower bounds for decisions, and per-cell coverage. The protocol at
  horizons of 10 and 50 cycles (`horizon_calibration.py`) and dataset-balanced training
  (`lodo_balanced.py`, `lodo_balanced_summary.py`). "History noise" is renamed "history roughness".
  The probability bound for a new population was withdrawn; the per-population errors are kept.
- Every reported bootstrap interval now uses 10,000 resamples (`config.N_BOOT`); only the interval
  bounds changed.
- Late outcomes and the delay-scaled update (`review_round8.py`). The measured outcome of a forecast can
  reach the update `d` forecasts late (d = 0 to 100), alone or with an outcome after every 10th forecast,
  on the seven left-out datasets and on HUST and Tongji over the 20 halves; d = 0 reproduces the earlier
  rows exactly (asserted). `horizon_calibration.py` and `horizon_lodo_calibration.py` add the same update
  with the step divided by the horizon (`*_scaled`); at a horizon of one it is the earlier update.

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
- Third review round. The scale-ratio relation is reported as a diagnostic: the share of unsaturated
  transfers predicted within 5 and 10 points and how well it flags transfers below 80% coverage
  (`review_round3.py`). An ablation builds the protocol one part at a time (normalized conformal with
  exponent 1 and with the fitted exponent, the rule at population and cell roughness, margin, update), and
  a coverage-width frontier compares start and step settings. Roughness without the last step and from
  the first half of the window tests the circular part of the proxy. The fleet results carry
  vehicle-bootstrap intervals. Predictors at horizons of 10 and 50 cycles are retrained with the target
  left out (`lodo_horizon.py`, `horizon_lodo_calibration.py`). The external tests also report the start
  from each cell's first window.
- Fourth review round. New title. The abstract leads with the diagnosis and the benchmark, names the start
  behind each external number (first-window start, with the prespecified all-window start beside it), and
  drops the flag rates; the flag analysis is marked exploratory with its base rate. The external table
  gives both starts, the fleet table the protocol rows with vehicle-bootstrap intervals, and the protocol
  flowchart is back in the main text. New registry values: absolute interval scores of the first-window
  external rows and of the fleet protocol, and the per-dataset range of the laboratory interval-score ratio.
- Fifth review round. The main text is shortened to a summary of the results (the full methods and results
  moved to the supplement) and the title narrowed to one-step-ahead capacity forecasts. New analyses
  (`review_round5.py`): the scale ratio with the target's scale estimated from its roughness, against
  half-normal, Laplace, logistic and isotonic baselines held out by population, with a cross-validated flag
  threshold; the margin as a prediction bound; balanced, percentile and normalized label-free starts;
  whole-cell bootstrap intervals and cell-weighted coverage; a cost sweep for the threshold decisions; and
  coverage by kind of transfer. The external rows of `review_round3.json` gain bootstrap intervals
  (`review_round3_external.py`).
- Sixth review round (`review_round6.py`). Every label-free start is multiplied by k from 0.5 to 4 and updated
  online; normalized conformal prediction times 4 also keeps all seven left-out datasets at 90%, but a
  multiplier chosen on the other six datasets leaves at least one below 90% for every start. Every start,
  held fixed and updated, gains whole-cell bootstrap intervals and counts of cells below 80%. The margin fitted
  on six source datasets is reported for each laboratory fold (2.1 to 10.3). All external rows, fixed and
  online, are means over the 20 random halves. The headline checker gains consistency checks of these outputs.
- Consistency and figures. `review_round6.py --external` recomputes only the external part: it adds the
  first-window start without margin, the absolute interval score, and the sparse-outcome runs (outcome after
  every k-th forecast) over all 20 random halves, so every external number in the supplement is now a mean
  over the halves (rows run on one half only are marked). `make_revision_figures.py` adds `online_starts`
  (online update from the pooled and the roughness start, by population and over time), plots the external
  points of `scale_law` as means over all halves, and refreshes `study_design`.
- Tenth review round: decisions, chemistry, horizons, footprint. New title naming replacement decisions.
  `decision_energy.py` scores every start by the derating (85%) and replacement (80%) decisions it drives,
  with missed, late and premature actions, exposure below the threshold in equivalent full cycles, the share
  of pre-crossing capacity throughput an early action forgoes, and healthy cells retired, with whole-cell
  bootstrap intervals; throughput is simulated on the measured capacity curves, not measured energy, and
  nothing is converted to money. `loco_transfer.py` leaves out one cathode group (LFP, NMC, LCO) from the
  predictor and the roughness rule and scores the laboratory and external datasets of that group.
  `horizon_experiment.py`, `lodo_horizon.py`, `horizon_calibration.py` and `horizon_lodo_calibration.py`
  add 5- and 25-cycle horizons. `bms_footprint.py` gives operation and byte counts and single-thread
  desktop timings of the start, the update and the predictor (no embedded device was measured).
- Eleventh review round: cost model, references, fleet, graphical abstract. `decision_cost_model.py` writes
  the inputs of the decision-cost figure (late shares and median service given up) and its break-even ratios,
  and adds a cost model in capacity throughput (late replacement at r, forgone pre-crossing throughput and
  healthy cells retired at their forgone share, in units of one replacement) with paired whole-cell bootstrap
  intervals for the break-even ratio against every other half-width; supplement Section S15.1. Simulated, no
  price or energy saving. Every DOI of both bibliographies was resolved at doi.org and its registered title
  checked; the supplement now uses elsarticle-num-names, so preprint and dataset DOIs are printed there too.
  The external/fleet table and text separate measured-SOH results from the fleet's capacity series, and the
  graphical abstract labels the post hoc external start and the fleet label inside panel (c).
