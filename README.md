# Calibrated State-of-Health Intervals for Battery Replacement Decisions in Unseen Cell Populations: Error-Scale Diagnosis and a Label-Free Start

[![checks](https://github.com/Raheeb223/battery-soh-conformal-prediction/actions/workflows/checks.yml/badge.svg)](https://github.com/Raheeb223/battery-soh-conformal-prediction/actions/workflows/checks.yml)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Code, result files, and checks for the manuscript of the same title (R. Sadman, BRAC University).

Prediction intervals for lithium-ion battery state of health (SOH) are calibrated on one population of
cells and used on another. This repository measures what happens to conformal 90% intervals when they
cross a dataset, an operating condition, or the step from laboratory to vehicle, explains why, and
tests a way to recalibrate them without labelled cells of the new population. The evidence is seven public
laboratory datasets (351 cells), 191 electric vehicles, and two external
datasets (HUST, 77 LFP cells; Tongji, 130 NCA/NCM cells at 25–45 °C) that were opened only
after the method had been fixed and recorded.

**Contents:** [Main findings](#main-findings) · [Quick start](#quick-start-no-raw-data-no-gpu) ·
[The external test](#the-external-test-and-the-fixed-rule) · [Where each result comes from](#where-each-result-comes-from) ·
[Tests](#what-the-tests-check) · [Repository map](#repository-map) · [Data](#data) ·
[Full reproduction](REPRODUCIBILITY.md)

## Main findings

Every number below is read from [`results_registry.json`](results_registry.json), the same file the
manuscript's numbers are generated from. Errors and widths are in SOH percentage points.

**What happens.** Over 333 transfers (between laboratory datasets, operating conditions, laboratory and
fleet, and to datasets never seen in training), the coverage of a transferred 90% interval has a median
of 89.3% but an interquartile range of 48.6–99.1%. Laboratory calibration covers 25.4% and 30.8% of two
vehicle manufacturers' test events (a normalized partial-window capacity label, not SOH).

**Why.** Battery error shapes are similar enough that the ratio of the source's to the target's error
scale predicts coverage without being fitted to it: 85% of the variance, a mean error of 9.2 points on
the unsaturated transfers (28.6 if 90% is assumed), and 84% with both populations of every transfer left
out (two-way cluster bootstrap 57–93%). A logistic curve fitted to the coverages themselves does no better
(82% with each target held out). We call this an empirical scale-ratio relation. The error scale follows
the step-to-step roughness of the SOH history (Spearman 0.92); one step ahead this is partly expected, and
the paper states where it fails. Leaving out the last step of the history does not change the ranking
(Spearman 0.97 with and without it, nine populations, main-split validation cells). As a precise predictor the relation is coarse (68% of unsaturated
transfers within 10 points); as a diagnostic it flags 97% of the transfers that cover less than 80%
(specificity 92%).

**How.** A half-width read from that roughness, with a margin, needs no labelled target cell. Started
from each cell's first window and updated online from the cell's own errors, it covers 90.1–98.5% on each
of seven datasets left out of training, at 1.23 times the interval score of calibration on labelled target
cells. Normalized conformal (80.5%), weighted conformal (79.0%), and the online update from the pooled
start (85.3%, worst 76.8%) do not reach nominal coverage. ACI from the same start is narrower (0.94 times
the own interval score) at 90.4%. Persistence calibrated by the protocol covers 93.9%: at one step ahead
the network adds little. An ablation shows where the gain comes from: the roughness rule alone (72.6–79.1%)
is no better than normalized conformal; the margin alone covers 92.9% but leaves the worst dataset at
78.1%; the update alone 89.8% (worst 81.9%); only both together keep all seven at 90% or more.

**External tests.** On HUST (77 cells, rule fixed and digest-stamped before download), the relation
predicts unsaturated transfers within 5.5 points and the protocol covers 90.0%; on Tongji (partly
independent, see the paper) 1.5 points and 93.2%. The online update from the pooled start covers about as
much (91.2%, 93.9%) at a higher interval score (1.08 and 1.18 against 0.96 and 1.01 times own cells), so
these data confirm the update more than the start. Without its margin the roughness rule fails on HUST
(52.3%), and even with it the fixed start covers 87.3%: HUST's own half-width is 2.59 times the rule's,
above the margin of 2.37. That start, fixed in the plan, used all input windows of the test cells;
started from each cell's first window, as in the laboratory, the protocol covers 91.1% (HUST) and 96.6%
(Tongji). On the fleet, the protocol covers 89.1% [88.1–89.9] and 88.2% [86.7–89.7] (95% vehicle
bootstrap; pooled start: 86.7%, 84.0%).

**In use.** With SOH measured only after every 10th forecast, 6 of 7 left-out datasets keep 90%. At a
50-cycle horizon the fixed start still covers 95.3%, but the delayed update falls to 87.0%. For derating
and replacement on the lower bound, a one-sided bound gives up less service (33% instead of 47% at the 80%
limit, 0.6% missed); the update from the pooled start misses 0.9% and gives up 8%. Dataset-balanced
training does not change the transfer failure (pooled coverage 51.0% against 50.6%).

**Scope.** Over the 11 populations tested the relation's error per population is at most 10.5 points
(Oxford; mean 5.8). These populations were chosen for availability, so no probability is attached to a
new one.

## Quick start (no raw data, no GPU)

Every per-experiment result file is in [`outputs/`](outputs/). The commands below rerun the
verification checks, rebuild every number in the manuscript from those files, and redraw the figures.
They take a few minutes on a laptop with Python 3.10:

```bash
git clone https://github.com/Raheeb223/battery-soh-conformal-prediction.git
cd battery-soh-conformal-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tests/run_checks.py                  # verification checks (two need a checkpoint or raw data)
python make_results_registry.py             # ends with "0 value(s) UNVERIFIED"
git diff --stat results_registry.json       # empty: the rebuilt numbers match the committed ones
python figures/make_revision_figures.py     # what / why / how figures -> figures/out/
python figures/make_results_figures.py
python figures/make_prediction_figures.py
```

**To trace a number,** search for it in `results_registry.json`: `values` holds every number as
printed, `sections` the raw results behind it. The build step in
[`make_results_registry.py`](make_results_registry.py) and [`registry_revision.py`](registry_revision.py)
that produces each value names the `outputs/` file it reads.

[`tests/check_headline_numbers.py`](tests/check_headline_numbers.py) recomputes the headline numbers
from the saved predictions without importing any project code; it needs the preprocessed cache, so it
is part of the full reproduction ([REPRODUCIBILITY.md](REPRODUCIBILITY.md)).

## The external test and the fixed rule

The label-free rule (log half-width linear in log history roughness, plus a margin) was fitted on the nine
groups of the main split and written to
[`outputs/label_free_law_frozen.json`](outputs/label_free_law_frozen.json) with a UTC time stamp and a
SHA-256 digest (`f44e1816e2e7…`) **before** the HUST archive was downloaded.
[`freeze_label_free_law.py`](freeze_label_free_law.py) refuses to overwrite that file, and
[`external_validation.py`](external_validation.py) checks the digest and contains no fitting step.

HUST is distributed as Python pickles. [`hust_loader.py`](hust_loader.py) reads them with an unpickler
that admits only the numpy and pandas data classes the files were checked to contain, so no code from
the files can run. The archive's SHA-256 is checked against the value published by Mendeley Data.

## Where each result comes from

| Manuscript part | Result | Script | Output |
|---|---|---|---|
| Data | cycle selection, cells, windows | loaders, `extract_cycles.py`, `selection.py`, `preprocessing.py` | `data_counts.json`, `data_layer_report.json` |
| What: one pooled quantile | coverage, width, interval score with cell-bootstrap intervals | `train.py`, `interval_metrics.py` | `interval_metrics.json` |
| What: any quantile elsewhere; unseen datasets | transfer matrix; leave-one-dataset-out | `transfer_law.py`, `lodo_transfer.py`, `lodo_transfer_summary.py` | `transfer_law.json`, `lodo_transfer_summary.json` |
| What: operating conditions | charging rate, profile, current, temperature | `charging_metadata.py`, `charging_sensitivity.py`, `operating_condition_test.py` | `charging_sensitivity.json`, `operating_condition_test.json` |
| What: laboratory to field | EVBattery fleet | `field_check.py`, `field_preprocessing.py`, `evbattery_loader.py` | `field_check.json` |
| Why: the error-scale law | coverage against the error-scale ratio; history noise | `transfer_law.py`, `error_sources.py` | `transfer_law.json`, `error_sources.json` |
| Why: robustness of the law | leave-one-population-out, cluster bootstrap, other scale ratios; window lengths | `transfer_law_robustness.py`, `window_length_check.py` | `transfer_law_robustness.json`, `window_length_check.json` |
| Why: when the noise stands for the error | by ageing stage, charging, temperature, chemistry | `noise_mechanism.py` | `noise_mechanism.json` |
| Why: simulation | known error distributions | `simulation_scale_law.py` | `simulation_scale_law.json` |
| Why: predictor or calibration | interval-score decomposition, widths | `lodo_transfer_summary.py` | `lodo_transfer_summary.json` |
| Why: dependent windows | ICC, effective size, hierarchical conformal | `exchangeability_check.py` | `exchangeability_check.json` |
| How: half-width without labels | noise rule, each group left out | `label_free_transfer.py`, `freeze_label_free_law.py` | `label_free_transfer.json`, `label_free_law_frozen.json` |
| How: online update | quantile tracking, ACI, own history; noise start | `online_calibration.py`, `noise_start_online.py` | `online_calibration.json`, `noise_start_online.json` |
| How: width against safety | start multiple and update step of the noise start | `efficiency_tradeoff.py` | `efficiency_tradeoff.json` |
| How: external tests | HUST and Tongji, rule fixed beforehand | `hust_loader.py`, `tongji_loader.py`, `external_validation.py` | `external_validation.json`, `external_validation_tongji.json`, `external2_plan.json` |
| Consequences: derating and replacement | missed, late, and early actions at 85% and 80% SOH | `decision_consequences.py` | `decision_consequences.json` |
| Scope: per-population error | error of the relation on each of 11 populations | `law_new_population.py` | `law_new_population.json` |
| Tuned multipliers, intervals for every start, external halves | every label-free start times k, with k chosen on all or on the other datasets; all external rows over 20 halves | `review_round6.py` | `review_round6.json` |
| Realistic diagnostic, other label-free starts, cell-level intervals, decision costs | scale ratio with the target scale estimated from roughness; balanced, percentile and normalized starts | `review_round5.py` | `review_round5.json` |
| Ablation, frontier, circularity checks, relation as a diagnostic, fleet intervals | protocol built one part at a time; start and step settings; roughness without the last step | `review_round3.py` | `review_round3.json` |
| Longer horizons, predictor left out | horizons 10 and 50, models trained without the target | `lodo_horizon.py`, `horizon_lodo_calibration.py` | `horizon_lodo_calibration.json` |
| Review checks: baselines, fleet protocol, one-sided decisions, per-cell coverage, logistic comparison | normalized and weighted conformal, ACI and own history from the roughness start, calibrated persistence | `review_baselines.py` | `review_baselines.json` |
| Longer horizons; balanced training | protocol at h = 10, 50; dataset-balanced source models | `horizon_calibration.py`, `lodo_balanced.py`, `lodo_balanced_summary.py` | `horizon_calibration.json`, `lodo_balanced_summary.json` |
| In use: sparse outcomes, extrapolation flag, start-up width, repeated fleet labels | coverage with SOH every k-th forecast; rule without margin on flagged cells; coverage and width by forecast count; fleet without repeated labels | `deployment_checks.py` | `deployment_checks.json` |
| How: own cells, borrowing, adaptation | budgets; shrinkage and Bayesian borrowing; DANN, MMD, fine-tuning | `calibration_size_sensitivity.py`, `budget_across_splits.py`, `hierarchical_calibration_v2.py`, `borrowing_variants.py`, `hgc_cp_validation_only.py`, `transfer_da_sensitivity.py` | `budget_across_splits.json`, `borrowing_variants.json`, `lodo_transfer_summary.json` |
| Supplement | other predictors, horizons, deep ensemble, CQR, cost, window and seed | `experiments.py`, `baselines.py`, `horizon_experiment.py`, `persistence_baselines.py`, `deep_ensemble*.py`, `train_cqr.py`, `deployability_benchmark.py` | matching files in `outputs/` |

[`run_all.py`](run_all.py) runs everything in order (it prints the plan by default).

## What the tests check

[`tests/run_checks.py`](tests/run_checks.py) runs all checks; [tests/README.md](tests/README.md)
describes each.

| Script | Verifies |
|---|---|
| `check_conformal.py` | split-conformal coverage on synthetic data; the quantile against an order-statistic implementation |
| `check_hierarchical_calibration.py` | the DerSimonian–Laird estimator against hand calculations |
| `check_bayesian_borrowing.py` | Bayesian log-scale borrowing against a brute-force posterior |
| `check_hgc_cp.py`, `check_hgc_cp_split_equivalence.py` | similarity weights; reduction to split conformal; bit-identical fast path |
| `check_evbattery_loader.py` | the field-data loader refuses unsafe pickles |
| `check_checkpoint_reproduction.py` | the saved model reproduces the reported accuracy |
| `check_data_layer.py` | cell counts, cell-level split, windows, deterministic preprocessing (needs raw data) |
| `check_headline_numbers.py` | independent recomputation of headline coverage, widths, interval scores, the decision shares, and the new-population bound; that every left-out model is standardized with source cells only |

## Repository map

| File | Purpose |
|---|---|
| `config.py` | data paths, split fractions, model and training settings, 90% target |
| `nasa_loader.py`, `calce_loader.py`, `oxford_loader.py`, `mit_loader.py`, `bit_loader.py`, `xjtu_loader.py`, `rwth_loader.py`, `extract_cycles.py`, `selection.py` | raw files to (cell, cycle, capacity) rows with physical cycle-selection rules |
| `hust_loader.py`, `tongji_loader.py` | the external datasets (HUST read safely from pickles; Tongji from the archives, MD5 checked) |
| `preprocessing.py` | SOH, cell-level split, 20-cycle windows, one common standardization |
| `model.py`, `train.py` | multi-scale BiLSTM with attention (predicts the change from the last value), MC-Dropout, training |
| `conformal.py`, `interval_metrics.py` | conformal calibration; coverage, width, interval score, cell bootstrap |
| `make_results_registry.py`, `registry_revision.py` | every result gathered into `results_registry.json` and the manuscript's number macros |
| `figures/` | figure scripts (`style.py` holds the shared style) |
| `outputs/` | per-experiment result files |
| `logs/` | console logs of the long runs |

## Data

The raw datasets are not redistributed. Download them from the sources below and place them as
described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

| Dataset | Cells | Source |
|---|---|---|
| MIT / Stanford / Toyota Research Institute | 134 | [data.matr.io](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204); Severson et al., *Nature Energy* 4:383–391 (2019) |
| RWTH Aachen | 48 | DOI [10.18154/RWTH-2021-04545](https://doi.org/10.18154/RWTH-2021-04545) |
| XJTU | 55 | DOI [10.5281/zenodo.10963339](https://doi.org/10.5281/zenodo.10963339) |
| BIT | 72 | DOI [10.17632/kw34hhw7xg.3](https://doi.org/10.17632/kw34hhw7xg.3) |
| CALCE CS2 / CX2 | 11 | [calce.umd.edu/battery-data](https://calce.umd.edu/battery-data) |
| Oxford Battery Degradation Dataset 1 | 8 | DOI [10.5287/bodleian:KO2kdmYGg](https://doi.org/10.5287/bodleian:KO2kdmYGg) |
| NASA PCoE | 23 | [NASA PCoE Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) |
| EVBattery (field, three manufacturers) | 191 vehicles | DOI [10.6084/m9.figshare.23301881](https://doi.org/10.6084/m9.figshare.23301881), CC BY 4.0 |
| HUST (external test only) | 77 | DOI [10.17632/nsc7hnsg4s.2](https://doi.org/10.17632/nsc7hnsg4s.2), CC BY 4.0; Ma et al., *Energy Environ. Sci.* 15:4083–4094 (2022) |
| Tongji (second external test only) | 130 | DOI [10.5281/zenodo.6405084](https://doi.org/10.5281/zenodo.6405084), CC BY 4.0; Zhu et al., *Nat. Commun.* 13:2261 (2022) |

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the original publications of the datasets you use.

## License

Code: [MIT License](LICENSE). The datasets are not covered by this license; see each source for its
terms.
