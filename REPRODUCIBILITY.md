# Reproducing the results

This guide covers the software environment, where the raw data goes, the order in which the
scripts produce every result, and how those results become the numbers and figures in the paper.

## 1. Environment

- Python 3.10, packages pinned in `requirements.txt` (`pip install -r requirements.txt`). Install
  them into a fresh virtual environment. With numpy 2 instead of the pinned 1.26.4, every printed
  result is the same (outputs differ only by about 1e-8, from numpy 2's changed float32 promotion),
  but `deployability_benchmark.py` measures the interval step several times slower (about 90 ns
  instead of 17 ns per prediction), because numpy 2 compares the string dataset labels more slowly.
- The results in the paper were produced on Windows 11 with an NVIDIA RTX 3060 (12 GB) and
  PyTorch 2.5.1 built for CUDA 12.1. Training uses the GPU when one is available and falls back to
  the CPU otherwise; the training steps below are impractically slow on a CPU.

## 2. Raw data

The raw datasets are not redistributed; download them from their original sources (each has its own
license). Extract them under the repository folder using the names below, or put them elsewhere and
set the environment variable `SOH_DATA_DIR` to that folder (`config.py` reads it).

| Dataset | Expected location | Loader | Source |
|---|---|---|---|
| NASA | `5. Battery Data Set/` (`B0005.mat`, `B0006.mat`, ...) | `nasa_loader.py` | [NASA PCoE Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) |
| CALCE (CS2) | `CS2_33/`, `CS2_34/`, `CS2_35/`, `CS2_38/` | `calce_loader.py` | [CALCE Battery Research Group](https://calce.umd.edu/battery-data) |
| CALCE (CX2) | `CX2_16/`, `CX2_31/`, `CX2_33/` to `CX2_37/` | `calce_loader.py` | [CALCE Battery Research Group](https://calce.umd.edu/battery-data) |
| Oxford | `Oxford_Battery_Degradation_Dataset_1.mat` | `oxford_loader.py` | [Oxford University Research Archive, DOI 10.5287/bodleian:KO2kdmYGg](https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac) |
| MIT / Stanford / TRI | `*_structure.json` files in the repository folder or a `FastCharge/` subfolder | `mit_loader.py` | [data.matr.io](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204) (Severson et al., *Nature Energy* 2019) |
| BIT | `kw34hhw7xg-3/` | `bit_loader.py` | [Mendeley Data, DOI 10.17632/kw34hhw7xg.3](https://data.mendeley.com/datasets/kw34hhw7xg/3) |
| XJTU | `Battery Dataset/` | `xjtu_loader.py` | [Zenodo, DOI 10.5281/zenodo.10963339](https://doi.org/10.5281/zenodo.10963339) |
| RWTH | `RWTH-2021-04545_818642/Rawdata/Rohdaten/` | `rwth_loader.py` | [RWTH Publications, DOI 10.18154/RWTH-2021-04545](https://publications.rwth-aachen.de/record/818642) |
| HUST (external test only) | `external_data/hust/raw/our_data/*.pkl` (extract `our_data.zip`) | `hust_loader.py` | [Mendeley Data, DOI 10.17632/nsc7hnsg4s.2](https://doi.org/10.17632/nsc7hnsg4s.2) |
| Tongji (second external test only) | `external_data/tongji/zip/Dataset_{1_NCA,2_NCM,3_NCM_NCA}_battery.zip` (not extracted; MD5 checked) | `tongji_loader.py` | [Zenodo, DOI 10.5281/zenodo.6405084](https://doi.org/10.5281/zenodo.6405084) |

For the field check, put the three EVBattery archives (`battery_dataset1.tar.gz` to
`battery_dataset3.tar.gz`, from [figshare, DOI 10.6084/m9.figshare.23301881](https://doi.org/10.6084/m9.figshare.23301881))
in `EVBattery/`, unextracted. `evbattery_loader.py` reads them member by member. Their snippets are
Python pickle files, and it unpickles them with a restricted unpickler that allows only the numpy
and collections types they contain, so a modified archive cannot run code.

CS2_8, CS2_21 and CX2_31 contribute no rows: CALCE recorded them on a different instrument
(`.txt` files), and the loader reads the Arbin `.xlsx`/`.xls` format only.

HUST's cell files are pickles as well; `hust_loader.py` reads them with an unpickler that admits only
the numpy and pandas data classes they contain. Check the archive against the SHA-256 that Mendeley
Data publishes (`071d2461...15125db`) before extracting it.

### Cycle selection

Which cycles measure capacity is decided by physical rules in the loaders and `selection.py` (current,
voltage limits, recorded time), not by statistical outlier filters, except for aborted NASA discharges.
`extract_cycles.py` extracts the per-cycle capacities once; the rows each rule removes are recorded and
printed in the supplement's selection table, and `tests/check_data_layer.py` checks the data layer
(results in `data_layer_report.json`). The main corrections: MIT batteries tested in two batches are
joined into one record; XJTU keeps the one full discharge that each batch repeats; CALCE capacity is the
rise of the charge counter within a cycle, checked against the integral of the measured current, with
duplicated cycles removed; RWTH drops the partial first cycle of each session and uses the 3.5–3.9 V
window in which the cells were aged; NASA keeps the cells with one discharge current and one ambient
temperature each.

## 3. Run order

`run_all.py` holds the run order. It prints the plan and does nothing by default; `--execute` runs any
step whose main output is missing, `--force` reruns steps whose output exists, and
`--only <step names>` restricts it to particular steps. The steps, in order:

```
extract_cycles.py, preprocessing.py           # per-cycle capacity, SOH, cell-level split, 20-cycle windows
tests/check_data_layer.py                     # data-layer checks -> data_layer_report.json
experiments.py                                # main model, baselines, ablations, window sizes, seeds
generate_val_predictions.py                   # validation predictions used by every recalibration step
repeated_split_experiment.py                  # four further cell-level splits
split_replication.py                          # calibration strategies on every split (no retraining)
deep_ensemble.py, deep_ensemble_splits.py     # deep ensemble, main and further splits
horizon_experiment.py                         # 10- and 50-cycle horizons
train_cqr.py                                  # conformalized quantile regression
lodo_transfer.py                              # leave-one-dataset-out models (source cells only), 3 seeds
transfer_da_sensitivity.py                    # DANN and MMD adaptation, 3 seeds
field_preprocessing.py, field_check.py        # EVBattery fleet: caches, field models, laboratory model
baseline_conformal_coverage.py                # pooled vs. groupwise for every point predictor
persistence_baselines.py                      # model vs. persistence in SOH units
hierarchical_calibration_v2.py, borrowing_variants.py, hgc_cp_validation_only.py   # borrowing
calibration_size_sensitivity.py, budget_across_splits.py                            # cell budgets
predictor_consistent_recalibration.py, pooled_vs_groupwise_bootstrap.py             # cell-level intervals
deterministic_predictor_comparison.py, deployability_benchmark.py                   # centre; cost
interval_metrics.py                           # coverage, width, interval score with cell bootstrap
exchangeability_check.py                      # ICC, effective size, hierarchical conformal
charging_metadata.py, charging_sensitivity.py, operating_condition_test.py          # operating conditions
error_sources.py                              # what sets the error scale
lodo_transfer_summary.py                      # unseen datasets: coverage, decomposition, widths
transfer_law.py                               # the error-scale law over all transfers
online_calibration.py                         # online updating
field_target_free.py                          # field standardization free of field data
label_free_transfer.py                        # half-width from the history noise, each group left out
freeze_label_free_law.py                      # fixes the rule (written once, never refitted)
external_validation.py                        # HUST, with the fixed rule
simulation_scale_law.py                       # controlled simulation
noise_start_online.py                         # online update started from the noise half-width
transfer_law_robustness.py                    # the law without source and target; cluster bootstrap
window_length_check.py                        # input windows of 10, 30, 50 cycles (uses the window models)
efficiency_tradeoff.py                        # start multiple and update step of the noise start
noise_mechanism.py                            # when the history noise stands for the error
external_validation.py --dataset tongji       # second external test, same fixed rule
decision_consequences.py                      # derating (85%) and replacement (80%) decisions on the lower bound
law_new_population.py                         # error bound of the law for a population not yet seen
deployment_checks.py                          # sparse SOH outcomes, roughness-range flag, start-up width, repeated fleet labels
horizon_calibration.py                        # the protocol at horizons of 10 and 50 cycles (GPU once for predictions)
lodo_balanced.py                              # dataset-balanced source models (GPU, about an hour)
lodo_balanced_summary.py                      # balanced against standard training
review_baselines.py                           # normalized and weighted conformal, ACI/own history from the start, persistence,
                                              # fleet protocol, one-sided decisions, per-cell coverage, logistic comparison
review_round6.py                              # multiplier on every label-free start (frontier and a multiplier chosen on
                                              # the other datasets), intervals for every start, the margin fitted in each
                                              # laboratory fold, external rows over all 20 random halves
review_round5.py                              # realistic scale-ratio diagnostic with stronger baselines, margin as a
                                              # prediction bound, other label-free starts, cell-level intervals, decision costs
review_round3_external.py                     # refreshes the external rows of review_round3.json with bootstrap intervals
review_round3.py                              # ablation of the protocol, coverage-width frontier, roughness without the last
                                              # step, accuracy of the relation as a diagnostic, fleet vehicle-bootstrap intervals
lodo_horizon.py                               # predictors at horizons 10 and 50 trained without the target (GPU, about an hour)
horizon_lodo_calibration.py                   # the protocol at those horizons with the predictor also left out
make_results_registry.py                      # every result -> results_registry.json (+ number macros)
```

Timings from `deployability_benchmark.py` depend on the hardware; rerun it on your own machine.

## 4. From results to the paper

- **Results.** Every script above writes its results to `outputs/` (`<run>_results.json`, and for
  model runs `<run>_predictions.npz` and `<run>_model.pt`). The JSON files and the two prediction
  arrays that the registry reads are included in this repository, so steps 4–5 below run without
  retraining; checkpoints and caches are not (they are large and regenerable).
- **Registry.** `make_results_registry.py` reads those files and writes `results_registry.json`:
  the raw results by section, plus a `values` table with every number exactly as printed in the
  paper. It writes `UNVERIFIED` instead of a number whenever an input is missing, and refuses to
  give two different numbers the same name. Window and cell counts need `cache/` and the raw CALCE
  files; when those are present the registry saves the counts to `outputs/data_counts.json`, and
  without them it reads that file, so a clone without the data rebuilds every value.
- **Figures.** `python figures/make_results_figures.py` (and the other `figures/make_*.py`) redraw the
  paper's figures from `outputs/` and `results_registry.json` into `figures/out/`.
- **Checks.** `python tests/run_checks.py` runs the verification checks described in
  `tests/README.md`.

## 5. Determinism and seeds

- The cell-level split seed (`config.SPLIT_SEED`) and the model-initialization seed
  (`config.RANDOM_SEED`) are separate, so split-to-split and seed-to-seed variability can be
  measured independently. Caches for other split seeds are written to `cache/processed_split<N>.npz`
  and never overwrite the default.
- `tests/check_data_layer.py` runs the full preprocessing twice and confirms the two outputs are
  byte-identical.
- MC-Dropout inference is stochastic, so reruns reproduce MC-mean metrics closely but not
  bit-exactly (`tests/check_checkpoint_reproduction.py` shows the size of the difference).
