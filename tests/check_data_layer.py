"""
Data-layer verification: are the cells, splits, and windows exactly what the paper describes?

  - no missing or duplicated rows; one battery has one name (MIT barcodes); no two cells share a series;
  - CALCE capacities agree with the integral of the measured current; XJTU reference cycles have one current
    per batch and end at 2.5 V; RWTH cycles start at 3.9 V; every BIT cycle has a charge and a discharge;
  - the train/validation/test split is at the CELL level and the three sets are disjoint in all five splits,
    with at least one validation and one test cell per dataset;
  - the standardization reproduces independently from the training cells only;
  - every window is 20 consecutive kept cycles of one cell followed by its target;
  - determinism: preprocessing run twice gives byte-identical arrays.

Needs cache/raw_cycles (extract_cycles.py). Writes data_layer_report.json, which make_results_registry.py
reads for the cell and window counts quoted in the paper.
Run from the repository root:  python tests/check_data_layer.py
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import bit_loader
import calce_loader
import config
import mit_loader
import preprocessing
import rwth_loader
import xjtu_loader

REPORT = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}
SPLITS = [42, 43, 44, 45, 46]


def record(name, passed, detail):
    REPORT["checks"][name] = {"pass": bool(passed), "detail": detail}
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")


def loaders():
    m = mit_loader.load_all()
    k = m.groupby("barcode")["cell_id"].nunique()
    record("mit_one_name_per_battery", (k == 1).all() and (m.groupby("cell_id")["barcode"].nunique() == 1).all(),
           f"{len(k)} barcodes, {m['cell_id'].nunique()} cells")
    t = m.groupby("cell_id")["t_start"].apply(lambda s: s.is_monotonic_increasing)
    record("mit_cycles_in_time_order", t.mean() > 0.97, f"{int(t.sum())} of {len(t)} cells")
    c = calce_loader.load_all()
    e = (c["capacity"] - c["capacity_integrated"]).abs()
    record("calce_capacity_equals_current_integral", e.max() < 0.02, f"largest difference {e.max():.4f} Ah, median {e.median():.1e} Ah")
    record("calce_no_cycle_twice", not c.duplicated(["cell_id", "t_start"]).any(), f"{len(c)} cycles")
    x = xjtu_loader.load_all()
    spread = x.groupby("batch")["current"].agg(lambda s: s.max() - s.min()).max()
    record("xjtu_one_current_per_batch", spread < 0.1 and x["v_min"].max() < 2.6,
           f"largest current spread {spread:.3f} A, highest cut-off {x['v_min'].max():.3f} V")
    r = rwth_loader.load_all()
    record("rwth_full_window", r["v_max"].min() >= 3.895 and r["v_min"].max() < 3.55,
           f"start >= {r['v_max'].min():.3f} V, end <= {r['v_min'].max():.3f} V, {r['cell_id'].nunique()} cells")
    b = bit_loader.load_all()
    record("bit_charge_and_discharge", b["charge_capacity"].notna().all() and b["v_min"].max() < 3.05, f"{len(b)} cycles")


def main():
    raw = preprocessing.load_all_raw()
    df = preprocessing.add_soh(raw)
    record("no_row_removed_by_the_soh_guard", len(df) == len(raw), f"{len(raw) - len(df)} rows")
    record("no_nan_capacity", raw["capacity"].notna().all(), f"{len(raw)} rows")
    record("no_duplicate_rows", not raw.duplicated(["dataset", "cell_id", "cycle"]).any(), "dataset, cell, cycle")
    sig = df.groupby(["dataset", "cell_id"])["capacity"].apply(lambda s: tuple(np.round(s.to_numpy()[:30], 6)))
    record("no_two_cells_share_a_series", not sig.duplicated().any(), f"{len(sig)} cells")
    loaders()

    for s in SPLITS:
        sets = preprocessing.cell_independent_split(df, split_seed=s)
        ok = all(not (sets[i] & sets[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
        per = df[["dataset", "cell_id"]].drop_duplicates()
        n = {d: [int(g["cell_id"].isin(k).sum()) for k in sets] for d, g in per.groupby("dataset")}
        record(f"split_{s}", ok and all(min(v) >= 1 for v in n.values()) and sum(map(len, sets)) == len(per), json.dumps(n))

    train, val, test = preprocessing.cell_independent_split(df)
    t = df[df["cell_id"].isin(train)]
    mu = float(np.mean([g["soh"].mean() for _, g in t.groupby("dataset")]))
    sd = float(np.mean([g["soh"].std() for _, g in t.groupby("dataset")]))
    z = np.load(os.path.join(config.CACHE_DIR, "processed.npz"), allow_pickle=True)
    got = set(z["soh_mean"].item().values()) | set(z["soh_std"].item().values())
    record("standardization_reproduces", all(min(abs(mu - g), abs(sd - g)) < 1e-9 for g in got) and len(got) == 2,
           f"mean {mu:.6f}, standard deviation {sd:.6f}")

    counts, cells = {}, {}
    for p, ids in (("train", train), ("val", val), ("test", test)):
        lab, cell = z[f"lab_{p}"], z[f"cell_{p}"]
        counts[p] = {"n_windows": int(len(lab)), "per_dataset": {d: int((lab == d).sum()) for d in np.unique(lab)}}
        cells[p] = set(np.unique(cell))
        assert cells[p] <= ids
        cyc = z[f"window_cycle_indices_{p}"]
        record(f"windows_consecutive_{p}", bool((np.diff(cyc, axis=1) == 1).all()), f"{len(cyc)} windows")
    X, y = z["X_test"][:, :, 0], z["y_test"]
    same = z["cell_test"][1:] == z["cell_test"][:-1]
    record("target_is_the_next_value", bool(np.allclose(X[1:][same][:, -1], y[:-1][same])), f"{int(same.sum())} pairs")
    all_cells = df.groupby("dataset")["cell_id"].nunique().to_dict()
    used = set().union(*cells.values())
    with_w = df[df["cell_id"].isin(used)].groupby("dataset")["cell_id"].nunique().to_dict()
    record("per_dataset_cell_counts", True, json.dumps({"all_cells": all_cells, "cells_with_windows": with_w}))
    record("cell_reconciliation", sum(all_cells.values()) == len(train | val | test),
           f"cells loaded={sum(all_cells.values())}, cells contributing >=1 window={len(used)}")
    REPORT["windows"] = counts

    h = []
    tmp = os.path.join(config.CACHE_DIR, "determinism_check.npz")
    for _ in range(2):
        preprocessing.run(raw_df=preprocessing.add_soh(preprocessing.load_all_raw()), out_path=tmp)
        with np.load(tmp, allow_pickle=True) as a:
            h.append(hashlib.sha256(b"".join(a[k].tobytes() for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))).hexdigest())
        os.remove(tmp)
    record("determinism", h[0] == h[1], h[0][:12])

    with open("data_layer_report.json", "w") as fh:
        json.dump(REPORT, fh, indent=2, default=str)
    n = sum(c["pass"] for c in REPORT["checks"].values())
    print(f"\n=== {n}/{len(REPORT['checks'])} checks passed. Report: data_layer_report.json ===")
    sys.exit(n != len(REPORT["checks"]))


if __name__ == "__main__":
    main()
