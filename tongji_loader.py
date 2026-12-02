"""
Tongji dataset (Zhu et al., Nat. Commun. 13:2261, 2022; Zenodo doi:10.5281/zenodo.6405084, CC BY 4.0):
commercial 18650 cells with NCA, NCM, and blended NCM+NCA cathodes, cycled at 25, 35, and 45 degC with
several charge and discharge rates. Used only as a SECOND EXTERNAL test set: nothing in this repository
was fitted on it, and the plan of the test (outputs/external2_plan.json) was written before the files
were downloaded.

Files: <TONGJI_DIR>/zip/Dataset_{1_NCA,2_NCM,3_NCM_NCA}_battery.zip, checked against the MD5 sums that
Zenodo publishes; one CSV per cell (time/s, Ecell/V, <I>/mA, Q discharge/mA.h, cycle number, ...), read
directly from the archives. File names give the condition: CY<temperature>-<rate>_<rate>-#<n>.

Capacity of a cycle: the rise of the discharge charge counter over the rows of that cycle with negative
current. As for every training dataset (paper, Section 3.1), a cycle is kept only if it is a complete
discharge under the cell's own repeated condition:
  1. it has a discharge (at least 10 rows with negative current);
  2. the discharge reaches the cell's cut-off: its lowest voltage is within 0.05 V of the median, over the
     cell's cycles, of the lowest discharge voltage (a partial discharge stops above it);
  3. the discharge current is the cell's repeated one: its median is within 5% of the median over the
     cell's cycles (the protocol inserts reference discharges at another current every 50 cycles);
  4. the discharge starts from the cell's usual charged state: its first voltage is within 0.05 V of the
     median over the cell's cycles (some inserted cycles discharge from a low state of charge);
  5. the discharge is one continuous discharge: its duration is at most 1.1 times capacity / current (the
     protocol inserts discharges interrupted by long rests);
  6. it returns the charge put in during the same cycle: discharge / charge capacity between 0.95 and 1.02;
  7. its capacity is positive.
Rules 3 to 6 were added after a first run, which had implemented only rule 2 and so kept the inserted
reference cycles; that run's result is kept in outputs/external_validation_tongji_firstrun.json and
reported (outputs/external2_plan.json, amendment). The number of cycles each rule removes is saved with
the cache.

Output: DataFrame with the canonical columns dataset, cell_id, cycle, capacity (Ah, per-cycle discharge);
cell_id is TJ_<chemistry>_<file name>, so chemistry and temperature can be read from it.
"""
import hashlib
import io
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

import config

TONGJI_DIR = os.path.join(config.ROOT_DIR, "external_data", "tongji")
CACHE = os.path.join(config.CACHE_DIR, "tongji_capacity.pkl")
ARCHIVES = {"Dataset_1_NCA_battery.zip": ("NCA", "cbd6d7eab2a296b52385e025e8d0f42a"),
            "Dataset_2_NCM_battery.zip": ("NCM", "a05c485df92f4af560d1d8d7f659ce1b"),
            "Dataset_3_NCM_NCA_battery.zip": ("NCMNCA", "d11e68e410a638058906af5e2f5f60f3")}
COLS = ["time/s", "Ecell/V", "<I>/mA", "Q discharge/mA.h", "Q charge/mA.h", "cycle number"]
CUTOFF_TOL = 0.05     # V
CURRENT_TOL = 0.05    # relative
START_TOL = 0.05      # V


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cell_cycles(df):
    """Per cycle: lowest and first discharge voltage, median discharge current (mA), discharge duration (h),
    charge-step capacity (Ah), capacity (Ah)."""
    out = []
    for cyc, g in df.groupby("cycle number", sort=True):
        d, c = g[g["<I>/mA"] < 0], g[g["<I>/mA"] > 0]
        if len(d) < 10:
            out.append((int(cyc),) + (np.nan,) * 6)
            continue
        q = d["Q discharge/mA.h"].to_numpy()
        qc = c["Q charge/mA.h"].to_numpy()
        out.append((int(cyc), float(d["Ecell/V"].min()), float(d["Ecell/V"].iloc[0]), float(d["<I>/mA"].median()),
                    float(d["time/s"].iloc[-1] - d["time/s"].iloc[0]) / 3600.0,
                    (float(qc.max()) - float(qc.min())) / 1000.0 if len(qc) > 1 else np.nan,
                    (float(q.max()) - float(q.min())) / 1000.0))
    return pd.DataFrame(out, columns=["cycle", "v_min", "v_start", "current", "hours", "charged", "capacity"])


def condition(cell_id):
    """(chemistry, temperature in degC, rate code) from a cell_id."""
    m = re.match(r"TJ_([A-Z]+)_CY(\d+)-([0-9]+_[0-9]+)", cell_id)
    return m[1], int(m[2]), m[3]


def load_all():
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    rows = []
    removed = {"no discharge": 0, "partial discharge (above cut-off)": 0, "other discharge current": 0,
               "discharge not from the charged state": 0, "interrupted discharge": 0,
               "discharge does not return the charge": 0, "non-positive capacity": 0}
    for name, (chem, digest) in ARCHIVES.items():
        path = os.path.join(TONGJI_DIR, "zip", name)
        assert md5(path) == digest, f"{name}: MD5 does not match the published value"
        with zipfile.ZipFile(path) as z:
            for member in sorted(m for m in z.namelist() if m.endswith(".csv")):
                cell = f"TJ_{chem}_{os.path.splitext(os.path.basename(member))[0]}"
                with z.open(member) as fh:
                    df = pd.read_csv(io.TextIOWrapper(fh, encoding="utf-8"), usecols=COLS)
                c = cell_cycles(df)
                removed["no discharge"] += int(c["capacity"].isna().sum())
                c = c.dropna(subset=["capacity"])
                cut = float(c["v_min"].median())
                partial = c["v_min"] > cut + CUTOFF_TOL
                removed["partial discharge (above cut-off)"] += int(partial.sum())
                c = c[~partial]
                i_med = float(c["current"].median())
                other = (c["current"] - i_med).abs() > CURRENT_TOL * abs(i_med)
                removed["other discharge current"] += int(other.sum())
                c = c[~other]
                low = c["v_start"] < float(c["v_start"].median()) - START_TOL
                removed["discharge not from the charged state"] += int(low.sum())
                c = c[~low]
                gap = c["hours"] > 1.1 * c["capacity"] / (abs(c["current"]) / 1000.0)
                removed["interrupted discharge"] += int(gap.sum())
                c = c[~gap]
                ce = c["capacity"] / c["charged"]
                unbalanced = ~((ce >= 0.95) & (ce <= 1.02))
                removed["discharge does not return the charge"] += int(unbalanced.sum())
                c = c[~unbalanced]
                bad = c["capacity"] <= 0
                removed["non-positive capacity"] += int(bad.sum())
                c = c[~bad]
                rows += [("TONGJI", cell, int(k), float(v)) for k, v in zip(c["cycle"], c["capacity"])]
                print(f"[tongji] {cell}: {len(c)} cycles kept")
    out = pd.DataFrame(rows, columns=["dataset", "cell_id", "cycle", "capacity"])
    out.to_pickle(CACHE)
    with open(os.path.join(config.OUTPUT_DIR, "tongji_selection.json"), "w") as fh:
        json.dump(removed, fh, indent=1)
    print("removed:", removed)
    return out


if __name__ == "__main__":
    d = load_all()
    print(d.groupby("cell_id").size().describe())
