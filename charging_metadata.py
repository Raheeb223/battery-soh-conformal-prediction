"""
Charging conditions of the cells and vehicles used in charging_sensitivity.py, read from the raw files.

  MIT   : the two-step fast-charging policy in each file's "protocol" field (C1, switch SOC, C2); the
          mean C-rate from 0 to 80% SOC is 0.8 / (Q1/C1 + (0.8-Q1)/C2).
  XJTU  : the median charging current of the constant-current step, per cell, in units of the 2 Ah
          nominal capacity, from the raw current traces.
  Field : mean charging current and cell temperature of every labelled charging event of EVBattery.

Output: outputs/charging_metadata.json (cells), cache/field_event_conditions.csv (field events)
Run:    python charging_metadata.py
"""
import glob, json, os, re
import numpy as np
import pandas as pd
from scipy.io import loadmat

import config
import evbattery_loader as ev

OUT = os.path.join(config.OUTPUT_DIR, "charging_metadata.json")
FIELD = os.path.join(config.CACHE_DIR, "field_event_conditions.csv")


def mit():
    out = {}
    for dp, dn, fs in os.walk(config.MIT_DIR):
        dn[:] = [d for d in dn if not d.startswith(".") and d not in ("outputs", "cache", "paper")]
        for f in fs:
            if not f.endswith("_structure.json"):
                continue
            with open(os.path.join(dp, f)) as fh:
                head = fh.read(4000)
            m = re.search(r'"protocol":\s*"([^"]*)"', head)
            if not m:
                continue
            p = m.group(1)
            g = re.search(r"([0-9]+(?:[._][0-9]+)?)C[-_]([0-9]+(?:[._][0-9]+)?)per[-_]([0-9]+(?:[._][0-9]+)?)C", p, re.I)
            rate = None
            if g:
                c1, q1, c2 = (float(x.replace("_", ".")) for x in g.groups())
                q1 = min(q1 / 100, 0.8)
                rate = 0.8 / (q1 / c1 + (0.8 - q1) / c2)
            out[f.replace("_structure.json", "")] = {"protocol": p, "mean_c_rate": rate}
    return out


def xjtu():
    out = {}
    for f in sorted(glob.glob(os.path.join(config.XJTU_DIR, "Batch-*", "*.mat"))):
        m = loadmat(f, squeeze_me=True, struct_as_record=False)
        cyc = np.atleast_1d(m["data"])
        rates = []
        for c in cyc[5:60:5]:
            i = np.asarray(c.current_A, float)
            pos = i[i > 0.2]
            if len(pos):
                rates.append(np.percentile(pos, 90))
        out[os.path.relpath(f, config.XJTU_DIR)] = {"charge_c_rate": float(np.median(rates)) / 2.0 if rates else None}
    return out


def field():
    rows = []
    for maker, archive in ev.ARCHIVES.items():
        for _, obj in ev.iter_snippets(archive):
            arr, meta = ev._metadata(obj)
            cap = float(meta.get("capacity") or 0.0)
            if not np.isfinite(cap) or cap <= 0:
                continue
            rows.append((maker, f"{maker}_{int(meta['car'])}", int(meta["charge_segment"]),
                         float(-arr[:, 1].mean()), float(arr[:, 5].mean()), float(meta["mileage"])))
        print(maker, len(rows), flush=True)
    d = pd.DataFrame(rows, columns=["manufacturer", "vehicle", "charge_segment", "current_a", "temp_c", "mileage"])
    d.groupby(["manufacturer", "vehicle", "charge_segment"]).mean().reset_index().to_csv(FIELD, index=False)


if __name__ == "__main__":
    res = {"MIT": mit(), "XJTU": xjtu()}
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(len(res["MIT"]), len(res["XJTU"]), flush=True)
    field()
