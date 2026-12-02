"""
HUST dataset (Ma et al., Energy Environ. Sci. 2022; Mendeley Data doi:10.17632/nsc7hnsg4s.2, CC BY 4.0):
77 LFP/graphite cells (1.1 Ah), one charge protocol, different multi-stage discharge protocols, 30 degC.
Used only as an EXTERNAL test set: no model, quantile or rule in this repository was fitted on it.

Files: <HUST_DIR>/our_data/<cell>.pkl (sha256 of our_data.zip:
071d24617153693b0d29059568525e620f6af6512acc9d00c98c7adcf15125db).

The files are pickles. They are read with an unpickler that accepts only the numpy and pandas data
classes the files were checked to contain (no other code can be loaded from them).

Output: DataFrame with the canonical columns dataset, cell_id, cycle, capacity (Ah, per-cycle discharge).
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd

import config

HUST_DIR = os.path.join(config.ROOT_DIR, "external_data", "hust", "raw")

_ALLOWED = {
    ("builtins", "slice"): slice,
    ("numpy", "dtype"): np.dtype,
    ("numpy", "ndarray"): np.ndarray,
    ("pandas.core.frame", "DataFrame"): pd.DataFrame,
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return _ALLOWED[(module, name)]
        allowed = {("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
                   ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.base", "_new_Index"),
                   ("pandas.core.indexes.range", "RangeIndex"), ("pandas.core.internals.managers", "BlockManager")}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
        return super().find_class(module, name)


def read_cell(path):
    with open(path, "rb") as fh:
        return _SafeUnpickler(fh).load()


CACHE = os.path.join(config.CACHE_DIR, "hust_capacity.pkl")


def cycle_capacity(df):
    """Discharge capacity of one cycle (Ah): the counter runs down during discharge."""
    dis = df[df["Status"].str.startswith("Constant current discharge")]["Capacity (mAh)"]
    return (float(dis.max()) - float(dis.min())) / 1000.0 if len(dis) > 1 else np.nan


def load_all():
    if os.path.exists(CACHE):
        return pd.read_pickle(CACHE)
    rows = []
    for path in sorted(glob.glob(os.path.join(HUST_DIR, "our_data", "*.pkl"))):
        name = os.path.splitext(os.path.basename(path))[0]
        data = read_cell(path)[name]["data"]
        for cyc, df in data.items():
            rows.append(("HUST", f"HUST_{name}", int(cyc), cycle_capacity(df)))
        print(f"[hust] {name}: {len(data)} cycles")
    out = pd.DataFrame(rows, columns=["dataset", "cell_id", "cycle", "capacity"]).dropna()
    out.to_pickle(CACHE)
    return out
