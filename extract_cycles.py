"""
Reads every raw laboratory file once and writes one row per recorded cycle to cache/raw_cycles/<dataset>.pkl.

Nothing is removed here. Each row keeps the quantities the loaders need to decide, on physical grounds,
whether the cycle is a full capacity measurement:

  capacity   discharged charge of the cycle (Ah)
  current    median discharge current (A, negative)
  v_min      lowest voltage of the cycle (V)
  t_start    start time recorded in the file (absent for XJTU and Oxford)
  source     raw file, plus the fields named in each function below

The loaders (<dataset>_loader.py) apply the selection rules; cell_selection.py counts the rows each removes.

Run:  python extract_cycles.py [NASA CALCE Oxford MIT BIT XJTU RWTH]
"""
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.io as sio

import config

OUT = os.path.join(config.CACHE_DIR, "raw_cycles")
WORKERS = int(os.environ.get("SOH_WORKERS", 8))


def path(name):
    return os.path.join(OUT, f"{name}.pkl")


def load(name):
    if not os.path.exists(path(name)):
        raise FileNotFoundError(f"{path(name)} not found: run python extract_cycles.py {name}")
    return pd.read_pickle(path(name))


def _median(i):
    return float(np.median(i)) if len(i) else np.nan


# ---- NASA: one row per discharge run ---------------------------------------------------------------
def nasa_file(f):
    key = os.path.basename(f)[:-4]
    m = sio.loadmat(f)
    inner = key if key in m else next(k for k in m if not k.startswith("__"))
    rows = []
    for c in m[inner][0, 0]["cycle"][0]:
        if c["type"][0] != "discharge":
            continue
        d = c["data"][0, 0]
        q = d["Capacity"].ravel() if "Capacity" in d.dtype.names else []
        i, v = d["Current_measured"].ravel(), d["Voltage_measured"].ravel()
        t = [float(u) for u in c["time"].ravel()]
        rows.append(dict(cell_id=key, capacity=float(q[0]) if len(q) else np.nan, current=_median(i[i < -0.3]),
                         v_min=float(v.min()) if len(v) else np.nan, ambient=float(c["ambient_temperature"][0, 0]),
                         t_start=pd.Timestamp(*[int(u) for u in t[:5]]) + pd.Timedelta(seconds=t[5]),
                         source=os.path.basename(f)))
    return rows


def nasa():
    return nasa_file, sorted(glob.glob(os.path.join(config.NASA_DIR, "**", "*.mat"), recursive=True))


# ---- CALCE: one row per (workbook, Cycle_Index); the sheets of a workbook are joined ----------------
def calce_file(f):
    x = pd.ExcelFile(f)
    need = ["Cycle_Index", "Date_Time", "Test_Time(s)", "Current(A)", "Voltage(V)", "Discharge_Capacity(Ah)"]
    parts = []
    for s in x.sheet_names:
        if "channel" in s.lower():
            d = x.parse(s)
            if all(c in d.columns for c in need):
                parts.append(d[need].dropna())
    if not parts:
        return []
    d = pd.concat(parts).sort_values("Test_Time(s)", kind="stable")
    cell = os.path.relpath(f, config.ROOT_DIR).split(os.sep)[0]
    rows = []
    for c, g in d.groupby("Cycle_Index", sort=False):
        i, t, q = (g[k].to_numpy(float) for k in ("Current(A)", "Test_Time(s)", "Discharge_Capacity(Ah)"))
        # The counter restarts every cycle in some workbooks and keeps running in others; its rise within
        # the cycle is the discharged charge in both cases.
        qi = float(-np.sum(np.minimum((i[1:] + i[:-1]) / 2, 0) * np.clip(np.diff(t), 0, 600)) / 3600) if len(t) > 1 else 0.0
        dis = g[i < -0.02]
        rows.append(dict(cell_id=cell, capacity=float(q.max() - q.min()), capacity_integrated=qi, current=_median(i[i < -0.02]),
                         v_min=float(dis["Voltage(V)"].min()) if len(dis) else np.nan,
                         v_first=float(g["Voltage(V)"].max()), cycle_raw=int(c),
                         t_start=pd.Timestamp(g["Date_Time"].iloc[0]), t_end=pd.Timestamp(g["Date_Time"].iloc[-1]),
                         source=os.path.basename(f)))
    return rows


def calce():
    fs = [f for d in sum(config.CALCE_DIRS.values(), [])
          for f in glob.glob(os.path.join(d, "**", "*.xls*"), recursive=True)]
    return calce_file, sorted(f for f in fs if not os.path.basename(f).startswith("~"))


# ---- Oxford: the C1dc characterization discharge, about every 100 cycles -----------------------------
def oxford_file(f):
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    rows = []
    for k in sorted(u for u in m if re.match(r"[Cc]ell\d+", u)):
        s = m[k]
        names = sorted((u for u in s._fieldnames if re.match(r"cyc\d+", u)), key=lambda u: int(u[3:]))
        for n in names:
            c = getattr(s, n)
            if "C1dc" not in c._fieldnames:
                continue
            q, v = np.asarray(c.C1dc.q, float), np.asarray(c.C1dc.v, float)
            rows.append(dict(cell_id=k, capacity=float(np.max(np.abs(q))) / 1000, current=np.nan, v_min=float(v.min()),
                             cycle_raw=int(n[3:]), source=os.path.basename(f)))   # q is stored in mAh
    return rows


def oxford():
    return oxford_file, [config.OXFORD_MAT]


# ---- MIT: per-cycle summary of each structure file ------------------------------------------------
def mit_file(f):
    with open(f) as fh:
        txt = fh.read(6_000_000)
    dec = json.JSONDecoder()

    def field(k):
        i = txt.find(f'"{k}":')
        return None if i < 0 else dec.raw_decode(txt[i + len(k) + 3:].lstrip())[0]
    s, bar, protocol = None, None, None
    try:
        s, bar, protocol = field("summary"), field("barcode"), field("protocol")
    except ValueError:
        pass
    if s is None or bar is None:
        with open(f) as fh:
            d = json.load(fh)
        s, bar, protocol = d["summary"], d.get("barcode"), d.get("protocol")
    n = os.path.basename(f).replace("_structure.json", "")
    q = [np.nan if v is None else v for v in s["discharge_capacity"]]
    return [dict(cell_id=n, capacity=float(a), current=np.nan, v_min=np.nan, cycle_raw=int(c),
                 t_start=pd.to_datetime(t, utc=True), barcode=bar, protocol=protocol, source=os.path.basename(f))
            for a, c, t in zip(q, s["cycle_index"], s["date_time_iso"])]


def mit():
    fs = []
    for dp, dn, names in os.walk(config.MIT_DIR):
        dn[:] = [d for d in dn if not d.startswith((".", "backup")) and d not in ("outputs", "cache", "paper")]
        fs += [os.path.join(dp, f) for f in names if f.endswith("_structure.json")]
    return mit_file, sorted(f for f in fs if os.path.getsize(f) > 0)


# ---- BIT: discharge and charge half of every Cycle_Index --------------------------------------------
def bit_file(f):
    x = pd.ExcelFile(f)
    d = x.parse(x.sheet_names[0])
    kind = "arbitrary" if "Arbitrary" in f else "fixed"
    cell = "BIT_%s_%s" % (os.path.basename(os.path.dirname(f)).strip("#"), kind)
    rows = []
    for c, g in d.groupby("Cycle_Index", sort=True):
        i, q, v = (g[k].to_numpy(float) for k in ("Current(A)", "Capacity(Ah)", "Voltage(V)"))
        neg, pos = i < -0.02, i > 0.02
        rows.append(dict(cell_id=cell, capacity=float(q[neg].max()) if neg.any() else np.nan, current=_median(i[neg]),
                         v_min=float(v[neg].min()) if neg.any() else np.nan, cycle_raw=int(c),
                         charge_capacity=float(q[pos].max()) if pos.any() else np.nan, charge_current=_median(i[pos]),
                         v_max=float(v.max()), t_start=pd.Timestamp(g["Date_Time"].iloc[0]), source=os.path.basename(f)))
    return rows


def bit():
    fs = glob.glob(os.path.join(config.BIT_DIR, "*", "*", "*.xlsx"))
    return bit_file, sorted(f for f in fs if "first20cycle" not in os.path.basename(f).lower())


# ---- XJTU: per-cycle summary plus current and cut-off voltage of the raw trace -----------------------
def xjtu_file(f):
    b, name = os.path.basename(os.path.dirname(f)), os.path.basename(f)
    g = re.match(r"(.+)_battery-(\d+)\.mat$", name)
    cell = f"XJTU_{b}_{g[1]}_{g[2]}"
    m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    cap = np.atleast_1d(m["summary"].discharge_capacity_Ah).astype(float)
    data = np.atleast_1d(m["data"])
    if len(cap) != len(data):
        raise ValueError("summary and data have different lengths")
    rows = []
    for k, (a, c) in enumerate(zip(cap, data), 1):
        i, v = np.asarray(c.current_A, float), np.asarray(c.voltage_V, float)
        rows.append(dict(cell_id=cell, capacity=float(a), current=_median(i[i < -0.05]), charge_current=_median(i[i > 0.05]),
                         v_min=float(v.min()), cycle_raw=k, batch=int(b[-1]), protocol=g[1], source=name))
    return rows


def xjtu():
    return xjtu_file, sorted(glob.glob(os.path.join(config.XJTU_DIR, "Batch-*", "*.mat")))


# ---- RWTH: one row per (session file, Zyklus) --------------------------------------------------------
def rwth_file(f):
    name = os.path.basename(f)
    g = re.search(r"ep sanyo\s*(\d+)", name, re.I)
    kind = re.search(r"=(TBA_[A-Za-z0-9_]+|[a-z]*hundekuchen)=", name)
    stamp = re.search(r"(\d{4}-\d{2}-\d{2} \d{6})", name)
    d = pd.read_csv(f, skiprows=[1], usecols=["Zeit", "Zyklus", "AhEla", "Spannung", "Strom"])
    rows = []
    for z, x in d.groupby("Zyklus"):
        i, v = x["Strom"].to_numpy(float), x["Spannung"].to_numpy(float)
        rows.append(dict(cell_id=f"RWTH_ep_sanyo_{g[1]}", capacity=float(x["AhEla"].max() - x["AhEla"].min()),
                         current=_median(i[i < -0.05]), v_min=float(v.min()), v_max=float(v.max()), cycle_raw=int(z),
                         kind=kind[1] if kind else "?", session=stamp[1] if stamp else name,
                         t_start=pd.to_datetime(x["Zeit"].iloc[0], errors="coerce"), source=name))
    return rows


def rwth():
    fs = [f for f in glob.glob(os.path.join(config.RWTH_DIR, "*.csv"))
          if os.path.isfile(f) and "EIS" not in os.path.basename(f)
          and re.search(r"ep sanyo\s*\d+", os.path.basename(f), re.I)]
    empty = [f for f in fs if os.path.getsize(f) == 0]
    if empty:
        raise RuntimeError(f"{len(empty)} empty RWTH files; unpack them again from the .zip next to each: {empty[:3]}")
    return rwth_file, sorted(fs)


DATASETS = {"NASA": nasa, "CALCE": calce, "Oxford": oxford, "MIT": mit, "BIT": bit, "XJTU": xjtu, "RWTH": rwth}


def _safe(args):
    fn, f = args
    try:
        return f, fn(f), None
    except Exception as e:
        return f, [], f"{type(e).__name__}: {e}"


def main(names):
    os.makedirs(OUT, exist_ok=True)
    for n in names:
        fn, files = DATASETS[n]()
        rows, errors = [], []
        with ProcessPoolExecutor(WORKERS) as ex:
            for f, r, e in ex.map(_safe, [(fn, f) for f in files]):
                rows += r
                if e or not r:
                    errors.append(f"{os.path.basename(f)}: {e or 'no cycles'}")
        d = pd.DataFrame(rows)
        d.to_pickle(path(n))
        print(f"[extract] {n}: {len(files)} files, {d['cell_id'].nunique()} cells, {len(d)} rows, "
              f"{len(errors)} files without rows", flush=True)
        for e in errors:
            print("   ", e, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(DATASETS))
