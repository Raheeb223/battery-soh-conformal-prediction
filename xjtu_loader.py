"""
XJTU battery data (55 NCM 18650 cells, six batches). Capacities come from the "summary" of each .mat file;
the current and the cut-off voltage of every cycle come from its raw trace (extract_cycles.py).

The capacity of a cycle depends on the discharge current and the cut-off voltage, and batches 3 to 6 change
both from cycle to cycle. A series that mixes them is not a capacity-fade curve, so one repeated condition is
used per batch, always a full discharge to 2.5 V:

  batch 1, 2   2 A, every cycle
  batch 3      1 A, every fifth cycle (the batch repeats 1, 2, 4, 6, 10 A)
  batch 4      2 A, every sixth cycle (the other five discharges stop at 3.0 V)
  batch 5      2 A, about every tenth cycle (the others are random and stop at 3.0 V)
  batch 6      1 A, about every sixth cycle (the others are timed satellite discharges at 1.334 A: their
               charge is set by the eclipse schedule, 0.11 to 1.60 Ah, and measures no capacity)

The first cycle of a cell (0.4 A, a characterization) is not a reference cycle in any batch.

load_all(mixed=True) returns the series of all full and 3.0 V discharges of batches 3 to 5 instead. It is
used only by operating_condition_test.py, which asks what the mixing does to calibration.
"""
import extract_cycles
from selection import Selection

REFERENCE_A = {1: 2.0, 2: 2.0, 3: 1.0, 4: 2.0, 5: 2.0, 6: 1.0}


def load_all(mixed=False):
    raw = extract_cycles.load("XJTU")
    s = Selection("XJTU", raw[raw["batch"].isin([3, 4, 5])] if mixed else raw)
    amp = -s.df["current"]
    s.drop(amp < 0.5, "first characterization cycle at 0.4 A")
    if not mixed:
        amp, ref = -s.df["current"], s.df["batch"].map(REFERENCE_A)
        s.drop((amp - ref).abs() > 0.15, "discharge current other than the batch's reference")
        s.drop(s.df["v_min"] > 2.6, "discharge stopped above 2.5 V")
    return s.finish(["cycle_raw"])


if __name__ == "__main__":
    print(load_all().groupby(["batch", "cell_id"]).size().groupby("batch").describe())
