"""
RWTH Aachen aging data (48 Sanyo 18650 cells; DOI 10.18154/RWTH-2021-04545): one capacity per aging cycle.

A cell has 11 to 17 cycling sessions (files marked TBA_Zyk), each followed by a reference test (TBA_CU,
TBA_CUv2, ...). Only the cycling sessions are used: a reference file is one record with several discharges.
The capacity of a cycle is the rise of the discharge counter AhEla within it. The aging cycle runs between 3.5
and 3.9 V at about 2C, so this is the capacity of that voltage window, not of the full range.

Removed: records before the first cycle (Zyklus 0); the first cycle of every session, which starts part-way
through a discharge (about a third of its neighbours' capacity); cycles that were not charged to 3.9 V (the
last one of a stopped session); cycles without discharge (one session of cell 019 was not connected).

Run extract_cycles.py RWTH first.
"""
import extract_cycles
from selection import Selection


def load_all():
    s = Selection("RWTH", extract_cycles.load("RWTH"))
    s.drop(s.df["kind"] != "TBA_Zyk", "reference, impedance, or preparation file")
    s.drop(s.df["cycle_raw"] <= 0, "record before the first cycle")
    s.drop(s.df["capacity"] < 0.05, "no discharge")
    s.drop(s.df.groupby("source")["cycle_raw"].transform("min") == s.df["cycle_raw"], "first cycle of a session")
    s.drop(s.df["v_max"] < 3.895, "not charged to 3.9 V before")
    return s.finish(["session", "cycle_raw"])


if __name__ == "__main__":
    print(load_all().groupby("cell_id").size().describe())
