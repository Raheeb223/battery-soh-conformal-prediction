"""
Oxford Battery Degradation Dataset 1 (8 cells): the charge of the C1dc characterization discharge, recorded
about every 100 drive cycles. One step of the series is therefore about 100 cycles of use.

Run extract_cycles.py Oxford first.
"""
import extract_cycles
from selection import Selection


def load_all():
    s = Selection("Oxford", extract_cycles.load("Oxford"))
    s.drop(~(s.df["capacity"] > 0), "no capacity value")
    return s.finish(["cycle_raw"])


if __name__ == "__main__":
    print(load_all().groupby("cell_id").size())
