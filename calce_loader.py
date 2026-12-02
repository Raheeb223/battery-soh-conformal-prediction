"""
CALCE CS2 and CX2 cells (11 cells with Arbin .xlsx workbooks): the charge discharged in each cycle.

  capacity   rise of Discharge_Capacity within the cycle. The column restarts every cycle in some workbooks
             and keeps counting in others; the rise is right for both, and agrees with the time integral of
             the current (extract_cycles.py stores both; tests/check_data_layer.py compares them).
  order      the recorded start time of the cycle, not the file name.
  removed    cycles recorded in two workbooks (50 cycles each of CS2_35 and CS2_38, same start time);
             cycles without a complete discharge (a session that stopped before 2.7 V, or never discharged);
             cycles that did not start from a full charge;
             cycles whose record holds several discharges.

CS2_8, CS2_21, and CX2_31 exist only as text files of another tester and are not used.
Occasional complete discharges about 15% below their neighbours, after a shorter charge, are real and stay.

Run extract_cycles.py CALCE first.
"""
import extract_cycles
from selection import Selection


def load_all():
    s = Selection("CALCE", extract_cycles.load("CALCE"))
    s.drop(s.df.duplicated(["cell_id", "t_start", "capacity"]), "same cycle in two workbooks")
    s.drop(~(s.df["v_min"] < 2.75), "no complete discharge to 2.7 V")
    s.drop(s.df["v_first"] < 4.15, "not charged to 4.2 V before")
    med = s.df.groupby("cell_id")["capacity"].transform("median")
    s.drop(s.df["capacity"] > 1.5 * med, "several discharges in one record")
    return s.finish(["t_start"])


if __name__ == "__main__":
    print(load_all().groupby("cell_id").size())
