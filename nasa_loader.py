"""
NASA PCoE battery aging data (34 cells, B0005 to B0056): one capacity value per discharge run.

Used: the 23 cells cycled with one discharge current at one ambient temperature (24, 43, or 4 C).
Not used, according to the README files that come with the data:
  B0038 to B0044  several discharge currents and temperatures within one cell
  B0049 to B0052  the control software crashed (25 runs or fewer)
The READMEs also report discharge runs of very low capacity whose cause was not analysed. A run below 65%
of the cell's median capacity is an aborted discharge and is removed.

Run extract_cycles.py NASA first.
"""
import extract_cycles
from selection import Selection

MIXED = {f"B00{k}" for k in (38, 39, 40, 41, 42, 43, 44)}
CRASHED = {f"B00{k}" for k in (49, 50, 51, 52)}


def load_all():
    s = Selection("NASA", extract_cycles.load("NASA"))
    s.drop(s.df["cell_id"].isin(MIXED), "several discharge currents or temperatures within the cell (README)")
    s.drop(s.df["cell_id"].isin(CRASHED), "control software crashed (README)")
    med = s.df.groupby("cell_id")["capacity"].transform("median")
    s.drop(~(s.df["capacity"] >= 0.65 * med), "aborted discharge (below 65% of the cell's median)")
    return s.finish(["t_start"])


if __name__ == "__main__":
    print(load_all().groupby("cell_id").size())
