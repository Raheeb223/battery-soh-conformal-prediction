"""
Beijing Institute of Technology data (DOI 10.17632/kw34hhw7xg.3; LR1865SZ cells, 72 used): the charge of the
discharge half of every cycle.

  fixed      17 cells, one charge and one discharge current per cell
  arbitrary  55 cells, always discharged at 3C (7.2 A); the charging current is drawn at random (1C, 2C, or 3C)
             and stays for a few cycles. Charging stops at 4.2 V without a constant-voltage step, so a faster
             charge stores less and the next discharge delivers less. The capacity series steps whenever the
             charging current changes. This is the recorded behaviour of the cell in use, not ageing, and the
             paper treats it as such.

Removed: the first record of each cell (the discharge that follows the preparation, no charge before it) and
the last (a charge without a discharge). The first20cycle files are an earlier test at 1C / C/2 and are not
part of this series. One folder has no main file.

Run extract_cycles.py BIT first.
"""
import extract_cycles
from selection import Selection


def load_all():
    s = Selection("BIT", extract_cycles.load("BIT"))
    s.drop(s.df["capacity"].isna(), "charge without a discharge (last record)")
    s.drop(s.df["charge_capacity"].isna(), "discharge without a charge before it (first record)")
    return s.finish(["cycle_raw"])


if __name__ == "__main__":
    print(load_all().groupby("cell_id").size().describe())
