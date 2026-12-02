"""
MIT / Stanford / Toyota fast-charging data (Severson et al.): one discharge capacity per cycle, from the
"summary" of each FastCharge_*_structure.json file.

Three corrections (nominal capacity 1.1 Ah):
  - cycle_index 0 of every file is the partial first record of the test (its capacity is up to 1.6 times the
    nominal one) and is removed;
  - the closing record of many files holds a second discharge (about 1.76 Ah) and is removed;
  - five batteries were tested in two consecutive batches and have two files with the same barcode. The
    second file continues the first, so the two are joined, in test order, under the name of the first and
    share its reference capacity. Treating them as two cells would put one battery into two splits.

Run extract_cycles.py MIT first.
"""
import extract_cycles
from selection import Selection


def load_all():
    raw = extract_cycles.load("MIT")
    first = raw.groupby("cell_id").agg(barcode=("barcode", "first"), t0=("t_start", "min")).reset_index()
    assert first["barcode"].notna().all()
    owner = first.sort_values("t0").groupby("barcode")["cell_id"].first()
    raw = raw.assign(cell_id=raw["barcode"].map(owner), record=raw["cell_id"])
    s = Selection("MIT", raw)
    s.counts["files"] = int(first["cell_id"].nunique())
    s.counts["joined_batteries"] = int((first.groupby("barcode").size() > 1).sum())
    s.drop(s.df["cycle_raw"] == 0, "cycle_index 0 (partial first record of a file)")
    s.drop(~(s.df["capacity"] > 0), "no capacity value")
    s.drop(s.df["capacity"] > 1.2, "closing record with two discharges (above 1.2 Ah)")
    t0 = s.df.groupby("record")["t_start"].transform("min")
    s.df = s.df.assign(record_start=t0)
    return s.finish(["record_start", "cycle_raw"])


if __name__ == "__main__":
    print(load_all().groupby("cell_id").size().describe())
