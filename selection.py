"""
Row selection with a count for every rule, shared by the dataset loaders.

A loader starts from the cycle table of extract_cycles.py, removes rows with Selection.drop(mask, reason),
and returns Selection.finish(), which numbers the kept cycles of each cell 1..N in test order and has the
columns preprocessing.py needs (dataset, cell_id, cycle, capacity) plus the raw fields.
"""
import pandas as pd


class Selection:
    def __init__(self, dataset, raw):
        self.dataset, self.df = dataset, raw.reset_index(drop=True)
        self.counts = {"raw_rows": len(raw), "raw_cells": int(raw["cell_id"].nunique()), "removed": {}}

    def drop(self, mask, reason):
        mask = pd.Series(mask, index=self.df.index).fillna(False).astype(bool)
        cells = self.df["cell_id"].nunique()
        self.df = self.df[~mask].reset_index(drop=True)
        self.counts["removed"][reason] = {"rows": int(mask.sum()), "cells": int(cells - self.df["cell_id"].nunique())}

    def finish(self, order):
        d = self.df.sort_values(["cell_id"] + order, kind="stable").reset_index(drop=True)
        d["cycle"] = d.groupby("cell_id").cumcount() + 1
        d["dataset"] = self.dataset
        self.counts.update(kept_rows=len(d), kept_cells=int(d["cell_id"].nunique()))
        for r, n in self.counts["removed"].items():
            print(f"  [{self.dataset}] {r}: {n['rows']} rows" + (f", {n['cells']} whole cells" if n["cells"] else ""))
        print(f"  [{self.dataset}] kept {len(d)} of {self.counts['raw_rows']} rows, {d['cell_id'].nunique()} cells")
        d.attrs["selection"] = self.counts
        return d
