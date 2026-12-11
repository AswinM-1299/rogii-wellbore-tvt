"""Loading horizontal-well / typewell CSVs into compact numpy arrays."""
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["MD", "X", "Y", "Z", "GR", "TVT_input", "TVT", "ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
C = {c: i for i, c in enumerate(COLS)}
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def list_wells(data_dir, split):
    return sorted(p.name.split("__")[0] for p in (Path(data_dir) / split).glob("*__horizontal_well.csv"))


def load_well(data_dir, split, wid):
    """Return (hw, tw): hw is an (n, len(COLS)) float array (missing columns = NaN), tw is (m, 2) [TVT, GR]."""
    base = Path(data_dir) / split
    d = pd.read_csv(base / f"{wid}__horizontal_well.csv")
    hw = np.full((len(d), len(COLS)), np.nan)
    for i, c in enumerate(COLS):
        if c in d:
            hw[:, i] = d[c].to_numpy(float)
    t = pd.read_csv(base / f"{wid}__typewell.csv")
    tw = t[["TVT", "GR"]].to_numpy(float)
    return hw, tw


def split_known(hw):
    ti = hw[:, C["TVT_input"]]
    ev = np.isnan(ti)
    return np.flatnonzero(~ev), np.flatnonzero(ev)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))
