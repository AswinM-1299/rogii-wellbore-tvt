"""Regional structure prior: the formation-top surfaces (EGFDU etc.) of the training wells, interpolated in X/Y.

Within a well TVT + Z - EGFDU is constant (std ~0.007 ft), so TVT on the unseen section is
    TVT = const + S(X, Y) - Z,
where S is the formation surface. We estimate S from neighbouring train wells (IDW, with a
per-well offset because each well's interpretation is shifted) and calibrate const on the
known prefix. Alone it is weak (~18 ft RMSE) but it is a useful, independent feature.
"""
import numpy as np
from scipy.spatial import cKDTree

from .data import C

REF = "EGFDU"


class Surface:
    def __init__(self, wells, step=40, k=160, iters=5):
        P, S, W = [], [], []
        for i, a in enumerate(wells):
            a = a[::step]
            m = np.isfinite(a[:, C[REF]])
            P.append(a[m][:, [C["X"], C["Y"]]]); S.append(a[m][:, C[REF]]); W.append(np.full(m.sum(), i))
        self.P, self.S, self.W = np.vstack(P), np.concatenate(S), np.concatenate(W)
        self.nw, self.k = len(wells), k
        self.tree = cKDTree(self.P)
        self.b = np.zeros(self.nw)
        d, j = self.tree.query(self.P, k=k)
        for _ in range(iters):
            res = self.S - self._interp(d, j, self.W)
            nb = np.array([np.nanmedian(res[self.W == i]) if np.isfinite(res[self.W == i]).any() else 0.0
                           for i in range(self.nw)])
            self.b = nb - np.median(nb)

    def _interp(self, d, j, exclude=None):
        V = self.S[j] - self.b[self.W[j]]
        w = 1.0 / (d + 50.0) ** 2
        if exclude is not None:
            ex = np.asarray(exclude)
            w = np.where(self.W[j] == (ex[:, None] if ex.ndim else ex), 0, w)
        sw = w.sum(1)
        return np.where(sw == 0, np.nan, (w * V).sum(1) / np.where(sw == 0, 1, sw))

    def R(self, xy, exclude=None):
        d, j = self.tree.query(xy, k=self.k)
        return self._interp(d, j, exclude)


def spatial_pred(surface, hw, exclude=None, ntail=100):
    ti, z = hw[:, C["TVT_input"]], hw[:, C["Z"]]
    kn, evi = np.flatnonzero(np.isfinite(ti)), np.flatnonzero(np.isnan(ti))
    last = kn[-1]
    idx = np.arange(len(hw))
    sub = np.unique(np.r_[idx[::10], last, len(hw) - 1])
    R = surface.R(hw[sub][:, [C["X"], C["Y"]]], exclude=exclude)
    ok = np.isfinite(R)
    if ok.sum() < 3:
        return np.full(len(evi), ti[last])
    Rf = np.interp(idx, sub[ok], R[ok])
    tail = kn[-ntail:]
    const = np.median(ti[tail] + z[tail] - Rf[tail])
    return (const + Rf - z)[evi]
