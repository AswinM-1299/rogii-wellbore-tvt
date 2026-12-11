"""GR-to-typewell trackers implemented in C (compiled on first use with gcc, loaded via ctypes).

* likpf  - likelihood-weighted particle-filter ensemble (port of the public 128-seed lik-PF).
* ghmm   - 2-D grid HMM over (TVT offset, dip rate) solved exactly with forward-backward.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .data import C

_HERE = Path(__file__).parent / "csrc"
_dp = np.ctypeslib.ndpointer(np.float64, flags="C")


def _build(name):
    src = _HERE / f"{name}.c"
    h = hashlib.md5(src.read_bytes()).hexdigest()[:10]
    out_dir = Path(os.environ.get("ROGII_BUILD_DIR", Path(tempfile.gettempdir()) / "rogii_tvt_build"))
    out_dir.mkdir(parents=True, exist_ok=True)
    so = out_dir / f"{name}_{h}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"], check=True)
        os.replace(tmp, so)
    return ctypes.CDLL(str(so))


_LIB = {}


def _lib(name):
    if name not in _LIB:
        lib = _build(name)
        if name == "likpf":
            lib.likpf.argtypes = [ctypes.c_int, _dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                  ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int] + [ctypes.c_double] * 7 + [_dp, _dp]
        else:
            lib.gridhmm.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_int,
                                    ctypes.c_double, ctypes.c_double] + [ctypes.c_double] * 6 + [_dp, _dp, _dp]
        _LIB[name] = lib
    return _LIB[name]


def _typewell(tw):
    o = np.argsort(tw[:, 0])
    tt, tg = tw[o, 0], tw[o, 1]
    tg = np.where(np.isfinite(tg), tg, np.nanmean(tg))
    return tt, tg


def _fill(x, fb):
    m = np.isfinite(x)
    if m.sum() < 2:
        return np.full(len(x), fb)
    i = np.arange(len(x))
    return np.interp(i, i[m], x[m])


def _prefix_stats(hw, tt, tg):
    ti, z, md, gr = (hw[:, C[k]] for k in ("TVT_input", "Z", "MD", "GR"))
    kn = np.flatnonzero(np.isfinite(ti))
    evi = np.flatnonzero(np.isnan(ti))
    tw_at = np.interp(ti[kn], tt, tg)
    gs = float(np.clip(np.nanstd(np.where(np.isfinite(gr[kn]), gr[kn], 0) - tw_at), 10, 60))
    tail = kn[-30:]
    dt, dz, dm = np.diff(ti[tail]), np.diff(z[tail]), np.diff(md[tail])
    m = dm > 0
    ir = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0
    return kn, evi, gs, ir


def likpf(hw, tw, n_particles=500, n_seeds=16, scales=(3, 5, 8, 12), init_spr=4.5, seed_base=0,
          MOM=0.998, VN=0.002, PN=0.005, RP=0.1, RR=0.001, RESAMP=0.5):
    """Returns dict of eval-row TVT predictions ({'scale_3',..,'mean'}) and eval row indices."""
    tt, tg = _typewell(tw)
    kn, evi, gs, ir = _prefix_stats(hw, tt, tg)
    ti, z, md = hw[:, C["TVT_input"]], hw[:, C["Z"]], hw[:, C["MD"]]
    last = kn[-1]
    step = 0.2
    gg = np.interp(np.arange(tt.min(), tt.max() + step, step), tt, tg).astype(np.float64)
    gr = _fill(hw[:, C["GR"]], tg.mean())
    n = len(evi)
    preds = np.zeros(n_seeds * n)
    liks = np.zeros(n_seeds)
    _lib("likpf").likpf(n, np.ascontiguousarray(md[evi]), np.ascontiguousarray(z[evi]), np.ascontiguousarray(gr[evi]),
                        gg, len(gg), float(tt.min()), step, gs, float(ti[last] + z[last]), ir, n_particles, n_seeds,
                        seed_base, MOM, VN, PN, RP, RR, RESAMP, init_spr, preds, liks)
    preds = preds.reshape(n_seeds, n)
    ln = liks - liks.max()
    out = {}
    for sc in scales:
        w = np.exp(ln / sc)
        out[f"scale_{sc}"] = (w / w.sum()) @ preds
    out["mean"] = preds.mean(0)
    return out, evi


HMM_DEFAULT = dict(sub=4, du=1.0, Lu=160.0, dr=0.004, Lr=0.12, sig0=1.0, sir=0.01, vn=0.001, mom=0.998,
                   sigu=0.0, tau=2.0, eps=0.02, gsmul=1.0, gsmin=10.0, gsmax=60.0)


def ghmm(hw, tw, **kw):
    """2-D grid HMM (TVT offset x dip-rate). Returns ({'filt','smooth','std'}, eval row indices)."""
    P = dict(HMM_DEFAULT, **kw)
    tt, tg = _typewell(tw)
    kn, evi, gs, ir = _prefix_stats(hw, tt, tg)
    gs = float(np.clip(gs * P["gsmul"], P["gsmin"], P["gsmax"]))
    ti, z, md, gr = (hw[:, C[k]] for k in ("TVT_input", "Z", "MD", "GR"))
    last = kn[-1]
    T0 = ti[last]
    grm = np.isfinite(gr)
    nu = int(2 * P["Lu"] / P["du"]) + 1
    uu = (np.arange(nu) - (nu - 1) / 2) * P["du"]
    nr = int(2 * P["Lr"] / P["dr"]) + 1
    egr = np.interp(T0 + uu, tt, tg)
    sub = int(P["sub"])
    steps = evi[sub - 1::sub]
    if len(steps) == 0 or steps[-1] != evi[-1]:
        steps = np.r_[steps, evi[-1]]
    prev = np.r_[last, steps[:-1]]
    E = np.ones((len(steps), nu))
    for k in range(len(steps)):
        rows = np.arange(prev[k] + 1, steps[k] + 1)
        rows = rows[grm[rows]]
        if len(rows):
            d = (gr[rows][:, None] - egr[None, :]) / gs
            l = np.log((1 - P["eps"]) * np.exp(-0.5 * np.minimum(d * d, 60)) + P["eps"]).sum(0) * P["tau"]
            E[k] = np.exp(l - l.max())
    dmd = np.ascontiguousarray(md[steps] - md[prev])
    dzs = np.ascontiguousarray(z[steps] - z[prev])
    sm, fm, ss = (np.zeros(len(steps)) for _ in range(3))
    _lib("gridhmm").gridhmm(len(steps), dmd, dzs, np.ascontiguousarray(E.ravel()), nu, P["du"], nr, P["dr"], float(ir),
                            P["sig0"], float(ir), P["sir"], P["vn"], P["mom"], P["sigu"], sm, fm, ss)
    xs = np.r_[last, steps]
    filt = T0 + np.interp(evi, xs, np.r_[0, fm])
    smooth = T0 + np.interp(evi, xs, np.r_[0, sm])
    smooth = np.where(np.isfinite(smooth), smooth, filt)
    return {"filt": filt, "smooth": smooth, "std": np.nan_to_num(np.interp(evi, xs, np.r_[0, ss]))}, evi
