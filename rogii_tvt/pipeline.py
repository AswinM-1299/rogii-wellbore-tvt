"""End-to-end pipeline: trackers -> features -> GBDT stack -> submission.csv

    python -m rogii_tvt.pipeline --data /path/to/rogii-wellbore-geology-prediction --out outputs
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .data import C, list_wells, load_well, rmse
from .features import well_features
from .spatial import Surface, spatial_pred
from .trackers import ghmm, likpf

HMM_A = dict(tau=1.5, vn=0.0013)
GBDT = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0,
            max_bins=255, early_stopping=False)


def _components(args):
    data_dir, split, wid, n_seeds = args
    hw, tw = load_well(data_dir, split, wid)
    if np.isnan(hw[:, C["TVT_input"]]).sum() == 0 or np.isfinite(hw[:, C["TVT_input"]]).sum() < 10:
        return wid, None
    pf, evi = likpf(hw, tw, n_seeds=n_seeds)
    hb, _ = ghmm(hw, tw)
    ha, _ = ghmm(hw, tw, **HMM_A)
    return wid, dict(evi=evi, pf=pf, hmmB=hb, hmmA=ha)


def compute_components(data_dir, split, wells, n_jobs, n_seeds, cache):
    done = pickle.load(open(cache, "rb")) if cache.exists() else {}
    todo = [w for w in wells if w not in done]
    if todo:
        t0 = time.time()
        with Pool(n_jobs) as pool:
            for i, (w, r) in enumerate(pool.imap_unordered(_components, [(data_dir, split, w, n_seeds) for w in todo])):
                done[w] = r
                if (i + 1) % 50 == 0:
                    print(f"  {split}: {i + 1}/{len(todo)} wells ({time.time() - t0:.0f}s)", flush=True)
                    pickle.dump(done, open(cache, "wb"))
        pickle.dump(done, open(cache, "wb"))
    return done


def smooth_per_well(df, col, win=61, poly=3):
    out = df[col].to_numpy(float).copy()
    for _, idx in df.groupby("well", sort=False).indices.items():
        v = out[idx]
        wl = min(win, len(v) if len(v) % 2 else len(v) - 1)
        if wl >= poly + 2:
            out[idx] = savgol_filter(v, wl, poly)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count())
    ap.add_argument("--n-seeds", type=int, default=16, help="particle-filter seeds per well")
    ap.add_argument("--max-train-wells", type=int, default=0, help="debug: limit train wells")
    ap.add_argument("--cv", action="store_true", help="report 5-fold GroupKFold OOF RMSE")
    ap.add_argument("--row-stride", type=int, default=4, help="train on every k-th row (rows are highly autocorrelated)")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr_w, te_w = list_wells(data, "train"), list_wells(data, "test")
    if a.max_train_wells:
        tr_w = tr_w[: a.max_train_wells]
    print(f"train wells {len(tr_w)} | test wells {len(te_w)}", flush=True)

    comp_tr = compute_components(data, "train", tr_w, a.n_jobs, a.n_seeds, out / "components_train.pkl")
    comp_te = compute_components(data, "test", te_w, a.n_jobs, a.n_seeds, out / "components_test.pkl")
    tr_w = [w for w in tr_w if comp_tr.get(w) is not None]

    print("spatial surface prior ...", flush=True)
    arrs = {w: load_well(data, "train", w) for w in tr_w}
    surf = Surface([arrs[w][0] for w in tr_w])
    widx = {w: i for i, w in enumerate(tr_w)}

    def feats(split, w, comp, hw, tw, is_train):
        sp = spatial_pred(surf, hw, exclude=widx.get(w))  # never use the well's own surface
        return well_features(w, hw, tw, comp["pf"], comp["hmmB"], comp["hmmA"], sp, is_train=is_train)

    train = pd.concat([feats("train", w, comp_tr[w], *arrs[w], True) for w in tr_w], ignore_index=True)
    train = train[train["target"].notna()] if "target" in train else train
    te_parts = []
    for w in te_w:
        if comp_te.get(w) is None:
            continue
        hw, tw = load_well(data, "test", w)
        te_parts.append(feats("test", w, comp_te[w], hw, tw, False))
    test = pd.concat(te_parts, ignore_index=True)
    fcols = [c for c in train.columns if c not in ("id", "well", "target")]
    X, y, g = train[fcols].to_numpy(np.float32), train["target"].to_numpy(), train["well"].to_numpy()
    s = a.row_stride

    if a.cv:
        oof = np.zeros(len(train))
        for k, (tr, va) in enumerate(GroupKFold(5).split(X, y, g)):
            m = HistGradientBoostingRegressor(**GBDT, random_state=k).fit(X[tr][::s], y[tr][::s])
            oof[va] = m.predict(X[va])
            print(f"  fold {k}: {rmse(oof[va], y[va]):.4f}", flush=True)
        train["oof"] = oof
        report = {"hold_last": rmse(0, y), "lik_pf": rmse(train["pf_scale_5"], y), "grid_hmm": rmse(train["hm_filt"], y),
                  "stack": rmse(oof, y), "stack_smoothed": rmse(smooth_per_well(train, "oof"), y)}
        print("CV pooled RMSE (ft):", {k: round(v, 4) for k, v in report.items()}, flush=True)
        pd.Series(report).to_csv(out / "cv_report.csv")

    models = [HistGradientBoostingRegressor(**GBDT, random_state=sd).fit(X[o::s], y[o::s])
              for sd, o in enumerate(range(min(s, 2)))]
    test["pred_delta"] = np.mean([m.predict(test[fcols].to_numpy(np.float32)) for m in models], 0)
    test["tvt"] = test["last_tvt"] + smooth_per_well(test, "pred_delta")

    sample = pd.read_csv(data / "sample_submission.csv")
    sub = sample[["id"]].merge(test[["id", "tvt"]], on="id", how="left")
    if sub["tvt"].isna().any():  # wells without a usable prefix: hold last known TVT
        for i in np.flatnonzero(sub["tvt"].isna().to_numpy()):
            w, r = sub.at[i, "id"].rsplit("_", 1)
            hw, _ = load_well(data, "test", w)
            kn = np.flatnonzero(np.isfinite(hw[:, C["TVT_input"]]))
            sub.at[i, "tvt"] = hw[kn[-1], C["TVT_input"]] if len(kn) else np.nanmean(test["tvt"])
    sub.to_csv(out / "submission.csv", index=False)
    print(f"wrote {out / 'submission.csv'} ({len(sub)} rows)")
    return sub


if __name__ == "__main__":
    main()
