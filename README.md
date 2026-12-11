# ROGII Wellbore Geology Prediction — TVT tracking

Code for the Kaggle competition [ROGII Wellbore Geology Prediction](https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction).
The task: for each horizontal well, predict **TVT** (true vertical thickness, the well's position inside the
stratigraphic column) along the unseen part of the lateral. The inputs are the trajectory (MD, X, Y, Z), the
gamma-ray log (GR) of the horizontal well, a short known TVT prefix, and a vertical **typewell** (GR vs TVT).

This repo has two pipelines:

| | Notebook | Status |
|---|---|---|
| Original submission | `notebooks/original_public_rebuild_lb9620.ipynb` | public LB **9.620**. A rebuild of several public notebooks. It needs external Kaggle datasets (pretrained LGBM/CatBoost artifacts and the `koolbox` wheel). |
| **New pipeline (this repo's package)** | `notebooks/kaggle_grid_hmm_stack.ipynb` / `python -m rogii_tvt.pipeline` | self-contained, CV **8.87**. Not yet scored on the LB. |

## Results (5-fold GroupKFold over all 773 train wells, pooled RMSE in ft)

| Model | CV RMSE |
|---|---|
| Hold last known TVT | 15.91 |
| Spatial formation-surface prior (alone) | 17.87 |
| Grid HMM (alone) | 12.17 |
| Likelihood-weighted particle filter, 16 seeds (alone) | 11.31 |
| Simple 50/50 blend of HMM + PF (193-well holdout) | 10.6 |
| **GBDT stack over all of the above** | **8.87** |

For reference, the original notebook reports CV of 10.42 for its ridge stack and 9.21 for its best pretrained
component. The folds are grouped by well, so no well appears in both train and validation.

## Method

**1. Key observation.** In every train well, `TVT + Z − S` is constant to about 0.007 ft, where `S` is any of the
formation-top columns (ANCC … BUDA). So TVT is fully set by the depth of the formation surface under the
bit: `TVT = c + S(X, Y) − Z`. Predicting TVT means tracking how the formation moves relative to the well.

**2. Trackers** (C code, compiled with `gcc` on first use and called through `ctypes`):

* **Likelihood-weighted particle filter (`likpf.c`).** A port of the public 128-seed lik-PF. The state is
  (U = TVT + Z, dip rate). The emission is the horizontal GR against the typewell GR at the particle's TVT.
  Seeds are weighted by their total log-likelihood.
* **2-D grid HMM (`gridhmm.c`, new).** It uses the same physics, but the state space is a regular grid:
  TVT offset (±160 ft at 1 ft) × dip rate (±0.12 at 0.004). Exact forward–backward replaces sampling, so there
  is no particle degeneracy, and it also returns a smoothed posterior and its uncertainty. Each block of 4 ft
  multiplies the GR likelihoods with tempering τ and a robust floor. Two variants are used:
  (τ=2, rate noise 0.001) and (τ=1.5, 0.0013).

**3. Spatial prior (`spatial.py`).** The formation surface `S` is interpolated from neighbouring train wells by
IDW, with a per-well offset estimated iteratively because each well's interpretation is shifted. The constant
`c` is calibrated on the known prefix. During training, the well's own surface is always excluded.

**4. Stack (`features.py`, `pipeline.py`).** About 40 row-level features go into a scikit-learn
`HistGradientBoostingRegressor`. They include the tracker outputs as deltas from the last known TVT, the HMM
posterior std, PF seed dispersion, the spatial prediction, distance since the last known point, prefix slopes,
and GR residuals against the typewell at each tracker's TVT. The target is `TVT − last known TVT`. A per-well
Savitzky–Golay filter smooths the predictions.

## Usage

```bash
pip install -r requirements.txt        # also needs gcc on PATH
python -m rogii_tvt.pipeline \
    --data /path/to/rogii-wellbore-geology-prediction \
    --out outputs --cv                  # --cv prints the GroupKFold report
```

`outputs/submission.csv` is written in `sample_submission.csv` order. The tracker outputs are cached in
`outputs/components_*.pkl`, so a re-run only retrains the GBDT. On 4 cores a full run takes about 20–30 min.

**Kaggle:** upload `notebooks/kaggle_grid_hmm_stack.ipynb`, add the competition data, and run with internet off.
The notebook writes the package with `%%writefile` cells, so no extra datasets are needed. If you change the
package, rebuild the notebook with `python scripts/make_kaggle_notebook.py`.

## Repository layout

```
rogii_tvt/
  data.py        CSV loading, column map
  trackers.py    ctypes wrappers + on-the-fly gcc build
  csrc/likpf.c   particle-filter ensemble
  csrc/gridhmm.c 2-D grid HMM forward-backward
  spatial.py     formation-surface prior from neighbouring wells
  features.py    row-level features
  pipeline.py    end-to-end CLI
notebooks/
  kaggle_grid_hmm_stack.ipynb          self-contained Kaggle notebook (new pipeline)
  original_public_rebuild_lb9620.ipynb original submission (LB 9.620)
scripts/make_kaggle_notebook.py
```

## Notes

* The competition data is not included (see `.gitignore`). Download it from Kaggle.
* The original notebook has a "contact override" that copies TVT from the train copy of a well. It only fires
  for the 3 public test wells, which are duplicates of train wells, so it has no effect on the hidden test set.
  The new pipeline doesn't use it. Overlapping wells are scored as if unseen.
* Ideas for further gains: tune the HMM on the full CV, add an HMM variant driven by the spatial dip prior,
  run more PF seeds, and blend with the original pipeline's submission (the notebook has an optional cell for this).

## Credits

The particle-filter, beam-search and feature ideas in the original notebook come from public Kaggle notebooks
in this competition (including the lik-PF / selector notebooks and the `koolbox` trainer). The grid HMM,
spatial prior and stack in `rogii_tvt/` are new.

## License

MIT
