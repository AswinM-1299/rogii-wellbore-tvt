"""Build notebooks/kaggle_grid_hmm_stack.ipynb: a self-contained Kaggle notebook that writes the
rogii_tvt package to disk with %%writefile cells and runs the pipeline (no internet, no external datasets)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
pkg = root / "rogii_tvt"
files = ["__init__.py", "data.py", "trackers.py", "spatial.py", "features.py", "pipeline.py", "csrc/likpf.c", "csrc/gridhmm.c"]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md("""
# ROGII Wellbore Geology Prediction — grid-HMM + particle filter + GBDT stack

Self-contained version of the pipeline in the GitHub repo `rogii-wellbore-tvt`.
No internet and no external datasets: the package is written to disk below, the C trackers are compiled
with `gcc`, and everything (trackers on all train wells, GBDT stack) runs inside the notebook (~20-30 min on 4 CPU cores).

Local 5-fold GroupKFold CV on the 773 train wells (pooled RMSE, ft): hold-last 15.91 · lik-PF 11.31 · grid-HMM 12.17 · **stack 8.87**.
"""), code("import os, sys\nos.makedirs('rogii_tvt/csrc', exist_ok=True)\nsys.path.insert(0, '.')")]
for f in files:
    cells.append(code(f"%%writefile rogii_tvt/{f}\n" + (pkg / f).read_text()))
cells += [code("""
import glob
from pathlib import Path
DATA = next((Path(p) for p in ['/kaggle/input/competitions/rogii-wellbore-geology-prediction',
                                 '/kaggle/input/rogii-wellbore-geology-prediction'] if Path(p, 'train').exists()),
            Path(glob.glob('/kaggle/input/**/sample_submission.csv', recursive=True)[0]).parent)
print(DATA)
"""), code("""
from rogii_tvt.pipeline import main
# add '--cv' to also print the 5-fold OOF report (roughly doubles the GBDT time)
sub = main(['--data', str(DATA), '--out', '/kaggle/working', '--n-jobs', str(os.cpu_count()), '--n-seeds', '16'])
sub.head()
"""), md("""
### Optional: blend with another submission
If you attach the output of a different notebook (for example the original public-rebuild notebook) as an input,
you can blend it here. The weight is a guess, not CV-validated — compare on the public LB.
"""), code("""
OTHER = None   # e.g. '/kaggle/input/my-other-notebook/submission.csv'
W_THIS = 0.6
if OTHER:
    import pandas as pd
    a = pd.read_csv('/kaggle/working/submission.csv'); b = pd.read_csv(OTHER).set_index('id').loc[a['id']]
    a['tvt'] = W_THIS * a['tvt'].values + (1 - W_THIS) * b['tvt'].values
    a.to_csv('/kaggle/working/submission.csv', index=False); print('blended', a.shape)
""")]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = root / "notebooks" / "kaggle_grid_hmm_stack.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
