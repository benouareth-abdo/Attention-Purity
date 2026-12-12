"""Diagnosis of the weak spots on small imbalanced datasets (ilpd, kc2, blood-transfusion).

For each dataset and variant it reports balanced accuracy, minority/majority recall, the share of predictions that
are the majority class, tree size, and how the variants separate the possible causes:
  * pruning                 : 'no prune' variants,
  * majority-class purity   : 'balanced' (class-weighted) variants,
  * stopping threshold      : gamma > 0,
  * temperature             : tau = 0.2 versus 0.05.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold
from .tree import CriterionTree

DEFAULT_NAMES = ("ilpd", "kc2", "blood-transfusion-service-center")
DIAG_METHODS = {
    "CART": dict(criterion="gini"),
    "CART (balanced)": dict(criterion="gini", class_weight="balanced"),
    "CART (no prune)": dict(criterion="gini", prune=False),
    "C4.5": dict(criterion="gain_ratio"),
    "AP (tau=0.2)": dict(criterion="ap", tau=0.2),
    "AP (tau=0.05)": dict(criterion="ap", tau=0.05),
    "AP (balanced)": dict(criterion="ap", tau=0.2, class_weight="balanced"),
    "AP (tau=0.05, balanced)": dict(criterion="ap", tau=0.05, class_weight="balanced"),
    "AP (no prune)": dict(criterion="ap", tau=0.2, prune=False),
    "AP (gamma=0.02)": dict(criterion="ap", tau=0.2, gamma=0.02),
}


def diagnose_dataset(ds, n_splits=5, n_repeats=4, seed=0, methods=None):
    methods = methods or DIAG_METHODS
    X, y, ic = ds["X"], ds["y"], ds["is_cat"]
    counts = np.bincount(y)
    maj, mino = int(np.argmax(counts)), int(np.argmin(counts))
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for f, (tr, te) in enumerate(cv.split(X, y)):
        for name, kw in methods.items():
            t = CriterionTree(categorical=ic, random_state=seed, **kw).fit(X[tr], y[tr])
            pr = t.predict(X[te])
            rec = recall_score(y[te], pr, labels=[mino, maj], average=None, zero_division=0)
            rows.append(dict(dataset=ds["name"], method=name, fold=f, bacc=balanced_accuracy_score(y[te], pr),
                             acc=accuracy_score(y[te], pr), recall_minority=rec[0], recall_majority=rec[1],
                             pred_majority_share=float(np.mean(pr == maj)), leaves=t.n_leaves(), depth=t.depth()))
    return rows


def run_diagnosis(datasets, names=DEFAULT_NAMES, n_splits=5, n_repeats=4, seed=0, out_dir=None, verbose=True):
    sel = [d for d in datasets if d["name"] in names]
    if not sel:
        print("none of", names, "found among the loaded datasets")
        return pd.DataFrame()
    df = pd.DataFrame([r for d in sel for r in diagnose_dataset(d, n_splits, n_repeats, seed)])
    summ = df.groupby(["dataset", "method"])[["bacc", "recall_minority", "recall_majority", "pred_majority_share",
                                              "leaves"]].mean()
    if verbose:
        for name in df["dataset"].unique():
            d = next(x for x in sel if x["name"] == name)
            print(f"\n=== {name}  (n={len(d['y'])}, majority share={np.bincount(d['y']).max() / len(d['y']):.2f}) ===")
            print(summ.loc[name].round(3).to_string())
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "diagnosis_cv.csv"), index=False)
        summ.round(4).to_csv(os.path.join(out_dir, "diagnosis_summary.csv"))
    return summ
