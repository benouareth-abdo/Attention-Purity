# Attention Purity (AP) Decision Trees

Code for the paper *"Attention Purity: A Non-Parametric, Kernel-Smoothed Splitting Criterion for Decision Trees"*. Paper submitted to *IEEE Transactions on Knowledge and Data Engineering* 

Attention Purity scores a split attribute with a softmax-kernel estimate of label agreement. This repository contains the criterion (exact fast kernels and a class-balanced variant), a decision-tree implementation with several baseline criteria, a non-neural meta-learner for the kernel parameters, and the benchmark on OpenML-CC18.

## Installation

```bash
pip install -r requirements.txt
```

## Quick start

```python
from sklearn.datasets import load_iris
from aptree import CriterionTree

X, y = load_iris(return_X_y=True)
tree = CriterionTree("ap", tau=0.2).fit(X, y)
print((tree.predict(X) == y).mean(), tree.n_leaves())
```

Categorical columns must be integer codes `0..K-1`, flagged with the `categorical` boolean mask.

## Tests

```bash
python tests/test_propositions.py
```

## Experiments

Offline smoke run on the demo datasets:

```python
from aptree.run_all import run_all
run_all(source="demo", n_datasets=6, n_splits=3, out_dir="results_demo")
```

Full protocol (downloads 40 OpenML-CC18 datasets; slow):

```python
run_all(source="openml", n_datasets=40, n_splits=5, n_repeats=2,
        noise_repeats=2, ensembles=True, n_jobs=2, out_dir="results_full")
```

`notebooks/AP_Tree_Colab.ipynb` is a self-contained version for Google Colab. It writes its own copy of the package, so changes made in `aptree/` are not picked up by the notebook.

## Layout

| Path | Content |
|---|---|
| `aptree/kernels.py` | Numba kernels for AP and the baseline criteria |
| `aptree/tree.py` | Tree induction, pruning, AP-Forest |
| `aptree/meta.py` | Meta-features and meta-learning of (tau, p) |
| `aptree/data.py` | OpenML-CC18 loader and demo datasets |
| `aptree/experiments.py` | Protocol, statistics, LaTeX export, controlled studies |
| `aptree/diagnose.py` | Diagnosis on imbalanced datasets |
| `aptree/run_all.py` | One-call driver |
| `tests/test_propositions.py` | Numerical checks of the propositions and fast algorithms |
