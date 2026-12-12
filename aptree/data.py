"""Dataset loading: OpenML-CC18 (benchmark) and small offline demos (smoke tests)."""
import numpy as np
import pandas as pd


def _prepare(df, y, cat_ind, min_class=5):
    """DataFrame -> (X float array, y int array, is_cat mask). Categorical -> integer codes."""
    cols, is_cat = [], []
    for j, c in enumerate(df.columns):
        s = df[c]
        if cat_ind[j] or s.dtype == object or str(s.dtype) == "category" or s.dtype == bool:
            codes, _ = pd.factorize(s.astype("object"), use_na_sentinel=True)
            codes = codes.astype(float)
            codes[codes < 0] = codes.max() + 1 if codes.max() >= 0 else 0   # NaN -> own category
            cols.append(codes)
            is_cat.append(True)
        else:
            v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            v[np.isnan(v)] = np.nanmedian(v) if np.isfinite(v).any() else 0.0
            cols.append(v)
            is_cat.append(False)
    X = np.column_stack(cols)
    yi, _ = pd.factorize(pd.Series(y).astype("object"))
    keep = np.isin(yi, np.where(np.bincount(yi) >= min_class)[0])      # drop very rare classes
    X, yi = X[keep], yi[keep]
    _, yi = np.unique(yi, return_inverse=True)
    return X, yi.astype(int), np.array(is_cat, dtype=bool)


def load_openml_cc18(n_datasets=40, max_n=10000, max_features=100, max_classes=30,
                     min_n=100, verbose=True):
    """Deterministically pick `n_datasets` tasks of the OpenML-CC18 suite (needs internet).

    Filter: min_n <= #instances <= max_n, #features <= max_features, #classes <= max_classes,
    in increasing task-id order. If fewer than n_datasets pass, the size limit is relaxed to 20000.
    Returns a list of dicts {name, id, X, y, is_cat}.
    """
    import openml
    suite = openml.study.get_suite("OpenML-CC18")
    out, meta = [], []
    for tid in sorted(suite.tasks):
        try:
            task = openml.tasks.get_task(tid, download_splits=False, download_data=False,
                                         download_qualities=False, download_features_meta_data=False)
        except TypeError:
            task = openml.tasks.get_task(tid)
        ds = task.get_dataset()
        q = ds.qualities or {}
        meta.append((tid, ds, q))
    for limit in (max_n, 20000):
        cand = [(tid, ds) for tid, ds, q in meta
                if min_n <= q.get("NumberOfInstances", 0) <= limit
                and q.get("NumberOfFeatures", 1e9) - 1 <= max_features
                and 2 <= q.get("NumberOfClasses", 0) <= max_classes]
        if len(cand) >= n_datasets:
            break
    for tid, ds in cand[:n_datasets]:
        try:
            try:
                X, y, cat, names = ds.get_data(target=ds.default_target_attribute,
                                               dataset_format="dataframe")
            except TypeError:
                X, y, cat, names = ds.get_data(target=ds.default_target_attribute)
            Xa, ya, is_cat = _prepare(X, y, cat)
            out.append(dict(name=ds.name, id=ds.dataset_id, task=tid, X=Xa, y=ya, is_cat=is_cat))
            if verbose:
                print(f"[{len(out):2d}] {ds.name:28s} n={Xa.shape[0]:6d} m={Xa.shape[1]:4d} "
                      f"C={ya.max()+1:3d} cat={int(is_cat.sum())}")
        except Exception as e:                                  # keep going on a bad download
            print("skip", ds.name, repr(e))
    return out


def load_demo_datasets():
    """Offline smoke-test datasets (no internet): 4 sklearn datasets + 2 synthetic mixed ones."""
    from sklearn.datasets import (load_iris, load_wine, load_breast_cancer, load_digits)
    out = []
    for name, ld in [("iris", load_iris), ("wine", load_wine),
                     ("breast_cancer", load_breast_cancer), ("digits", load_digits)]:
        X, y = ld(return_X_y=True)
        out.append(dict(name=name, id=-1, X=X.astype(float), y=y, is_cat=np.zeros(X.shape[1], bool)))
    rng = np.random.default_rng(0)
    n = 600                                           # categorical + noisy ID-like attribute
    y = rng.integers(0, 3, n)
    a = np.where(rng.random(n) < 0.7, y, rng.integers(0, 3, n))
    b = rng.integers(0, 4, n)
    idlike = rng.integers(0, 300, n)
    num = y[:, None] * 0.8 + rng.normal(size=(n, 3))
    X = np.column_stack([a, b, idlike, num]).astype(float)
    out.append(dict(name="synthetic_mixed", id=-1, X=X, y=y,
                    is_cat=np.array([True, True, True, False, False, False])))
    return out
