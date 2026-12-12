"""Non-neural meta-learning of the AP geometry Theta = (tau, p) from dataset meta-features."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from .tree import CriterionTree

THETA_GRID = [(tau, 1.0) for tau in (0.05, 0.1, 0.3, 1.0)]       # add (tau, 2.0) for p = 2 (O(n^2))
META_FEATURE_NAMES = ["log_n", "log_m", "log_C", "class_entropy_norm", "majority_share",
                      "frac_categorical", "mean_log_card", "max_log_card",
                      "mean_nmi", "max_nmi", "stump_cv_acc"]


def _nmi(a, b):
    """Normalised mutual information between two integer vectors."""
    n = len(a)
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    joint = np.zeros((len(ua), len(ub)))
    np.add.at(joint, (ia, ib), 1.0)
    joint /= n
    pa, pb = joint.sum(1), joint.sum(0)
    nz = joint > 0
    mi = (joint[nz] * np.log(joint[nz] / np.outer(pa, pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return 0.0 if min(ha, hb) <= 0 else mi / min(ha, hb)


def meta_features(X, y, is_cat, seed=0):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n, m = X.shape
    _, yi = np.unique(y, return_inverse=True)
    C = yi.max() + 1
    p = np.bincount(yi) / n
    ent = -(p[p > 0] * np.log2(p[p > 0])).sum()
    cards = [len(np.unique(X[:, j])) for j in np.where(is_cat)[0]]
    nmis = []
    for j in range(m):
        if is_cat[j]:
            a = X[:, j].astype(int)
        else:
            qs = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 11)[1:-1]))
            a = np.searchsorted(qs, X[:, j])
        nmis.append(_nmi(a, yi))
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    stump = []
    for tr, te in skf.split(X, yi):
        d = DecisionTreeClassifier(max_depth=2, random_state=seed).fit(X[tr], yi[tr])
        stump.append((d.predict(X[te]) == yi[te]).mean())
    return np.array([np.log(n), np.log(m), np.log(max(C, 1)), ent / max(np.log2(max(C, 2)), 1e-9),
                     p.max(), float(np.mean(is_cat)),
                     np.mean(np.log(cards)) if cards else 0.0, np.max(np.log(cards)) if cards else 0.0,
                     float(np.mean(nmis)), float(np.max(nmis)), float(np.mean(stump))])


def tune_theta(X, y, is_cat, grid=THETA_GRID, cv=3, seed=0, **tree_kw):
    """Cross-validated search of (tau, p) on balanced accuracy (the evaluation metric);
    ties broken by the smaller average tree."""
    skf = StratifiedKFold(cv, shuffle=True, random_state=seed)
    rows = []
    for tau, p in grid:
        accs, leaves = [], []
        for tr, te in skf.split(X, y):
            t = CriterionTree("ap", tau=tau, p=p, categorical=is_cat, random_state=seed, **tree_kw)
            t.fit(X[tr], y[tr])
            accs.append(balanced_accuracy_score(y[te], t.predict(X[te])))
            leaves.append(t.n_leaves())
        rows.append((tau, p, float(np.mean(accs)), float(np.mean(leaves))))
    best = sorted(rows, key=lambda r: (-round(r[2], 6), r[3]))[0]
    return (best[0], best[1]), rows


class KNNMetaLearner:
    """Predict (log tau, p) as the mean over the k nearest meta-training datasets."""

    def __init__(self, k=3):
        self.k = k

    def fit(self, F, thetas):
        F = np.asarray(F, float)
        self.mu_, self.sd_ = F.mean(0), F.std(0) + 1e-9
        self.F_ = (F - self.mu_) / self.sd_
        th = np.asarray(thetas, float)
        self.logtau_, self.p_ = np.log(th[:, 0]), th[:, 1]
        return self

    def predict(self, f):
        z = (np.asarray(f, float) - self.mu_) / self.sd_
        d = np.linalg.norm(self.F_ - z, axis=1)
        nn = np.argsort(d)[:self.k]
        return float(np.exp(self.logtau_[nn].mean())), float(np.round(self.p_[nn].mean()))


def lodo_predict(F, thetas, k=3):
    """Leave-one-dataset-out predictions of Theta for every dataset."""
    F = np.asarray(F, float)
    out = []
    for i in range(len(F)):
        keep = [j for j in range(len(F)) if j != i]
        out.append(KNNMetaLearner(k).fit(F[keep], [thetas[j] for j in keep]).predict(F[i]))
    return out


def compute_theta_table(datasets, grid=THETA_GRID, cv=3, seed=0, verbose=True, class_weight=None):
    """Meta-features f(D) and cross-validated Theta*(D) for every dataset (meta-training pool)."""
    F, thetas, tables = [], [], {}
    for ds in datasets:
        F.append(meta_features(ds["X"], ds["y"], ds["is_cat"], seed))
        best, rows = tune_theta(ds["X"], ds["y"], ds["is_cat"], grid, cv, seed, class_weight=class_weight)
        thetas.append(best)
        tables[ds["name"]] = rows
        if verbose:
            print(f"  theta* {ds['name']:28s} tau={best[0]:<5} p={best[1]}", flush=True)
    return np.array(F), thetas, tables


def lodo_best_constant(tables, names):
    """Control for the meta-learner: for every dataset, the single (tau, p) of the grid with the best
    mean cross-validated balanced accuracy over all OTHER datasets (no meta-features involved)."""
    keys = [(r[0], r[1]) for r in tables[names[0]]]
    A = np.array([[r[2] for r in tables[n]] for n in names])          # datasets x grid points
    out = []
    for i in range(len(names)):
        m = np.delete(A, i, axis=0).mean(axis=0)
        out.append(keys[int(np.argmax(m))])
    return out


TSALLIS_AB = [(a, b) for b in (1.0, 2.0) for a in (0.5, 1.0, 1.5, 2.0, 2.5) if not (1.0 / b < a < 1.0)]


def compute_tsallis_table(datasets, grid=TSALLIS_AB, cv=3, seed=0, verbose=True, class_weight=None):
    """3-fold CV balanced accuracy of every permissible (alpha, beta)-Tsallis criterion on every dataset.
    Rows: (alpha, beta, bacc, leaves); the learned-across-datasets variant picks the best on OTHER datasets."""
    tables = {}
    for ds in datasets:
        X, y, ic = ds["X"], ds["y"], ds["is_cat"]
        skf = StratifiedKFold(cv, shuffle=True, random_state=seed)
        rows = []
        for a, b in grid:
            accs, lv = [], []
            for tr, te in skf.split(X, y):
                t = CriterionTree("tsallis", q=a, beta=b, categorical=ic, random_state=seed,
                                  class_weight=class_weight).fit(X[tr], y[tr])
                accs.append(balanced_accuracy_score(y[te], t.predict(X[te])))
                lv.append(t.n_leaves())
            rows.append((a, b, float(np.mean(accs)), float(np.mean(lv))))
        tables[ds["name"]] = rows
        if verbose:
            print(f"  tsallis grid {ds['name']:28s} best (alpha,beta)={max(rows, key=lambda r: r[2])[:2]}", flush=True)
    return tables
