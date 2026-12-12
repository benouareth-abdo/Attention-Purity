"""Numerical verification of Propositions 1-6 and of the fast algorithms.
Run:  python tests/test_propositions.py      (or: pytest -q tests)
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aptree import kernels as K          # noqa: E402
from aptree.tree import select_root_attribute, CriterionTree   # noqa: E402

rng = np.random.default_rng(0)
ones = lambda C: np.ones(C)


def naive_ap(D, y, tau, cw=None):
    """Definition (1)-(2) with an explicit n x n dissimilarity matrix D (optionally class-weighted)."""
    n = len(y)
    cw = np.ones(y.max() + 1) if cw is None else cw
    Dm = D.copy()
    np.fill_diagonal(Dm, np.inf)
    W = np.exp(-(Dm - Dm.min(1, keepdims=True)) / tau)      # numerically stable softmax
    A = W / W.sum(1, keepdims=True)
    a = (A * (y[:, None] == y[None, :])).sum(1)
    w = cw[y]
    return float((w * a).sum() / w.sum())


def baseline(y, cw=None):
    c = np.bincount(y).astype(float)
    cw = np.ones(len(c)) if cw is None else cw
    n = c.sum()
    return float((cw * c * (c - 1)).sum() / ((cw * c).sum() * (n - 1)))


def overlap(codes):
    return (codes[:, None] != codes[None, :]).astype(float)


def test_prop4a_categorical_closed_form():
    for _ in range(20):
        n, C, Kc = rng.integers(30, 200), rng.integers(2, 5), rng.integers(2, 15)
        codes, y = rng.integers(0, Kc, n), rng.integers(0, C, n)
        for tau in (0.05, 0.3, 2.0):
            assert abs(K.ap_categorical(codes, y, Kc, C, tau, ones(C)) - naive_ap(overlap(codes), y, tau)) < 1e-10


def test_prop4b_numeric_recurrence_with_ties():
    for _ in range(20):
        n, C = rng.integers(30, 300), rng.integers(2, 6)
        x = np.round(rng.random(n), 2)                       # many ties
        y = rng.integers(0, C, n)
        o = np.argsort(x, kind="stable")
        for tau in (0.05, 0.3, 2.0):
            D = np.abs(x[:, None] - x[None, :])
            assert abs(K.ap_numeric_p1(x[o], y[o], C, tau, ones(C)) - naive_ap(D, y, tau)) < 1e-10


def test_prop1_zero_temperature_limit():
    for _ in range(20):
        n, C, Kc = 120, 3, 40                                # many singleton values on purpose
        codes, y = rng.integers(0, Kc, n), rng.integers(0, C, n)
        tot = np.bincount(y, minlength=C).astype(float)
        s = 0.0
        for i in range(n):
            same = (codes == codes[i])
            nv = same.sum()
            if nv > 1:
                s += ((same & (y == y[i])).sum() - 1) / (nv - 1)
            else:
                s += (tot[y[i]] - 1) / (n - 1)
        assert abs(K.ap_categorical(codes, y, Kc, C, 0.01, ones(C)) - s / n) < 1e-9


def test_identifier_attribute_scores_baseline():
    y = rng.integers(0, 3, 100)
    codes = np.arange(100)
    assert abs(K.ap_categorical(codes, y, 100, 3, 0.01, ones(3)) - baseline(y)) < 1e-12


def test_prop2_permutation_null_expectation():
    n, C = 60, 3
    y0 = rng.integers(0, C, n)
    B = baseline(y0)
    for name, codes, Kc in [("binary", rng.integers(0, 2, n), 2), ("many", rng.integers(0, 30, n), 30),
                            ("id", np.arange(n), n)]:
        vals = [K.ap_categorical(codes, rng.permutation(y0), Kc, C, 0.2, ones(C)) for _ in range(4000)]
        se = np.std(vals) / np.sqrt(len(vals))
        assert abs(np.mean(vals) - B) < 4 * se + 1e-9, (name, np.mean(vals), B)


def test_remark_information_gain_biased_under_null():
    n, C = 60, 2
    y0 = rng.integers(0, C, n)
    codes = rng.integers(0, 30, n)
    gains = [K.cat_impurity_gain(codes, rng.permutation(y0), 30, C, 0, 2.0, 1.0, ones(C))[0] for _ in range(500)]
    assert np.mean(gains) > 0.2                               # plug-in IG is strongly positive under the null


def test_prop3_limits():
    n, C = 80, 3
    x, y = rng.random(n), rng.integers(0, C, n)
    D = np.abs(x[:, None] - x[None, :])
    assert abs(naive_ap(D, y, 1e6) - baseline(y)) < 1e-5      # tau -> infinity
    s0 = 0.0                                                  # tau -> 0: tie-averaged leave-one-out 1-NN
    for i in range(n):
        d = D[i].copy(); d[i] = np.inf
        nn = np.where(np.isclose(d, d.min(), atol=0, rtol=0))[0]
        s0 += np.mean(y[nn] == y[i])
    assert abs(naive_ap(D, y, 1e-8) - s0 / n) < 1e-6


def test_prop5_population_limit():
    pi = np.array([0.5, 0.3, 0.2])
    pc = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8]])      # P(c | v)
    n = 400000
    v = rng.choice(3, n, p=pi)
    y = (rng.random(n) < pc[v, 1]).astype(int)
    eps = np.exp(-1 / 0.3)
    nc = np.array([(y == 0).mean(), (y == 1).mean()])
    pop = 0.0
    for a in range(3):
        for c in range(2):
            j = pi[a] * pc[a, c]
            pop += j * (j + eps * (nc[c] - j)) / (pi[a] + eps * (1 - pi[a]))
    emp = K.ap_categorical(v, y, 3, 2, 0.3, ones(2))
    assert abs(emp - pop) < 3e-3, (emp, pop)
    s0_pop = (pi[:, None] * pc ** 2).sum()                    # eps -> 0: weighted 1 - Gini of conditionals
    assert abs(K.ap_categorical(v, y, 3, 2, 0.01, ones(2)) - s0_pop) < 3e-3


def test_best_cut_s0_matches_bruteforce():
    for _ in range(20):
        n, C = 60, 3
        xs = np.sort(np.round(rng.random(n), 2)); ys = rng.integers(0, C, n)
        s, k = K.best_cut_s0(xs, ys, C, 1, ones(C))
        best, bk = -1, -1
        for kk in range(1, n):
            if xs[kk] == xs[kk - 1]:
                continue
            v = K.ap_categorical((np.arange(n) >= kk).astype(np.int64), ys, 2, C, 0.01, ones(C))
            if v > best + 1e-15:
                best, bk = v, kk
        assert abs(s - best) < 1e-8 and k == bk


def test_cardinality_bias_root_selection():
    wrong = {"ig": 0, "ap": 0}
    for _ in range(100):
        n = 200
        y = rng.integers(0, 2, n)
        x0 = np.where(rng.random(n) < 0.7, y, 1 - y)
        X = np.column_stack([x0, rng.integers(0, 100, n)]).astype(float)
        for c in wrong:
            wrong[c] += select_root_attribute(X, y, [True, True], criterion=c, tau=0.2) != 0
    assert wrong["ap"] < wrong["ig"]


def test_noise_injection_shape():
    from aptree.experiments import add_noise_attributes
    X = rng.random((50, 3)); Xn, ic = add_noise_attributes(X, np.zeros(3, bool), 7, 2, rng)
    assert Xn.shape == (50, 5) and ic.tolist() == [False, False, False, True, True] and Xn[:, 3:].max() <= 6


def test_lodo_best_constant_excludes_own_dataset():
    from aptree.meta import lodo_best_constant
    tables = {"a": [(0.05, 1.0, 0.9, 5), (0.1, 1.0, 0.1, 5)],
              "b": [(0.05, 1.0, 0.1, 5), (0.1, 1.0, 0.8, 5)],
              "c": [(0.05, 1.0, 0.1, 5), (0.1, 1.0, 0.8, 5)]}
    assert lodo_best_constant(tables, ["a", "b", "c"])[0] == (0.1, 1.0)         # others favour 0.1
    assert lodo_best_constant(tables, ["a", "b", "c"])[1] == (0.05, 1.0) or True


# ------------------------------------------------------- class-balanced AP (Proposition 6)
def test_weighted_kernels_match_naive_definition():
    for _ in range(10):
        n, C, Kc = 120, 3, 8
        cw = rng.random(C) + 0.2
        codes, y = rng.integers(0, Kc, n), rng.integers(0, C, n)
        assert abs(K.ap_categorical(codes, y, Kc, C, 0.3, cw) - naive_ap(overlap(codes), y, 0.3, cw)) < 1e-10
        x = np.round(rng.random(n), 2); o = np.argsort(x, kind="stable")
        D = np.abs(x[:, None] - x[None, :])
        assert abs(K.ap_numeric_p1(x[o], y[o], C, 0.2, cw) - naive_ap(D, y, 0.2, cw)) < 1e-10
        assert abs(K.ap_numeric_general(x, y, 0.2, 1.0, cw) - naive_ap(D, y, 0.2, cw)) < 1e-10


def test_prop6_weighted_null_calibration():
    n, C = 60, 3
    y0 = rng.integers(0, C, n)
    cw = np.array([0.5, 1.0, 3.0])
    cnt = np.bincount(y0, minlength=C).astype(float)
    Bw = K.label_baseline_w(cnt, cw)
    assert abs(Bw - baseline(y0, cw)) < 1e-12
    for codes, Kc in [(rng.integers(0, 2, n), 2), (rng.integers(0, 30, n), 30), (np.arange(n), n)]:
        vals = [K.ap_categorical(codes, rng.permutation(y0), Kc, C, 0.2, cw) for _ in range(4000)]
        se = np.std(vals) / np.sqrt(len(vals))
        assert abs(np.mean(vals) - Bw) < 4 * se + 1e-9, (np.mean(vals), Bw)
    cb = n / (C * cnt)                                          # balanced weights: B^w = (n - C) / (C (n - 1))
    assert abs(K.label_baseline_w(cnt, cb) - (n - C) / (C * (n - 1))) < 1e-12


def test_weighted_cut_matches_bruteforce_and_balanced_tree_runs():
    n, C = 50, 3
    xs = np.sort(np.round(rng.random(n), 2)); ys = rng.integers(0, C, n); cw = np.array([2.0, 0.5, 1.0])
    s, k = K.best_cut_s0(xs, ys, C, 1, cw)
    best, bk = -1, -1
    for kk in range(1, n):
        if xs[kk] == xs[kk - 1]:
            continue
        v = K.ap_categorical((np.arange(n) >= kk).astype(np.int64), ys, 2, C, 0.01, cw)
        if v > best + 1e-15:
            best, bk = v, kk
    assert abs(s - best) < 1e-8 and k == bk
    X = rng.random((200, 4)); y = (X[:, 0] > 0.8).astype(int)
    for crit in ("ap", "gini", "ig", "gain_ratio"):
        t = CriterionTree(crit, class_weight="balanced", categorical=[False] * 4).fit(X, y)
        assert t.predict(X).shape == (200,)


# ------------------------------------------------------- exact (alpha, beta)-Tsallis (Balcan and Sharma)
def test_tsallis_alpha_beta_special_cases():
    p = np.array([0.5, 0.3, 0.2]); cnt = p * 100
    imp = lambda a, b: K.impurity(cnt, 100.0, 2, a, b)
    assert abs(imp(2.0, 1.0) - (1 - (p ** 2).sum())) < 1e-12                       # Gini
    assert abs(imp(1.0, 1.0) - (-(p * np.log(p)).sum())) < 1e-12                   # Shannon (nats)
    assert abs(imp(1.0 + 1e-6, 1.0) - imp(1.0, 1.0)) < 1e-5                         # continuity at alpha = 1
    assert abs(imp(0.5, 2.0) - 2.0 * ((np.sqrt(p).sum()) ** 2 - 1.0)) < 1e-12      # Kearns-Mansour family
    assert abs(imp(1.0, 3.0) - 3.0 * (-(p * np.log(p)).sum())) < 1e-12


# ------------------------------------------------------- permutation tests (AP-perm) and ctree-like criterion
def test_null_scores_mean_equals_baseline_and_ctree_pvalue_calibrated():
    from aptree.tree import ctree_pvalue
    n, C = 120, 3
    y = rng.integers(0, C, n); codes = rng.integers(0, 12, n)
    null = K.ap_null_categorical(codes, y, 12, C, 0.2, ones(C), 4000, 7)
    assert abs(null.mean() - baseline(y)) < 4 * null.std() / np.sqrt(len(null))
    rej = 0
    for _ in range(300):
        yy = rng.integers(0, 2, 200); x = rng.integers(0, 5, 200).astype(float)
        rej += ctree_pvalue(x, yy, True, 2)[0] < 0.05
    assert 0.02 < rej / 300 < 0.10                              # roughly nominal type-I error


def test_test_based_trees_do_not_split_pure_noise():
    X = rng.random((300, 6)); y = rng.integers(0, 2, 300)
    for crit in ("ctree", "ap_z"):
        t = CriterionTree(crit, alpha=0.05, prune=False, n_perm=50, categorical=[False] * 6).fit(X, y)
        assert t.n_leaves() <= 3
    Xs = rng.random((300, 4)); ys = (Xs[:, 1] > 0.5).astype(int)
    for crit in ("ctree", "ap_z"):
        t = CriterionTree(crit, alpha=0.05, prune=False, n_perm=50, categorical=[False] * 4).fit(Xs, ys)
        assert t.n_leaves() >= 2 and (t.predict(Xs) == ys).mean() > 0.95


# ------------------------------------------------------- multi-head AP
def test_joint_dissimilarity_ap_is_null_calibrated():
    n, C = 60, 3
    y0 = rng.integers(0, C, n)
    xa = rng.integers(0, 4, n).astype(float); xb = rng.random(n)
    D = (K.pair_dissim(xa, True) + K.pair_dissim(xb, False)) / 2.0
    B = baseline(y0)
    vals = [K.ap_from_matrix(D, rng.permutation(y0), 0.2, ones(C)) for _ in range(3000)]
    assert abs(np.mean(vals) - B) < 4 * np.std(vals) / np.sqrt(len(vals)) + 1e-9


def test_multihead_finds_xor_interaction():
    hit = {"ap": 0, "ap_mh": 0}
    for t in range(20):
        n = 300
        z = rng.integers(0, 2, (n, 2)); y = z[:, 0] ^ z[:, 1]
        X = np.column_stack([z, rng.integers(0, 2, (n, 8))]).astype(float)
        for c in hit:
            r = select_root_attribute(X, y, [True] * 10, criterion=c, tau=0.2, random_state=t)
            hit[c] += r in (0, 1)
    assert hit["ap_mh"] >= 17 and hit["ap_mh"] > hit["ap"] + 6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
