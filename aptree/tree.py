"""Decision-tree induction with pluggable split criteria.

Criteria: 'ap' (Attention Purity), 'ig' (ID3), 'gain_ratio' (C4.5-style),
'gini' (CART), 'tsallis' (Tsallis entropy of order q), 'relieff' (ReliefF-based attribute choice).
All criteria share the same growing, stopping and pruning code, so only the criterion differs.
Numeric attributes -> binary threshold; categorical attributes -> one branch per value.
"""
import numpy as np
from scipy import stats as _st
from sklearn.base import BaseEstimator, ClassifierMixin
from . import kernels as K

CRITERIA = ("ap", "ap_mh", "ap_z", "ctree", "ctree_perm", "ig", "gain_ratio", "gini", "tsallis", "relieff")
_KIND = {"ig": 0, "gain_ratio": 0, "gini": 1, "tsallis": 2, "relieff": 1}
TAU_MIN = 0.01  # numerical safety for exp(-1/tau) in the O(n) recurrences


class _Node:
    __slots__ = ("kind", "feat", "thr", "children", "pred", "counts")

    def __init__(self, counts, cw):
        self.kind = 0            # 0 leaf, 1 numeric split, 2 categorical split
        self.feat = -1
        self.thr = 0.0
        self.children = None     # [left, right] or {code: child}
        self.counts = counts
        self.pred = int(np.argmax(counts * cw))     # class-weighted majority


# --------------------------------------------------------------------------
def ctree_pvalue(x, y, is_cat, C):
    """Asymptotic permutation-type p-value of the independence between one attribute and the class
    (conditional-inference style): Pearson chi-square for a categorical attribute, Kruskal-Wallis H (rank
    transformation of a numeric attribute) otherwise. Returns (p, statistic)."""
    n = len(y)
    if is_cat:
        codes = x.astype(np.int64)
        _, ci = np.unique(codes, return_inverse=True)
        Kp = ci.max() + 1
        tab = np.bincount(ci * C + y, minlength=Kp * C).reshape(Kp, C).astype(float)
        tab = tab[:, tab.sum(0) > 0]
        Cp = tab.shape[1]
        if Kp < 2 or Cp < 2:
            return 1.0, 0.0
        exp = np.outer(tab.sum(1), tab.sum(0)) / n
        stat = float(((tab - exp) ** 2 / exp).sum())
        return float(_st.chi2.sf(stat, (Kp - 1) * (Cp - 1))), stat
    ranks = _st.rankdata(x)
    cnt = np.bincount(y, minlength=C).astype(float)
    present = cnt > 0
    Cp = int(present.sum())
    if Cp < 2 or x.min() == x.max():
        return 1.0, 0.0
    rsum = np.bincount(y, weights=ranks, minlength=C)
    h = 12.0 / (n * (n + 1.0)) * float((rsum[present] ** 2 / cnt[present]).sum()) - 3.0 * (n + 1.0)
    _, tc = np.unique(x, return_counts=True)
    corr = 1.0 - float((tc ** 3 - tc).sum()) / (n ** 3 - n)
    h = h / corr if corr > 0 else 0.0
    return float(_st.chi2.sf(h, Cp - 1)), float(h)


def relieff_weights(X, y, is_cat, C, k=5, n_ref=100, rng=None):
    """Simplified ReliefF attribute weights (k nearest hits / misses, Manhattan distance)."""
    rng = rng or np.random.default_rng(0)
    n, m = X.shape
    rng_attr = np.ptp(X, axis=0)
    rng_attr[rng_attr == 0] = 1.0
    prior = np.bincount(y, minlength=C) / n
    ref = rng.choice(n, size=min(n_ref, n), replace=False)
    w = np.zeros(m)
    for r in ref:
        diff = np.abs(X - X[r]) / rng_attr
        diff[:, is_cat] = (X[:, is_cat] != X[r][is_cat]).astype(float)
        dist = diff.sum(axis=1)
        dist[r] = np.inf
        for c in range(C):
            idx = np.where(y == c)[0]
            idx = idx[idx != r]
            if idx.size == 0:
                continue
            kk = min(k, idx.size)
            near = idx[np.argpartition(dist[idx], kk - 1)[:kk]]
            mean_diff = diff[near].mean(axis=0)
            if c == y[r]:
                w -= mean_diff / len(ref)
            else:
                w += (prior[c] / max(1e-12, 1.0 - prior[y[r]])) * mean_diff / len(ref)
    return w


class CriterionTree(BaseEstimator, ClassifierMixin):
    """Greedy decision tree; see module docstring.

    Parameters
    ----------
    criterion : one of CRITERIA
    tau, p, gamma : AP temperature, dissimilarity exponent, stopping threshold on the gain
    q, beta : (alpha, beta) of the (alpha, beta)-Tsallis criterion (criterion='tsallis'; Balcan and Sharma 2024).
        beta = 1 is the usual Tsallis entropy; (2, 1) is Gini; (0.5, 2) is Kearns-Mansour.
    alpha, z_stop, n_perm : stopping/selection by tests. criterion='ctree': Bonferroni-adjusted p-value of the best
        attribute must be <= alpha (default 0.05). criterion='ap_z': attribute score is the z-score of AP under
        n_perm label permutations; split only if the best z exceeds z_stop (or, if alpha is set, the
        Bonferroni-corrected normal quantile).
    heads, mh_sub : criterion='ap_mh' (multi-head AP). Each head scores a candidate attribute together with k random
        partner attributes (k taken from `heads`; k = 0 is plain AP) on the joint dissimilarity (mean of the
        per-attribute dissimilarities); the attribute score is the best head score minus the baseline.
        Pairwise computations use at most `mh_sub` samples of the node.
    gr_filter : if False, gain ratio is maximised over all attributes with positive gain (no C4.5 average-gain filter).
    class_weight : None, or 'balanced' (class weights n / (C n_c) in the split criterion, the leaf
        prediction and the pruning error; for AP this is the class-balanced Attention Purity).
    select_temperature : if > 0 and criterion == 'ap', sample the attribute with
        probability proportional to exp(G / T) among attributes with G > gamma (AP-Forest).
    anneal : multiply tau by this factor at each level (kappa in the paper).
    prune : reduced-error pruning on a held-out fraction of the training data.
    categorical : boolean mask of categorical columns (codes 0..K-1 stored as floats).
    """

    def __init__(self, criterion="ap", tau=0.2, p=1.0, gamma=0.0, q=2.0, beta=1.0,
                 class_weight=None, gr_filter=True, alpha=None, z_stop=0.0, n_perm=100,
                 heads=(0, 1, 1, 2, 2, 3), mh_sub=250,
                 select_temperature=0.0, anneal=1.0, max_depth=40,
                 min_samples_leaf=1, min_samples_split=2, prune=True,
                 val_fraction=0.2, max_pairwise=1000, relieff_k=5, relieff_ref=100,
                 categorical=None, random_state=0):
        self.criterion = criterion
        self.tau = tau
        self.p = p
        self.gamma = gamma
        self.q = q
        self.beta = beta
        self.class_weight = class_weight
        self.gr_filter = gr_filter
        self.alpha = alpha
        self.z_stop = z_stop
        self.n_perm = n_perm
        self.heads = heads
        self.mh_sub = mh_sub
        self.select_temperature = select_temperature
        self.anneal = anneal
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.prune = prune
        self.val_fraction = val_fraction
        self.max_pairwise = max_pairwise
        self.relieff_k = relieff_k
        self.relieff_ref = relieff_ref
        self.categorical = categorical
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        assert self.criterion in CRITERIA, self.criterion
        X = np.asarray(X, dtype=np.float64)
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        yi = yi.astype(np.int64)
        self.n_classes_ = len(self.classes_)
        cnt = np.bincount(yi, minlength=self.n_classes_).astype(np.float64)
        self.cw_ = (len(yi) / (self.n_classes_ * np.maximum(cnt, 1.0))
                    if self.class_weight == "balanced" else np.ones(self.n_classes_))
        m = X.shape[1]
        self.is_cat_ = (np.zeros(m, dtype=bool) if self.categorical is None
                        else np.asarray(self.categorical, dtype=bool))
        self.card_ = np.zeros(m, dtype=np.int64)
        for j in np.where(self.is_cat_)[0]:
            self.card_[j] = int(X[:, j].max()) + 1
        self.rng_ = np.random.default_rng(self.random_state)
        n = len(yi)
        idx_all = np.arange(n)
        idx_tr, idx_val = idx_all, np.array([], dtype=np.int64)
        if self.prune and n >= 40:
            perm = self.rng_.permutation(n)
            n_val = int(round(self.val_fraction * n))
            idx_val, idx_tr = perm[:n_val], perm[n_val:]
        self._X, self._y = X, yi
        tau0 = max(float(self.tau), TAU_MIN)
        self.root_ = self._grow(idx_tr, 0, tau0)
        if self.prune and idx_val.size > 0:
            self._prune(self.root_, X, yi, idx_val)
        del self._X, self._y
        return self

    def _grow(self, idx, depth, tau):
        y = self._y[idx]
        counts = np.bincount(y, minlength=self.n_classes_).astype(np.float64)
        node = _Node(counts, self.cw_)
        n = idx.size
        if (counts.max() == n or n < self.min_samples_split or n < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        split = self._best_split(self._X[idx], y, counts, tau)
        if split is None:
            return node
        feat, thr = split
        Xj = self._X[idx, feat]
        child_tau = tau * self.anneal
        if self.is_cat_[feat]:
            codes = Xj.astype(np.int64)
            node.kind, node.feat, node.children = 2, feat, {}
            for code in np.unique(codes):
                node.children[int(code)] = self._grow(idx[codes == code], depth + 1, child_tau)
        else:
            mask = Xj <= thr
            node.kind, node.feat, node.thr = 1, feat, thr
            node.children = [self._grow(idx[mask], depth + 1, child_tau),
                             self._grow(idx[~mask], depth + 1, child_tau)]
        return node

    # --------------------------------------------------------- split search
    def _best_split(self, Xn, yn, counts, tau):
        n, m = Xn.shape
        C = self.n_classes_
        crit = self.criterion
        kind = _KIND.get(crit, 1)
        ml = float(self.min_samples_leaf)
        cw = self.cw_
        beta = float(self.beta)
        is_ap = crit in ("ap", "ap_z")
        B = K.label_baseline_w(counts, cw) if is_ap else 0.0
        seed = int(self.rng_.integers(1 << 30)) if crit in ("ap_z", "ctree_perm") else 0     # do not disturb other criteria's RNG stream
        rel_w = None
        if crit == "relieff":
            sub = np.arange(n)
            if n > 2000:
                sub = self.rng_.choice(n, 2000, replace=False)
            rel_w = relieff_weights(Xn[sub], yn[sub], self.is_cat_, C, self.relieff_k,
                                    self.relieff_ref, self.rng_)
        cands = []  # (score, ratio, gain, feat, thr)
        if crit == "ap_mh":
            return self._best_split_mh(Xn, yn, counts, tau, B)
        for j in range(m):
            xj = Xn[:, j]
            if self.is_cat_[j]:
                codes = xj.astype(np.int64)
                if codes.min() == codes.max():
                    continue
                Kj = self.card_[j]
                if crit in ("ctree", "ctree_perm"):
                    pv, _ = ctree_pvalue(xj, yn, True, C)
                    cands.append((pv, 0.0, 0.0, j, None))
                elif is_ap:
                    sv = K.ap_categorical(codes, yn, Kj, C, tau, cw)
                    if crit == "ap_z":
                        nl_ = K.ap_null_categorical(codes, yn, Kj, C, tau, cw, int(self.n_perm), seed + j)
                        g = (sv - nl_.mean()) / max(nl_.std(), 1e-12) if abs(sv - nl_.mean()) > 1e-12 else 0.0
                    else:
                        g = sv - B
                    cands.append((g, 0.0, g, j, None))
                else:
                    gain, si = K.cat_impurity_gain(codes, yn, Kj, C, kind, float(self.q), beta, cw)
                    ratio = gain / si if si > 1e-12 else 0.0
                    sc = rel_w[j] if crit == "relieff" else (ratio if crit == "gain_ratio" else gain)
                    cands.append((sc, ratio, gain, j, None))
            else:
                order = np.argsort(xj, kind="stable")
                xs, ys = xj[order], yn[order]
                if xs[0] == xs[-1]:
                    continue
                if crit in ("ctree", "ctree_perm"):
                    pv, _ = ctree_pvalue(xj, yn, False, C)
                    cands.append((pv, 0.0, 0.0, j, None))
                elif is_ap:
                    xn = (xs - xs[0]) / (xs[-1] - xs[0])
                    if self.p == 1.0:
                        s = K.ap_numeric_p1(xn, ys, C, tau, cw)
                    else:
                        if n > self.max_pairwise:
                            sel = self.rng_.choice(n, self.max_pairwise, replace=False)
                            s = K.ap_numeric_general(xn[sel], ys[sel], tau, float(self.p), cw)
                        else:
                            s = K.ap_numeric_general(xn, ys, tau, float(self.p), cw)
                    sc_, k = K.best_cut_s0(xs, ys, C, ml, cw)
                    if k < 0:
                        continue
                    if crit == "ap_z":
                        assert self.p == 1.0, "ap_z supports p = 1 only"
                        nl_ = K.ap_null_numeric(xn, ys, C, tau, cw, int(self.n_perm), seed + j)
                        g = (s - nl_.mean()) / max(nl_.std(), 1e-12) if abs(s - nl_.mean()) > 1e-12 else 0.0
                    else:
                        g = s - B
                    cands.append((g, 0.0, g, j, self._mid(xs, k)))
                else:
                    gain, k, si = K.best_cut_impurity(xs, ys, C, kind, float(self.q), beta, ml, cw)
                    if k < 0:
                        continue
                    ratio = gain / si if si > 1e-12 else 0.0
                    sc = rel_w[j] if crit == "relieff" else (ratio if crit == "gain_ratio" else gain)
                    cands.append((sc, ratio, gain, j, self._mid(xs, k)))
        if not cands:
            return None
        if crit in ("ctree", "ctree_perm"):
            alpha = 0.05 if self.alpha is None else self.alpha
            c = min(cands, key=lambda t: t[0])
            if crit == "ctree":
                if min(1.0, c[0] * len(cands)) > alpha:       # Bonferroni across attributes, asymptotic p
                    return None
            else:                                              # same statistic, permutation p-value of the winner
                j0, m_eff = c[3], len(cands)
                R2 = int(np.ceil(2.0 * m_eff / alpha))
                if self.is_cat_[j0]:
                    _, ci = np.unique(Xn[:, j0].astype(np.int64), return_inverse=True)
                    ci = ci.astype(np.int64)
                    Kp = int(ci.max()) + 1
                    t_obs = K.chi2_stat_cat(ci, yn, Kp, C)
                    nl_ = K.chi2_null_cat(ci, yn, Kp, C, R2, seed + 104729)
                else:
                    rk = _st.rankdata(Xn[:, j0])
                    t_obs = K.kw_stat(rk, yn, C)
                    nl_ = K.kw_null(rk, yn, C, R2, seed + 104729)
                pval = (1.0 + float((nl_ >= t_obs - 1e-12).sum())) / (R2 + 1.0)
                if min(1.0, m_eff * pval) > alpha:
                    return None
            j = c[3]
            if self.is_cat_[j]:
                return j, None
            xj = Xn[:, j]
            order = np.argsort(xj, kind="stable")
            _, k = K.best_cut_chi2(xj[order], yn[order], C, ml)
            return None if k < 0 else (j, self._mid(xj[order], k))
        if crit == "ap_z":
            c = max(cands, key=lambda t: t[0])
            if self.alpha is None:                               # z-score rule
                return (c[3], c[4]) if c[0] > self.z_stop else None
            # permutation test of the winning attribute, Bonferroni over the tested attributes: with
            # R = 2 m / alpha permutations the smallest attainable p-value is alpha / (2 m)
            j, m_eff = c[3], len(cands)
            R2 = int(np.ceil(2.0 * m_eff / self.alpha))
            if self.is_cat_[j]:
                codes = Xn[:, j].astype(np.int64)
                s_obs = K.ap_categorical(codes, yn, self.card_[j], C, tau, cw)
                nl_ = K.ap_null_categorical(codes, yn, self.card_[j], C, tau, cw, R2, seed + 7919)
            else:
                o = np.argsort(Xn[:, j], kind="stable")
                xs_, ys_ = Xn[o, j], yn[o]
                xn_ = (xs_ - xs_[0]) / (xs_[-1] - xs_[0])
                s_obs = K.ap_numeric_p1(xn_, ys_, C, tau, cw)
                nl_ = K.ap_null_numeric(xn_, ys_, C, tau, cw, R2, seed + 7919)
            pval = (1.0 + float((nl_ >= s_obs).sum())) / (R2 + 1.0)
            return (c[3], c[4]) if min(1.0, m_eff * pval) <= self.alpha else None
        if crit == "ap":
            good = [c for c in cands if c[0] > self.gamma]
            if not good:
                return None
            if self.select_temperature > 0:
                g = np.array([c[0] for c in good])
                pr = np.exp((g - g.max()) / self.select_temperature)
                pr /= pr.sum()
                c = good[int(self.rng_.choice(len(good), p=pr))]
            else:
                c = max(good, key=lambda t: t[0])
            return c[3], c[4]
        if crit == "gain_ratio":                       # C4.5: average-gain filter
            avg = np.mean([c[2] for c in cands]) if self.gr_filter else 0.0
            pool = [c for c in cands if c[2] >= avg - 1e-12 and c[2] > 1e-12]
            if not pool:
                return None
            c = max(pool, key=lambda t: t[1])
            return c[3], c[4]
        pool = [c for c in cands if c[2] > 1e-12]       # must actually reduce impurity
        if not pool:
            return None
        c = max(pool, key=lambda t: t[0])
        return c[3], c[4]

    def _best_split_mh(self, Xn, yn, counts, tau, B):
        """Multi-head AP: attribute score = max over heads of (joint-dissimilarity AP) - baseline."""
        n, m = Xn.shape
        C = self.n_classes_
        cw = self.cw_
        ml = float(self.min_samples_leaf)
        sel = np.arange(n) if n <= self.mh_sub else self.rng_.choice(n, self.mh_sub, replace=False)
        Xs, ys = Xn[sel], yn[sel]
        Bs = K.label_baseline_w(np.bincount(ys, minlength=C).astype(np.float64), cw) if len(np.unique(ys)) > 1 else B
        live = [j for j in range(m) if Xn[:, j].min() != Xn[:, j].max()]
        if not live:
            return None
        Dm = {j: K.pair_dissim(np.ascontiguousarray(Xs[:, j]), bool(self.is_cat_[j])) for j in live}
        cands = []
        for j in live:
            others = [b for b in live if b != j]
            best = -1e18
            for k in self.heads:
                k = min(int(k), len(others))
                part = list(self.rng_.choice(others, size=k, replace=False)) if k > 0 else []
                D = Dm[j] if k == 0 else (Dm[j] + sum(Dm[b] for b in part)) / (1.0 + k)
                sc = K.ap_from_matrix(D, ys, tau, cw) - Bs
                best = max(best, sc)
            xj = Xn[:, j]
            if self.is_cat_[j]:
                cands.append((best, 0.0, best, j, None))
            else:
                order = np.argsort(xj, kind="stable")
                xs, ysf = xj[order], yn[order]
                _, kcut = K.best_cut_s0(xs, ysf, C, ml, cw)
                if kcut < 0:
                    continue
                cands.append((best, 0.0, best, j, self._mid(xs, kcut)))
        good = [c for c in cands if c[0] > self.gamma]
        if not good:
            return None
        c = max(good, key=lambda t: t[0])
        return c[3], c[4]

    @staticmethod
    def _mid(xs, k):
        t = 0.5 * (xs[k - 1] + xs[k])
        return xs[k - 1] if t >= xs[k] else t

    # -------------------------------------------------------------- pruning
    def _route(self, node, X, idx):
        if node.kind == 1:
            mask = X[idx, node.feat] <= node.thr
            return [(node.children[0], idx[mask]), (node.children[1], idx[~mask])], np.array([], dtype=np.int64)
        codes = X[idx, node.feat].astype(np.int64)
        parts, seen = [], np.zeros(idx.size, dtype=bool)
        for code, child in node.children.items():
            sel = codes == code
            seen |= sel
            parts.append((child, idx[sel]))
        return parts, idx[~seen]

    def _werr(self, y, idx, pred):
        yy = y[idx]
        return float(self.cw_[yy][yy != pred].sum())

    def _prune(self, node, X, y, idx):
        if node.kind == 0:
            return self._werr(y, idx, node.pred)
        parts, unseen = self._route(node, X, idx)
        err_sub = sum(self._prune(ch, X, y, ii) for ch, ii in parts)
        err_sub += self._werr(y, unseen, node.pred)
        err_leaf = self._werr(y, idx, node.pred)
        if err_leaf <= err_sub:
            node.kind, node.children = 0, None
            return err_leaf
        return err_sub

    # ------------------------------------------------------------- predict
    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(X.shape[0], dtype=np.int64)
        self._predict(self.root_, np.arange(X.shape[0]), X, out)
        return self.classes_[out]

    def _predict(self, node, idx, X, out):
        if idx.size == 0:
            return
        if node.kind == 0:
            out[idx] = node.pred
            return
        parts, unseen = self._route(node, X, idx)
        for ch, ii in parts:
            self._predict(ch, ii, X, out)
        if unseen.size:
            out[unseen] = node.pred

    # ---------------------------------------------------------------- stats
    def n_leaves(self):
        def rec(nd):
            if nd.kind == 0:
                return 1
            ch = nd.children if nd.kind == 1 else list(nd.children.values())
            return sum(rec(c) for c in ch)
        return rec(self.root_)

    def depth(self):
        def rec(nd):
            if nd.kind == 0:
                return 0
            ch = nd.children if nd.kind == 1 else list(nd.children.values())
            return 1 + max(rec(c) for c in ch)
        return rec(self.root_)


class APForest(BaseEstimator, ClassifierMixin):
    """Bagged AP trees with attention-sampled attribute selection (Section VII)."""

    def __init__(self, n_estimators=100, tau=0.2, p=1.0, select_temperature=0.02,
                 max_depth=40, categorical=None, random_state=0):
        self.n_estimators = n_estimators
        self.tau = tau
        self.p = p
        self.select_temperature = select_temperature
        self.max_depth = max_depth
        self.categorical = categorical
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for b in range(self.n_estimators):
            boot = rng.integers(0, len(y), len(y))
            t = CriterionTree("ap", tau=self.tau, p=self.p,
                              select_temperature=self.select_temperature,
                              max_depth=self.max_depth, prune=False,
                              categorical=self.categorical,
                              random_state=int(rng.integers(1 << 30)))
            self.trees_.append(t.fit(X[boot], y[boot]))
        return self

    def predict(self, X):
        votes = np.zeros((len(X), len(self.classes_)))
        for t in self.trees_:
            pr = t.predict(X)
            votes[np.arange(len(X)), np.searchsorted(self.classes_, pr)] += 1
        return self.classes_[votes.argmax(axis=1)]


def select_root_attribute(X, y, categorical, criterion="ap", **kw):
    """Attribute index chosen at the root by `criterion` (used by the cardinality-bias study)."""
    X = np.asarray(X, dtype=np.float64)
    t = CriterionTree(criterion=criterion, categorical=categorical, prune=False, **kw)
    t.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
    yi = yi.astype(np.int64)
    t.n_classes_ = len(t.classes_)
    t.cw_ = np.ones(t.n_classes_)
    t.is_cat_ = np.asarray(categorical, dtype=bool)
    t.card_ = np.zeros(X.shape[1], dtype=np.int64)
    for j in np.where(t.is_cat_)[0]:
        t.card_[j] = int(X[:, j].max()) + 1
    t.rng_ = np.random.default_rng(t.random_state)
    counts = np.bincount(yi, minlength=t.n_classes_).astype(np.float64)
    res = t._best_split(X, yi, counts, max(float(t.tau), TAU_MIN))
    return None if res is None else res[0]
