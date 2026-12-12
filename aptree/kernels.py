"""Numba kernels for Attention Purity (AP) and the baseline split criteria.

All functions work on one node and one attribute at a time.
Class labels are integers 0..C-1; numeric attributes passed to the AP kernels
are already scaled to [0, 1] inside the node (divide by the node range r_a).
"""
import numpy as np
from numba import njit

LOG2 = np.log(2.0)


# --------------------------------------------------------------------------
# Attention Purity.  `cw` = per-class weights (all ones = plain AP; 1/n_c = class-balanced AP)
# --------------------------------------------------------------------------
@njit(cache=True)
def label_baseline_w(counts, cw):
    """B^w = (1/W) sum_c cw_c n_c (n_c - 1)/(n - 1),  W = sum_c cw_c n_c  (= B when cw = 1)."""
    n = 0.0
    W = 0.0
    s = 0.0
    for c in range(counts.shape[0]):
        n += counts[c]
        W += cw[c] * counts[c]
        s += cw[c] * counts[c] * (counts[c] - 1.0)
    return s / (W * (n - 1.0))


@njit(cache=True)
def label_baseline(counts):
    """B = sum_c n_c (n_c - 1) / (n (n - 1))  (label-agreement baseline)."""
    n = 0.0
    s = 0.0
    for c in range(counts.shape[0]):
        n += counts[c]
        s += counts[c] * (counts[c] - 1.0)
    return s / (n * (n - 1.0))


@njit(cache=True)
def ap_categorical(codes, y, K, C, tau, cw):
    """Exact AP for a categorical attribute with overlap distance, O(n).

    S = (1/n) sum_{v,c} n_vc [(n_vc-1) + eps (n_c-n_vc)] / [(n_v-1) + eps (n-n_v)],
    eps = exp(-1/tau)   (Proposition 4a).
    """
    n = codes.shape[0]
    nvc = np.zeros((K, C))
    for i in range(n):
        nvc[codes[i], y[i]] += 1.0
    nv = np.zeros(K)
    nc = np.zeros(C)
    for v in range(K):
        for c in range(C):
            nv[v] += nvc[v, c]
            nc[c] += nvc[v, c]
    eps = np.exp(-1.0 / tau)
    s = 0.0
    W = 0.0
    for c in range(C):
        W += cw[c] * nc[c]
    for v in range(K):
        if nv[v] == 0.0:
            continue
        den = (nv[v] - 1.0) + eps * (n - nv[v])
        if den <= 0.0:
            continue
        for c in range(C):
            if nvc[v, c] > 0.0:
                num = (nvc[v, c] - 1.0) + eps * (nc[c] - nvc[v, c])
                s += cw[c] * nvc[v, c] * num / den
    return s / W


@njit(cache=True)
def ap_numeric_p1(xs, ys, C, tau, cw):
    """Exact AP for a numeric attribute with p = 1 in O(n) after sorting.

    xs : values sorted ascending and scaled to [0, 1];  ys : aligned labels.
    Uses the recurrence L_k = exp(-(x_k - x_{k-1})/tau) (1 + L_{k-1}) on the whole
    node (denominator) and on each class subsequence (numerator)  (Prop. 4b).
    """
    n = xs.shape[0]
    num = np.zeros(n)
    den = np.zeros(n)
    # left-to-right pass
    t_all = 0.0
    last_all = 0.0
    started = False
    t_c = np.zeros(C)
    last_c = np.zeros(C)
    seen = np.zeros(C, dtype=np.bool_)
    for k in range(n):
        c = ys[k]
        x = xs[k]
        if started:
            l_all = np.exp(-(x - last_all) / tau) * t_all
        else:
            l_all = 0.0
        if seen[c]:
            l_same = np.exp(-(x - last_c[c]) / tau) * t_c[c]
        else:
            l_same = 0.0
        den[k] += l_all
        num[k] += l_same
        t_all = l_all + 1.0
        last_all = x
        started = True
        t_c[c] = l_same + 1.0
        last_c[c] = x
        seen[c] = True
    # right-to-left pass
    t_all = 0.0
    started = False
    for c in range(C):
        t_c[c] = 0.0
        seen[c] = False
    for k in range(n - 1, -1, -1):
        c = ys[k]
        x = xs[k]
        if started:
            r_all = np.exp(-(last_all - x) / tau) * t_all
        else:
            r_all = 0.0
        if seen[c]:
            r_same = np.exp(-(last_c[c] - x) / tau) * t_c[c]
        else:
            r_same = 0.0
        den[k] += r_all
        num[k] += r_same
        t_all = r_all + 1.0
        last_all = x
        started = True
        t_c[c] = r_same + 1.0
        last_c[c] = x
        seen[c] = True
    s = 0.0
    W = 0.0
    for k in range(n):
        W += cw[ys[k]]
        if den[k] > 0.0:
            s += cw[ys[k]] * num[k] / den[k]
    return s / W


@njit(cache=True)
def ap_numeric_general(x, y, tau, p, cw):
    """Reference O(n^2) AP for a numeric attribute scaled to [0,1], any p > 0."""
    n = x.shape[0]
    tot = 0.0
    W = 0.0
    for i in range(n):
        num = 0.0
        den = 0.0
        for j in range(n):
            if j == i:
                continue
            w = np.exp(-(abs(x[i] - x[j]) ** p) / tau)
            den += w
            if y[i] == y[j]:
                num += w
        W += cw[y[i]]
        if den > 0.0:
            tot += cw[y[i]] * num / den
    return tot / W


@njit(cache=True)
def best_cut_s0(xs, ys, C, min_leaf, cw):
    """Best binary threshold under the zero-temperature purity S_0 (O(n)).

    xs sorted ascending (raw values), ys aligned labels.
    Returns (best_score, k) where the cut is between positions k-1 and k, k=-1 if none.
    S_0 of a partition = (1/n) sum_branches f(branch), with
    f = sum_c n_bc (n_bc - 1) / (n_b - 1)  for n_b > 1, and (n_c - 1)/(n - 1) for a singleton.
    """
    n = xs.shape[0]
    tot = np.zeros(C)
    cl = np.zeros(C)
    cr = np.zeros(C)
    W = 0.0
    for i in range(n):
        cr[ys[i]] += 1.0
        tot[ys[i]] += 1.0
        W += cw[ys[i]]
    ssl = 0.0
    ssr = 0.0
    for c in range(C):
        ssr += cw[c] * cr[c] * (cr[c] - 1.0)
    best = -1.0
    best_k = -1
    for k in range(1, n):
        c = ys[k - 1]
        ssl += 2.0 * cw[c] * cl[c]
        cl[c] += 1.0
        ssr -= 2.0 * cw[c] * (cr[c] - 1.0)
        cr[c] -= 1.0
        if xs[k] == xs[k - 1]:
            continue
        nl = k
        nr = n - k
        if nl < min_leaf or nr < min_leaf:
            continue
        if nl > 1:
            fl = ssl / (nl - 1.0)
        else:
            fl = cw[ys[0]] * (tot[ys[0]] - 1.0) / (n - 1.0)
        if nr > 1:
            fr = ssr / (nr - 1.0)
        else:
            fr = cw[ys[n - 1]] * (tot[ys[n - 1]] - 1.0) / (n - 1.0)
        sc = (fl + fr) / W
        if sc > best:
            best = sc
            best_k = k
    return best, best_k


# --------------------------------------------------------------------------
# Impurity-based criteria (ID3 / C4.5 / CART / Tsallis)
# --------------------------------------------------------------------------
@njit(cache=True)
def impurity(counts, n, kind, q, beta):
    """kind 0: Shannon entropy (bits); 1: Gini; 2: (alpha, beta)-Tsallis entropy with alpha = q
    (Balcan and Sharma, 2024):  g = (1 - (sum_i p_i^alpha)^beta) / (alpha - 1),  alpha = 1 -> beta * Shannon (nats).
    `counts` may be weighted counts and n the total weight."""
    if n <= 1e-12:
        return 0.0
    if kind == 0:
        h = 0.0
        for c in range(counts.shape[0]):
            if counts[c] > 1e-12:
                p = counts[c] / n
                h -= p * np.log(p) / LOG2
        return h
    s = 0.0
    if kind == 1:
        for c in range(counts.shape[0]):
            p = counts[c] / n
            s += p * p
        return 1.0 - s
    if abs(q - 1.0) < 1e-9:
        h = 0.0
        for c in range(counts.shape[0]):
            if counts[c] > 1e-12:
                p = counts[c] / n
                h -= p * np.log(p)
        return beta * h
    for c in range(counts.shape[0]):
        if counts[c] > 1e-12:
            p = counts[c] / n
            s += p ** q
    return (1.0 - s ** beta) / (q - 1.0)


@njit(cache=True)
def best_cut_impurity(xs, ys, C, kind, q, beta, min_leaf, cw):
    """Best binary threshold by (class-weighted) impurity decrease; returns (gain, k, split_info)."""
    n = xs.shape[0]
    cl = np.zeros(C)
    cr = np.zeros(C)
    wtot = 0.0
    for i in range(n):
        cr[ys[i]] += cw[ys[i]]
        wtot += cw[ys[i]]
    parent = impurity(cr, wtot, kind, q, beta)
    best = -1e18
    best_k = -1
    best_si = 0.0
    wl = 0.0
    for k in range(1, n):
        c = ys[k - 1]
        cl[c] += cw[c]
        cr[c] -= cw[c]
        wl += cw[c]
        if xs[k] == xs[k - 1]:
            continue
        if k < min_leaf or (n - k) < min_leaf:
            continue
        wr = wtot - wl
        g = parent - (wl / wtot) * impurity(cl, wl, kind, q, beta) - (wr / wtot) * impurity(cr, wr, kind, q, beta)
        if g > best:
            best = g
            best_k = k
            pl = wl / wtot
            pr = wr / wtot
            best_si = -(pl * np.log(pl) + pr * np.log(pr)) / LOG2
    return best, best_k, best_si


@njit(cache=True)
def cat_impurity_gain(codes, y, K, C, kind, q, beta, cw):
    """Multiway (class-weighted) impurity decrease and split information for a categorical attribute."""
    n = codes.shape[0]
    nvc = np.zeros((K, C))
    tot = np.zeros(C)
    wtot = 0.0
    for i in range(n):
        nvc[codes[i], y[i]] += cw[y[i]]
        tot[y[i]] += cw[y[i]]
        wtot += cw[y[i]]
    parent = impurity(tot, wtot, kind, q, beta)
    g = parent
    si = 0.0
    for v in range(K):
        nv = 0.0
        for c in range(C):
            nv += nvc[v, c]
        if nv > 1e-12:
            g -= (nv / wtot) * impurity(nvc[v], nv, kind, q, beta)
            pv = nv / wtot
            si -= pv * np.log(pv) / LOG2
    return g, si


# --------------------------------------------------------------------------
# Permutation null of Attention Purity (Proposition 2: E[S] = B) and a chi-square cut (ctree-like baseline)
# --------------------------------------------------------------------------
@njit(cache=True)
def ap_null_numeric(xs, ys, C, tau, cw, n_perm, seed):
    """S_tau(a) recomputed on n_perm random permutations of the labels (weights follow the labels)."""
    np.random.seed(seed)
    out = np.empty(n_perm)
    yp = ys.copy()
    for r in range(n_perm):
        np.random.shuffle(yp)
        out[r] = ap_numeric_p1(xs, yp, C, tau, cw)
    return out


@njit(cache=True)
def ap_null_categorical(codes, ys, K, C, tau, cw, n_perm, seed):
    np.random.seed(seed)
    out = np.empty(n_perm)
    yp = ys.copy()
    for r in range(n_perm):
        np.random.shuffle(yp)
        out[r] = ap_categorical(codes, yp, K, C, tau, cw)
    return out


@njit(cache=True)
def best_cut_chi2(xs, ys, C, min_leaf):
    """Binary threshold maximising the Pearson chi-square of the 2 x C table; returns (stat, k)."""
    n = xs.shape[0]
    cl = np.zeros(C)
    cr = np.zeros(C)
    for i in range(n):
        cr[ys[i]] += 1.0
    best = -1.0
    best_k = -1
    for k in range(1, n):
        c = ys[k - 1]
        cl[c] += 1.0
        cr[c] -= 1.0
        if xs[k] == xs[k - 1]:
            continue
        nl = float(k)
        nr = float(n - k)
        if nl < min_leaf or nr < min_leaf:
            continue
        stat = 0.0
        for c2 in range(C):
            tc = cl[c2] + cr[c2]
            if tc > 0.0:
                el = nl * tc / n
                er = nr * tc / n
                stat += (cl[c2] - el) ** 2 / el + (cr[c2] - er) ** 2 / er
        if stat > best:
            best = stat
            best_k = k
    return best, best_k


# --------------------------------------------------------------------------
# Permutation versions of the conditional-inference-style statistics (control for AP-perm)
# --------------------------------------------------------------------------
@njit(cache=True)
def chi2_stat_cat(codes, ys, K, C):
    n = codes.shape[0]
    tab = np.zeros((K, C))
    for i in range(n):
        tab[codes[i], ys[i]] += 1.0
    rs = np.zeros(K)
    cs = np.zeros(C)
    for v in range(K):
        for c in range(C):
            rs[v] += tab[v, c]
            cs[c] += tab[v, c]
    stat = 0.0
    for v in range(K):
        if rs[v] == 0.0:
            continue
        for c in range(C):
            if cs[c] == 0.0:
                continue
            e = rs[v] * cs[c] / n
            d = tab[v, c] - e
            stat += d * d / e
    return stat


@njit(cache=True)
def chi2_null_cat(codes, ys, K, C, R, seed):
    np.random.seed(seed)
    out = np.empty(R)
    yp = ys.copy()
    for r in range(R):
        np.random.shuffle(yp)
        out[r] = chi2_stat_cat(codes, yp, K, C)
    return out


@njit(cache=True)
def kw_stat(ranks, ys, C):
    """Kruskal-Wallis H without tie correction (the correction is constant under label permutations)."""
    n = ys.shape[0]
    rsum = np.zeros(C)
    cnt = np.zeros(C)
    for i in range(n):
        rsum[ys[i]] += ranks[i]
        cnt[ys[i]] += 1.0
    s = 0.0
    for c in range(C):
        if cnt[c] > 0.0:
            s += rsum[c] * rsum[c] / cnt[c]
    return 12.0 / (n * (n + 1.0)) * s - 3.0 * (n + 1.0)


@njit(cache=True)
def kw_null(ranks, ys, C, R, seed):
    np.random.seed(seed)
    out = np.empty(R)
    yp = ys.copy()
    for r in range(R):
        np.random.shuffle(yp)
        out[r] = kw_stat(ranks, yp, C)
    return out


# --------------------------------------------------------------------------
# Multi-head Attention Purity: attention on a joint dissimilarity (candidate attribute + partner attributes)
# --------------------------------------------------------------------------
@njit(cache=True)
def pair_dissim(x, is_cat):
    """n x n dissimilarity of one attribute in [0, 1]: overlap (categorical) or |dx| / range (numeric)."""
    n = x.shape[0]
    D = np.zeros((n, n))
    if is_cat:
        for i in range(n):
            for j in range(n):
                if x[i] != x[j]:
                    D[i, j] = 1.0
    else:
        lo = x.min()
        r = x.max() - lo
        if r <= 0.0:
            return D
        for i in range(n):
            for j in range(n):
                D[i, j] = abs(x[i] - x[j]) / r
    return D


@njit(cache=True)
def ap_from_matrix(D, y, tau, cw):
    """AP (definition (1)-(2)) for a given dissimilarity matrix, O(n^2); class weights cw."""
    n = D.shape[0]
    tot = 0.0
    W = 0.0
    for i in range(n):
        num = 0.0
        den = 0.0
        for j in range(n):
            if j == i:
                continue
            w = np.exp(-D[i, j] / tau)
            den += w
            if y[i] == y[j]:
                num += w
        W += cw[y[i]]
        if den > 0.0:
            tot += cw[y[i]] * num / den
    return tot / W
