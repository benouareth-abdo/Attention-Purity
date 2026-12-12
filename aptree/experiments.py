"""Benchmark protocol, statistics, LaTeX export and the synthetic / runtime studies."""
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from . import kernels as K
from .meta import (THETA_GRID, TSALLIS_AB, compute_theta_table, compute_tsallis_table, lodo_best_constant,
                   lodo_predict, tune_theta)
from .tree import APForest, CriterionTree, select_root_attribute

BASE = {
    "ID3 (IG)": dict(criterion="ig"),
    "C4.5 (GR)": dict(criterion="gain_ratio"),
    "CART (Gini)": dict(criterion="gini"),
    "ReliefF-split": dict(criterion="relieff"),
    "AP (fixed)": dict(criterion="ap", tau=0.2, p=1.0),
}
ALL_METHODS = list(BASE) + ["Tsallis (tuned)", "Tsallis (ERM)", "AP (tuned)", "AP (meta)", "AP (const)"]
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


# ----------------------------------------------------------------------------
def _score(est, Xtr, ytr, Xte, yte, extra_time=0.0):
    t0 = time.time()
    est.fit(Xtr, ytr)
    ft = time.time() - t0 + extra_time
    pr = est.predict(Xte)
    return dict(acc=accuracy_score(yte, pr), bacc=balanced_accuracy_score(yte, pr),
                f1=f1_score(yte, pr, average="macro"), leaves=est.n_leaves(),
                depth=est.depth(), fit_time=ft)


def _tune_tsallis(Xtr, ytr, is_cat, cv, seed, class_weight=None):
    """Per-dataset inner-CV choice of the exact (alpha, beta)-Tsallis criterion (balanced accuracy)."""
    skf = StratifiedKFold(cv, shuffle=True, random_state=seed)
    rows = []
    for a, b in TSALLIS_AB:
        accs, lv = [], []
        for tr, te in skf.split(Xtr, ytr):
            t = CriterionTree("tsallis", q=a, beta=b, categorical=is_cat, random_state=seed,
                              class_weight=class_weight).fit(Xtr[tr], ytr[tr])
            accs.append(balanced_accuracy_score(ytr[te], t.predict(Xtr[te])))
            lv.append(t.n_leaves())
        rows.append((a, b, np.mean(accs), np.mean(lv)))
    best = sorted(rows, key=lambda r: (-round(r[2], 6), r[3]))[0]
    return best[0], best[1]


def run_dataset(ds, theta_meta=None, methods=None, n_splits=5, n_repeats=1, seed=0, inner_cv=3,
                theta_const=None, grid=None, tsallis_const=None, class_weight=None):
    """Cross-validate every method on one dataset; returns a list of result rows."""
    X, y, is_cat = ds["X"], ds["y"], ds["is_cat"]
    methods = methods or ALL_METHODS
    grid = grid or THETA_GRID
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        for name in methods:
            extra = 0.0
            cwk = dict(class_weight=class_weight)
            if name in BASE:
                est = CriterionTree(categorical=is_cat, random_state=seed, **BASE[name], **cwk)
            elif name == "Tsallis (tuned)":
                t0 = time.time()
                ta, tb = _tune_tsallis(Xtr, ytr, is_cat, inner_cv, seed, class_weight)
                extra = time.time() - t0
                est = CriterionTree("tsallis", q=ta, beta=tb, categorical=is_cat, random_state=seed, **cwk)
            elif name == "Tsallis (ERM)":               # (alpha, beta) learned across the OTHER datasets
                est = CriterionTree("tsallis", q=tsallis_const[0], beta=tsallis_const[1],
                                    categorical=is_cat, random_state=seed, **cwk)
            elif name == "AP (tuned)":
                t0 = time.time()
                (tau, p), _ = tune_theta(Xtr, ytr, is_cat, grid, cv=inner_cv, seed=seed, class_weight=class_weight)
                extra = time.time() - t0
                est = CriterionTree("ap", tau=tau, p=p, categorical=is_cat, random_state=seed, **cwk)
            elif name == "AP (meta)":
                tau, p = theta_meta
                est = CriterionTree("ap", tau=tau, p=p, categorical=is_cat, random_state=seed, **cwk)
            elif name == "AP (const)":                      # control: leave-one-dataset-out constant tau
                tau, p = theta_const
                est = CriterionTree("ap", tau=tau, p=p, categorical=is_cat, random_state=seed, **cwk)
            else:
                raise ValueError(name)
            r = _score(est, Xtr, ytr, Xte, yte, extra)
            r.update(dataset=ds["name"], method=name, fold=fold)
            rows.append(r)
    return rows


def run_ensembles(ds, n_splits=5, seed=0, n_trees=100):
    """RQ5: AP-Forest vs random forest vs extremely randomised trees."""
    X, y, is_cat = ds["X"], ds["y"], ds["is_cat"]
    rows = []
    for fold, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y)):
        models = {"RandomForest": RandomForestClassifier(n_trees, random_state=seed, n_jobs=-1),
                  "ExtraTrees": ExtraTreesClassifier(n_trees, random_state=seed, n_jobs=-1),
                  "AP-Forest": APForest(n_trees, categorical=is_cat, random_state=seed)}
        for name, mdl in models.items():
            t0 = time.time()
            mdl.fit(X[tr], y[tr])
            pr = mdl.predict(X[te])
            rows.append(dict(dataset=ds["name"], method=name, fold=fold, acc=accuracy_score(y[te], pr),
                             bacc=balanced_accuracy_score(y[te], pr), fit_time=time.time() - t0))
    return rows


def run_benchmark(datasets, n_splits=5, n_repeats=1, seed=0, k_meta=3, inner_cv=3,
                  n_jobs=1, out_dir=None, verbose=True, grid=None, class_weight=None):
    """Stage 1: Theta* per dataset (meta-targets) + meta-features. Stage 2: LODO Theta-hat and CV."""
    grid = grid or THETA_GRID
    F, thetas, tables = compute_theta_table(datasets, grid=grid, verbose=verbose, class_weight=class_weight)
    theta_hat = lodo_predict(F, thetas, k=k_meta)
    theta_const = lodo_best_constant(tables, [d["name"] for d in datasets])
    ts_tables = compute_tsallis_table(datasets, verbose=verbose, class_weight=class_weight)
    ts_const = lodo_best_constant(ts_tables, [d["name"] for d in datasets])
    meta = pd.DataFrame({"dataset": [d["name"] for d in datasets],
                         "tau_star": [t[0] for t in thetas], "p_star": [t[1] for t in thetas],
                         "tau_hat": [t[0] for t in theta_hat], "p_hat": [t[1] for t in theta_hat],
                         "tau_const": [t[0] for t in theta_const],
                         "tsallis_alpha": [t[0] for t in ts_const], "tsallis_beta": [t[1] for t in ts_const]})
    if verbose:
        print(meta.to_string(index=False))

    def work(i):
        return run_dataset(datasets[i], theta_hat[i], None, n_splits, n_repeats, seed, inner_cv,
                           theta_const[i], grid, ts_const[i], class_weight)

    if n_jobs == 1:
        results = []
        for i, d in enumerate(datasets):
            t0 = time.time()
            results.append(work(i))
            if verbose:
                print(f"[{i + 1}/{len(datasets)}] {d['name']:28s} {time.time() - t0:7.1f}s", flush=True)
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs, verbose=5)(delayed(work)(i) for i in range(len(datasets)))
    df = pd.DataFrame([r for rs in results for r in rs])
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "cv_results.csv"), index=False)
        meta.to_csv(os.path.join(out_dir, "meta_theta.csv"), index=False)
        pd.DataFrame(F, columns=None).to_csv(os.path.join(out_dir, "meta_features.csv"), index=False)
    return df, meta, tables


# ------------------------------------------------------------------ statistics
def pivot(df, metric="bacc", agg="mean"):
    g = df.groupby(["dataset", "method"])[metric]
    p = (g.mean() if agg == "mean" else g.std()).unstack("method")
    return p[[m for m in ALL_METHODS if m in p.columns]]


def average_ranks(piv, higher_better=True):
    return piv.rank(axis=1, ascending=not higher_better, method="average").mean(axis=0)


def friedman_test(piv):
    return stats.friedmanchisquare(*[piv[c].values for c in piv.columns])


def nemenyi_cd(k, n_datasets):
    return Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n_datasets))


def holm_wilcoxon(piv, control="AP (meta)"):
    """Wilcoxon signed-rank vs a control method with Holm correction + win/tie/loss counts."""
    others = [c for c in piv.columns if c != control]
    out = []
    for o in others:
        d = piv[control].values - piv[o].values
        p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="zsplit").pvalue
        out.append(dict(method=o, mean_diff=d.mean(), wins=int((d > 1e-12).sum()),
                        ties=int((np.abs(d) <= 1e-12).sum()), losses=int((d < -1e-12).sum()), p=p))
    res = pd.DataFrame(out).sort_values("p").reset_index(drop=True)
    m = len(res)
    adj = np.maximum.accumulate([(m - i) * pv for i, pv in enumerate(res["p"])])
    res["p_holm"] = np.minimum(1.0, adj)
    return res


def to_latex(mean, std=None, caption="", label="", digits=3):
    """Booktabs table (bold = best per row); requires \\usepackage{booktabs, graphicx}."""
    cols = list(mean.columns)
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Dataset & " + " & ".join(c.replace("&", "\\&") for c in cols) + " \\\\", "\\midrule"]
    for ds, row in mean.iterrows():
        best = row.max()
        cells = []
        for c in cols:
            s = f"{row[c]:.{digits}f}" + (f"$\\pm${std.loc[ds, c]:.{digits}f}" if std is not None else "")
            cells.append(f"\\textbf{{{s}}}" if abs(row[c] - best) < 1e-12 else s)
        lines.append(ds.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    rk = average_ranks(mean)
    lines += ["\\midrule", "Average rank & " + " & ".join(f"{rk[c]:.2f}" for c in cols) + " \\\\",
              "\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(lines)


def make_report(df, out_dir, control="AP (meta)", metric="bacc"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    mean, std = pivot(df, metric, "mean"), pivot(df, metric, "std")
    rk = average_ranks(mean)
    fr = friedman_test(mean) if mean.shape[1] > 2 and mean.shape[0] > 2 else (np.nan, np.nan)
    cd = nemenyi_cd(mean.shape[1], mean.shape[0]) if mean.shape[1] in Q05 else np.nan
    hw = holm_wilcoxon(mean, control) if control in mean.columns else None
    with open(os.path.join(out_dir, f"table_{metric}.tex"), "w") as f:
        f.write(to_latex(mean, std, f"Mean {metric} ($\\pm$ std) over cross-validation.", f"tab:{metric}"))
    for extra in ("leaves", "acc", "f1", "fit_time"):
        if extra in df:
            pivot(df, extra).round(4).to_csv(os.path.join(out_dir, f"mean_{extra}.csv"))
    summary = pd.DataFrame({"avg_rank": rk, "mean_" + metric: mean.mean(0),
                            "mean_leaves": pivot(df, "leaves").mean(0),
                            "mean_fit_time_s": pivot(df, "fit_time").mean(0)})
    summary.to_csv(os.path.join(out_dir, "summary.csv"))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    rk.sort_values().plot.barh(ax=ax, color="#6c5ce7")
    ax.invert_yaxis()
    ax.set_xlabel(f"average rank ({metric}, lower is better)")
    if not np.isnan(cd):
        ax.axvline(rk.min() + cd, color="#e17055", ls="--", label=f"Nemenyi CD = {cd:.2f} from the best")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ranks.png"), dpi=160)
    plt.close(fig)
    print(summary.round(4).to_string())
    print(f"\nFriedman chi2 = {fr[0]:.3f}, p = {fr[1]:.4g}; Nemenyi CD (alpha=0.05) = {cd:.3f}")
    lv = pivot(df, "leaves")
    if lv.shape[1] > 2 and lv.shape[0] > 2:
        frl = friedman_test(lv)
        print(f"Friedman on tree size (leaves): chi2 = {frl[0]:.3f}, p = {frl[1]:.4g}")
        with open(os.path.join(out_dir, "friedman.txt"), "w") as fh:
            fh.write(f"bacc: chi2={fr[0]:.4f} p={fr[1]:.6g}\nleaves: chi2={frl[0]:.4f} p={frl[1]:.6g}\n")
    if hw is not None:
        print(f"\nWilcoxon + Holm vs {control}:\n", hw.round(4).to_string(index=False))
        hw.to_csv(os.path.join(out_dir, "holm_wilcoxon.csv"), index=False)
    return summary, hw


# --------------------------------------------------------- RQ2: cardinality bias
TEST_BASED = ("ctree", "CTree-perm", "AP-perm")


def _crit(name):
    """Criterion name -> (criterion, extra kwargs). 'gain_ratio (no filter)' drops the C4.5 average-gain filter;
    'ctree' is the conditional-inference-style test (alpha 0.05, Bonferroni); 'AP-perm' is AP with a
    permutation test of the best attribute (alpha 0.05, Bonferroni)."""
    if name == "gain_ratio (no filter)":
        return "gain_ratio", dict(gr_filter=False)
    if name == "ctree":
        return "ctree", dict(alpha=0.05)
    if name == "CTree-perm":
        return "ctree_perm", dict(alpha=0.05)
    if name == "AP-perm":
        return "ap_z", dict(alpha=0.05, n_perm=100)
    return name, {}


def cardinality_bias(n=300, cards=(2, 5, 10, 25, 50, 100, 300), trials=200, agree=0.7,
                     criteria=("ig", "gain_ratio", "gain_ratio (no filter)", "gini", "ap", "ctree", "CTree-perm", "AP-perm"), tau=0.2, seed=0):
    """Fraction of trials in which the root picks the noise attribute instead of the informative one."""
    rng = np.random.default_rng(seed)
    rows = []
    for card in cards:
        wrong = {c: 0 for c in criteria}
        nosplit = {c: 0 for c in criteria}
        for _ in range(trials):
            y = rng.integers(0, 2, n)
            x0 = np.where(rng.random(n) < agree, y, 1 - y)
            noise = rng.integers(0, card, n)
            X = np.column_stack([x0, noise]).astype(float)
            for c in criteria:
                cc, ckw = _crit(c)
                sel = select_root_attribute(X, y, [True, True], criterion=cc, tau=tau, **ckw)
                wrong[c] += int(sel is not None and sel != 0) if c in TEST_BASED else int(sel != 0)
                nosplit[c] += int(sel is None)
        for c in criteria:
            rows.append(dict(cardinality=card, criterion=c, wrong_root_rate=wrong[c] / trials,
                             no_split_rate=nosplit[c] / trials))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ RQ6: runtime
def runtime_scaling(ns=(1000, 3000, 10000, 30000, 100000, 300000), naive_max=10000, C=5, tau=0.1, seed=0):
    rng = np.random.default_rng(seed)
    cw = np.ones(C)
    K.ap_numeric_p1(np.sort(rng.random(50)), rng.integers(0, C, 50), C, tau, cw)       # JIT warm-up
    K.ap_numeric_general(rng.random(50), rng.integers(0, C, 50), tau, 1.0, cw)
    rows = []
    for n in ns:
        x, y = rng.random(n), rng.integers(0, C, n)
        t0 = time.time()
        o = np.argsort(x)
        K.ap_numeric_p1(x[o], y[o], C, tau, cw)
        fast = time.time() - t0
        naive = np.nan
        if n <= naive_max:
            t0 = time.time()
            K.ap_numeric_general(x, y, tau, 1.0, cw)
            naive = time.time() - t0
        rows.append(dict(n=n, fast_s=fast, naive_s=naive))
    return pd.DataFrame(rows)


# ------------------------------------------------ noise-attribute injection experiment
NOISE_METHODS = {
    "ID3 (IG)": dict(criterion="ig"),
    "C4.5 (GR)": dict(criterion="gain_ratio"),
    "CART (Gini)": dict(criterion="gini"),
    "AP (tau=0.2)": dict(criterion="ap", tau=0.2),
    "AP (tau=0.05)": dict(criterion="ap", tau=0.05),
}
# level -> (kind, cardinality, number of injected attributes)
LEVEL_SPEC = {
    "K=10": ("cat", 10, 2), "K=50": ("cat", 50, 2), "K=n/4": ("cat", "n/4", 2),
    "K=50 x5": ("cat", 50, 5), "num": ("num", None, 2), "num x5": ("num", None, 5),
}
NOISE_METHODS_TESTS = {                      # statistical stopping instead of pruning
    "CART (Gini)": dict(criterion="gini"),
    "C4.5 (GR)": dict(criterion="gain_ratio"),
    "AP (tau=0.2)": dict(criterion="ap", tau=0.2),
    "CTree-like": dict(criterion="ctree", alpha=0.05, prune=False),
    "CTree-perm": dict(criterion="ctree_perm", alpha=0.05, prune=False),
    "AP-perm": dict(criterion="ap_z", alpha=0.05, n_perm=100, prune=False),
}
NOISE_LEVELS_TESTS = ("clean", "K=10", "K=50", "K=n/4")
LEVEL_ORDER = ["clean", "K=10", "K=50", "K=n/4", "K=50 x5", "num", "num x5"]
NOISE_LEVELS = ("clean", "K=10", "K=50", "K=n/4", "K=50 x5", "num", "num x5")


def add_noise_attributes(X, is_cat, card, n_extra, rng):
    """Append n_extra categorical attributes with `card` equiprobable values, independent of the label."""
    cols = rng.integers(0, card, size=(X.shape[0], n_extra)).astype(float)
    return np.hstack([X, cols]), np.concatenate([np.asarray(is_cat, bool), np.ones(n_extra, bool)])


def add_numeric_noise(X, is_cat, n_extra, rng):
    """Append n_extra continuous uniform attributes (n distinct values each), independent of the label."""
    return np.hstack([X, rng.random((X.shape[0], n_extra))]), np.concatenate([np.asarray(is_cat, bool), np.zeros(n_extra, bool)])


def run_noise_injection(datasets, n_splits=5, n_repeats=1, levels=NOISE_LEVELS, methods=None, seed=0,
                        verbose=True):
    """Accuracy loss of each criterion when irrelevant attributes are injected (categorical with K values,
    or continuous). The same folds are used for every level, so the degradation clean - noisy is paired."""
    methods = methods or NOISE_METHODS
    rows = []
    for ds in datasets:
        y, n = ds["y"], len(ds["y"])
        folds = list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                             random_state=seed).split(ds["X"], y))
        for lv in levels:
            if lv == "clean":
                X, ic = ds["X"], ds["is_cat"]
            else:
                kind, card, k_extra = LEVEL_SPEC[lv]
                rng = np.random.default_rng([seed, n, k_extra, 0 if card is None else (n // 4 if card == "n/4" else card)])
                if kind == "cat":
                    X, ic = add_noise_attributes(ds["X"], ds["is_cat"], max(2, n // 4) if card == "n/4" else card,
                                                 k_extra, rng)
                else:
                    X, ic = add_numeric_noise(ds["X"], ds["is_cat"], k_extra, rng)
            for f, (tr, te) in enumerate(folds):
                for name, kw in methods.items():
                    est = CriterionTree(categorical=ic, random_state=seed, **kw)
                    r = _score(est, X[tr], y[tr], X[te], y[te])
                    r.update(dataset=ds["name"], level=lv, method=name, fold=f)
                    rows.append(r)
        if verbose:
            print(f"  noise study: {ds['name']}", flush=True)
    return pd.DataFrame(rows)


def noise_report(df, out_dir=None, prefix="noise", ap_prefix="AP"):
    """Mean paired degradation (clean minus noisy balanced accuracy) per method and noise level."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bacc = df.groupby(["dataset", "level", "method"])["bacc"].mean().unstack("method")
    lv = [l for l in LEVEL_ORDER if l != "clean" and l in df["level"].unique()]
    methods = [m for m in df["method"].unique()]
    deg = {}
    for l in lv:
        clean = bacc.xs("clean", level="level")[methods]
        noisy = bacc.xs(l, level="level")[methods]
        deg[l] = (clean - noisy)
    mean_deg = pd.DataFrame({l: deg[l].mean() for l in lv})
    leaves = df.groupby(["level", "method"])["leaves"].mean().unstack("method")[methods].T
    tests = []
    ap_list = [m for m in methods if m.startswith(ap_prefix)]
    ref_list = [m for m in methods if not m.startswith(ap_prefix)]
    for l in lv:
        for ap in ap_list:
            for ref in ref_list:
                d = deg[l][ap] - deg[l][ref]            # negative = AP loses less accuracy
                pv = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="zsplit").pvalue
                tests.append(dict(level=l, ap=ap, ref=ref, mean_diff_in_degradation=d.mean(),
                                  ap_loses_less=int((d < -1e-12).sum()), ap_loses_more=int((d > 1e-12).sum()),
                                  p=pv))
    tests = pd.DataFrame(tests)
    m = len(tests)
    order = np.argsort(tests["p"].values)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * tests["p"].values[i])
        adj[i] = min(1.0, run)
    tests["p_holm"] = adj
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for mname in methods:
        ax.plot(lv, mean_deg.loc[mname, lv].values * 100, marker="o", label=mname,
                lw=2.2 if mname.startswith("AP") else 1.2)
    ax.set_ylabel("mean loss of balanced accuracy (points)")
    ax.set_xlabel("injected irrelevant attributes")
    ax.tick_params(axis="x", labelrotation=30)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, f"{prefix}_injection_cv.csv"), index=False)
        mean_deg.round(5).to_csv(os.path.join(out_dir, f"{prefix}_degradation.csv"))
        leaves.round(1).to_csv(os.path.join(out_dir, f"{prefix}_leaves.csv"))
        tests.to_csv(os.path.join(out_dir, f"{prefix}_tests.csv"), index=False)
        fig.savefig(os.path.join(out_dir, f"{prefix}_injection.png"), dpi=160)
    plt.close(fig)
    print("Mean loss of balanced accuracy (points) when noise attributes are injected:")
    print((mean_deg * 100).round(2).to_string())
    print("\nMean number of leaves:")
    print(leaves.round(1).to_string())
    print("\nPaired Wilcoxon on the degradation (negative diff: AP loses less), Holm over all rows:")
    print(tests.round(4).to_string(index=False))
    return mean_deg, leaves, tests


# ------------------------------------------------ controlled studies (extended RQ2)
def cardinality_bias_grid(n=300, cards=(5, 25, 50, 100, 300), agrees=(0.55, 0.6, 0.7), n_noise=(1, 5),
                          kinds=("cat", "num"), trials=100,
                          criteria=("ig", "gain_ratio", "gain_ratio (no filter)", "gini", "ap", "ctree", "CTree-perm", "AP-perm"), tau=0.2, seed=0):
    """Rate at which the root picks ANY noise attribute instead of the informative one, as a function of
    the signal strength (`agree`), the number of noise attributes, their kind and cardinality."""
    rng = np.random.default_rng(seed)
    rows = []
    for kind in kinds:
        for card in (cards if kind == "cat" else (None,)):
            for agree in agrees:
                for m in n_noise:
                    wrong = {c: 0 for c in criteria}
                    nosplit = {c: 0 for c in criteria}
                    for _ in range(trials):
                        y = rng.integers(0, 2, n)
                        x0 = np.where(rng.random(n) < agree, y, 1 - y).astype(float)
                        noise = (rng.integers(0, card, (n, m)) if kind == "cat" else rng.random((n, m))).astype(float)
                        X = np.column_stack([x0, noise])
                        ic = [True] + [kind == "cat"] * m
                        for c in criteria:
                            cc, ckw = _crit(c)
                            sel = select_root_attribute(X, y, ic, criterion=cc, tau=tau, **ckw)
                            wrong[c] += int(sel is not None and sel != 0) if c in TEST_BASED else int(sel != 0)
                            nosplit[c] += int(sel is None)
                    for c in criteria:
                        rows.append(dict(kind=kind, cardinality=card if card is not None else -1, agree=agree,
                                         n_noise=m, criterion=c, wrong_root_rate=wrong[c] / trials,
                                         no_split_rate=nosplit[c] / trials))
    return pd.DataFrame(rows)


def ensemble_report(df, out_dir=None):
    """RQ5: mean accuracy / time, Friedman test and Holm-corrected Wilcoxon of AP-Forest vs RF and ET."""
    piv = df.groupby(["dataset", "method"])["bacc"].mean().unstack()
    print("Ensembles (mean balanced accuracy and fit time):")
    print(pd.DataFrame({"bacc": piv.mean(), "fit_time_s": df.groupby("method")["fit_time"].mean()}).round(4).to_string())
    out = []
    if piv.shape[1] >= 3 and piv.shape[0] > 2:
        fr = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
        print(f"Friedman p = {fr.pvalue:.4g}")
    for ref in ("RandomForest", "ExtraTrees"):
        if "AP-Forest" in piv and ref in piv:
            d = piv["AP-Forest"] - piv[ref]
            p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="zsplit").pvalue
            out.append(dict(ref=ref, mean_diff=d.mean(), wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()), p=p))
    res = pd.DataFrame(out)
    if len(res):
        m = len(res)
        order = np.argsort(res["p"].values)
        adj = np.empty(m); run = 0.0
        for r, i in enumerate(order):
            run = max(run, (m - r) * res["p"].values[i]); adj[i] = min(1.0, run)
        res["p_holm"] = adj
        print(res.round(4).to_string(index=False))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "ensembles.csv"), index=False)
        res.to_csv(os.path.join(out_dir, "ensembles_tests.csv"), index=False)
    return res


# ------------------------------------------------ stopping-rule study: test-based trees vs pruned trees
STOP_METHODS = {
    "CART (Gini)": dict(criterion="gini"),
    "C4.5 (GR)": dict(criterion="gain_ratio"),
    "AP (fixed)": dict(criterion="ap", tau=0.2),
    "CTree-like": dict(criterion="ctree", alpha=0.05, prune=False),
    "CTree-perm": dict(criterion="ctree_perm", alpha=0.05, prune=False),
    "AP-perm": dict(criterion="ap_z", alpha=0.05, n_perm=100, prune=False),
}


def run_stopping_study(datasets, n_splits=5, n_repeats=2, seed=0, class_weight=None, methods=None, verbose=True):
    """Conditional-inference-style trees (statistical stopping, no pruning) against pruned trees."""
    methods = methods or STOP_METHODS
    rows = []
    for ds in datasets:
        X, y, ic = ds["X"], ds["y"], ds["is_cat"]
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
        for f, (tr, te) in enumerate(cv.split(X, y)):
            for name, kw in methods.items():
                est = CriterionTree(categorical=ic, random_state=seed, class_weight=class_weight, **kw)
                r = _score(est, X[tr], y[tr], X[te], y[te])
                r.update(dataset=ds["name"], method=name, fold=f)
                rows.append(r)
        if verbose:
            print(f"  stopping study: {ds['name']}", flush=True)
    return pd.DataFrame(rows)


def stopping_report(df, out_dir=None):
    names = list(df["method"].unique())
    out = {}
    for metric in ("bacc", "leaves", "fit_time"):
        out[metric] = df.groupby(["dataset", "method"])[metric].mean().unstack()[names]
    b = out["bacc"]
    summ = pd.DataFrame({"bacc": b.mean(), "rank": b.rank(axis=1, ascending=False).mean(),
                         "leaves": out["leaves"].mean(),
                         "time_ratio_to_CART": (out["fit_time"].div(out["fit_time"][names[0]], axis=0)).median()})
    fr = stats.friedmanchisquare(*[b[c] for c in names]) if len(names) > 2 and b.shape[0] > 2 else None
    print(summ.round(4).to_string())
    if fr is not None:
        print(f"Friedman p = {fr.pvalue:.4g}")
    rows = []
    for a, c in [("AP-perm", "CTree-like"), ("AP-perm", "CTree-perm"), ("CTree-perm", "CTree-like"),
                 ("AP-perm", "CART (Gini)"), ("AP-perm", "C4.5 (GR)"), ("AP-perm", "AP (fixed)"),
                 ("CTree-like", "CART (Gini)"), ("CTree-perm", "CART (Gini)"), ("CTree-perm", "C4.5 (GR)")]:
        if a in b and c in b:
            d = b[a] - b[c]
            lv = out["leaves"][a] / out["leaves"][c]
            rows.append(dict(a=a, b=c, bacc_diff=d.mean(), wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()),
                             p=1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="zsplit").pvalue,
                             leaves_rel=float(np.median(lv) - 1)))
    res = pd.DataFrame(rows)
    if len(res):
        m = len(res); order = np.argsort(res["p"].values); adj = np.empty(m); run = 0.0
        for r, i in enumerate(order):
            run = max(run, (m - r) * res["p"].values[i]); adj[i] = min(1.0, run)
        res["p_holm"] = adj
        print(res.round(4).to_string(index=False))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "stopping_cv.csv"), index=False)
        summ.round(4).to_csv(os.path.join(out_dir, "stopping_summary.csv"))
        res.to_csv(os.path.join(out_dir, "stopping_tests.csv"), index=False)
    return summ, res


# ------------------------------------------------ interaction study (multi-head AP)
def _bal_scale(rng=None):
    rows = np.array([(a, b, c, d) for a in range(1, 6) for b in range(1, 6) for c in range(1, 6) for d in range(1, 6)], float)
    y = np.where(rows[:, 0] * rows[:, 1] > rows[:, 2] * rows[:, 3], 0, np.where(rows[:, 0] * rows[:, 1] < rows[:, 2] * rows[:, 3], 1, 2))
    return rows, y, [False] * 4, {0, 1, 2, 3}


def make_interaction_dataset(name, n=400, n_noise=8, flip=0.05, seed=0):
    """Synthetic problems whose class depends on attribute interactions; returns X, y, is_cat, informative set."""
    rng = np.random.default_rng(seed)
    if name == "balance-scale (exact)":
        return _bal_scale()
    if name == "xor2":
        z = rng.integers(0, 2, (n, 2)); y = z[:, 0] ^ z[:, 1]; inf = {0, 1}
        cat = True
    elif name == "parity3":
        z = rng.integers(0, 2, (n, 3)); y = z[:, 0] ^ z[:, 1] ^ z[:, 2]; inf = {0, 1, 2}
        cat = True
    elif name == "and-or":
        z = rng.integers(0, 2, (n, 4)); y = ((z[:, 0] & z[:, 1]) | (z[:, 2] & z[:, 3])); inf = {0, 1, 2, 3}
        cat = True
    elif name == "xor2 numeric":
        z = rng.random((n, 2)); y = (z[:, 0] > 0.5).astype(int) ^ (z[:, 1] > 0.5).astype(int); inf = {0, 1}
        cat = False
    elif name == "single attribute (control)":
        z = rng.integers(0, 2, (n, 1)); y = z[:, 0].copy(); inf = {0}
        cat = True
    else:
        raise ValueError(name)
    y = np.where(rng.random(n) < flip, 1 - y, y)
    k = z.shape[1]
    noise = rng.integers(0, 2, (n, n_noise)) if cat else rng.random((n, n_noise))
    X = np.column_stack([z, noise]).astype(float)
    return X, y.astype(int), [cat] * (k + n_noise), inf


INTERACTION_METHODS = {
    "CART (Gini)": dict(criterion="gini"),
    "C4.5 (GR)": dict(criterion="gain_ratio"),
    "AP": dict(criterion="ap", tau=0.2),
    "AP-MH": dict(criterion="ap_mh", tau=0.2),
    "CTree-perm": dict(criterion="ctree_perm", alpha=0.05, prune=False),
}


def run_interaction_study(names=("xor2", "parity3", "and-or", "xor2 numeric", "balance-scale (exact)",
                                 "single attribute (control)"),
                          n_splits=5, n_repeats=2, n_root=30, seed=0, methods=None, with_rf=True, verbose=True):
    """Accuracy by cross-validation and frequency with which the ROOT is an informative attribute."""
    methods = methods or INTERACTION_METHODS
    rows, root_rows = [], []
    for name in names:
        X, y, ic, inf = make_interaction_dataset(name, seed=seed)
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
        for f, (tr, te) in enumerate(cv.split(X, y)):
            for mname, kw in methods.items():
                est = CriterionTree(categorical=ic, random_state=seed, **kw)
                r = _score(est, X[tr], y[tr], X[te], y[te])
                r.update(dataset=name, method=mname, fold=f)
                rows.append(r)
            if with_rf:
                t0 = time.time()
                rf = RandomForestClassifier(100, random_state=seed, n_jobs=-1).fit(X[tr], y[tr])
                pr = rf.predict(X[te])
                rows.append(dict(dataset=name, method="RandomForest", fold=f, acc=accuracy_score(y[te], pr),
                                 bacc=balanced_accuracy_score(y[te], pr), f1=np.nan, leaves=np.nan, depth=np.nan,
                                 fit_time=time.time() - t0))
        rng = np.random.default_rng(seed)
        n = len(y)
        for mname, kw in methods.items():
            if kw["criterion"] in ("ctree_perm", "ap_z", "ctree"):
                continue
            hit = 0
            for t in range(n_root):
                idx = rng.choice(n, int(0.75 * n), replace=False)
                r = select_root_attribute(X[idx], y[idx], ic, **{**kw, "random_state": t})
                hit += int(r in inf)
            root_rows.append(dict(dataset=name, method=mname, root_is_informative=hit / n_root,
                                  chance=len(inf) / X.shape[1]))
        if verbose:
            print(f"  interaction study: {name}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(root_rows)


def interaction_report(df, roots, out_dir=None):
    piv = df.groupby(["dataset", "method"])["bacc"].mean().unstack()
    print("Balanced accuracy:"); print(piv.round(3).to_string())
    rp = roots.pivot(index="dataset", columns="method", values="root_is_informative")
    print("\nRoot is an informative attribute (30 resamples):"); print(rp.round(2).to_string())
    print("chance level:", roots.groupby("dataset")["chance"].first().round(2).to_dict())
    lv = df.groupby(["dataset", "method"])["leaves"].mean().unstack()
    print("\nLeaves:"); print(lv.round(1).to_string())
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "interaction_cv.csv"), index=False)
        roots.to_csv(os.path.join(out_dir, "interaction_roots.csv"), index=False)
        piv.round(4).to_csv(os.path.join(out_dir, "interaction_bacc.csv"))
    return piv, rp


# ------------------------------------------------ multi-head AP on real datasets (subset: pairwise cost is O(n^2))
MH_METHODS = {
    "CART (Gini)": dict(criterion="gini"),
    "AP": dict(criterion="ap", tau=0.2),
    "AP-MH": dict(criterion="ap_mh", tau=0.2, heads=(0, 1, 2, 3), mh_sub=150),
    "CTree-perm": dict(criterion="ctree_perm", alpha=0.05, prune=False),
}


def run_mh_study(datasets, n_splits=5, n_repeats=1, seed=0, class_weight=None, max_n=2000, max_attrs=30,
                 methods=None, verbose=True):
    """Multi-head AP against CART, AP and CTree-perm on the datasets with n <= max_n and <= max_attrs attributes."""
    methods = methods or MH_METHODS
    rows = []
    used = [d for d in datasets if len(d["y"]) <= max_n and d["X"].shape[1] <= max_attrs]
    for ds in used:
        X, y, ic = ds["X"], ds["y"], ds["is_cat"]
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
        for f, (tr, te) in enumerate(cv.split(X, y)):
            for name, kw in methods.items():
                est = CriterionTree(categorical=ic, random_state=seed, class_weight=class_weight, **kw)
                r = _score(est, X[tr], y[tr], X[te], y[te])
                r.update(dataset=ds["name"], method=name, fold=f)
                rows.append(r)
        if verbose:
            print(f"  multi-head study: {ds['name']}", flush=True)
    return pd.DataFrame(rows)


def mh_report(df, out_dir=None):
    names = list(df["method"].unique())
    b = df.groupby(["dataset", "method"])["bacc"].mean().unstack()[names]
    lv = df.groupby(["dataset", "method"])["leaves"].mean().unstack()[names]
    t = df.groupby(["dataset", "method"])["fit_time"].mean().unstack()[names]
    summ = pd.DataFrame({"bacc": b.mean(), "rank": b.rank(axis=1, ascending=False).mean(), "leaves": lv.mean(),
                         "time_ratio_to_CART": t.div(t["CART (Gini)"], axis=0).median()})
    print(f"{b.shape[0]} datasets"); print(summ.round(4).to_string())
    rows = []
    for a, c in [("AP-MH", "AP"), ("AP-MH", "CART (Gini)"), ("AP-MH", "CTree-perm"), ("AP", "CART (Gini)")]:
        if a in b and c in b:
            d = b[a] - b[c]
            rows.append(dict(a=a, b=c, bacc_diff=d.mean(), wins=int((d > 1e-12).sum()), losses=int((d < -1e-12).sum()),
                             p=1.0 if np.allclose(d, 0) else stats.wilcoxon(d, zero_method="zsplit").pvalue))
    res = pd.DataFrame(rows)
    if len(res):
        m = len(res); order = np.argsort(res["p"].values); adj = np.empty(m); run = 0.0
        for r, i in enumerate(order):
            run = max(run, (m - r) * res["p"].values[i]); adj[i] = min(1.0, run)
        res["p_holm"] = adj
        print(res.round(4).to_string(index=False))
    gains = ((b["AP-MH"] - b["AP"]) * 100).sort_values()
    print("AP-MH minus AP (points), largest losses:", gains.head(3).round(1).to_dict(), "largest gains:", gains.tail(3).round(1).to_dict())
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "mh_cv.csv"), index=False)
        summ.round(4).to_csv(os.path.join(out_dir, "mh_summary.csv"))
        res.to_csv(os.path.join(out_dir, "mh_tests.csv"), index=False)
    return summ, res
