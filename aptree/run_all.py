"""One-call driver used by the CLI and by the Colab notebook."""
import os
import numpy as np
import pandas as pd
from . import data, diagnose as D, experiments as E


def sensitivity_frame(tables):
    rows = [dict(dataset=name, tau=t, p=p, cv_acc=a, leaves=l) for name, tb in tables.items()
            for (t, p, a, l) in tb]
    return pd.DataFrame(rows)


def run_all(source="openml", n_datasets=40, n_splits=5, n_repeats=1, out_dir="results",
            n_jobs=1, ensembles=False, seed=0, k_meta=3, max_n=10000, max_features=100,
            noise=True, noise_repeats=1, tau_grid=None, weak_signal=True, ensemble_trees=100,
            diagnose=True, diagnose_names=D.DEFAULT_NAMES, class_weight=None, stopping=True, noise_tests=True,
            benchmark=True, interaction=True, mh_study=True, mh_max_n=2000, mh_max_attrs=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    if source == "openml":
        datasets = data.load_openml_cc18(n_datasets, max_n=max_n, max_features=max_features)
    else:
        datasets = data.load_demo_datasets()[:n_datasets]
    print(f"\n{len(datasets)} datasets loaded\n")

    grid = [(t, 1.0) for t in tau_grid] if tau_grid else None
    df = meta = summary = hw = sens = tables = bias = rt = None
    if benchmark:
        df, meta, tables = E.run_benchmark(datasets, n_splits, n_repeats, seed, k_meta,
                                           n_jobs=n_jobs, out_dir=out_dir, grid=grid, class_weight=class_weight)
        summary, hw = E.make_report(df, out_dir)

        sens = sensitivity_frame(tables)
        sens.to_csv(os.path.join(out_dir, "sensitivity_tau.csv"), index=False)
        piv = sens.pivot_table(index="dataset", columns="tau", values="cv_acc")
        fig, ax = plt.subplots(figsize=(5.5, max(3, 0.28 * len(piv))))
        im = ax.imshow(piv.sub(piv.max(1), axis=0).values, aspect="auto", cmap="viridis")
        ax.set_xticks(range(piv.shape[1]), [str(c) for c in piv.columns])
        ax.set_yticks(range(len(piv)), list(piv.index), fontsize=6)
        ax.set_xlabel("tau (p = 1)")
        fig.colorbar(im, label="CV accuracy minus best tau")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "sensitivity_tau.png"), dpi=160)
        plt.close(fig)

        bias = E.cardinality_bias()
        bias.to_csv(os.path.join(out_dir, "cardinality_bias.csv"), index=False)
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        for c, g in bias.groupby("criterion"):
            ax.plot(g["cardinality"], g["wrong_root_rate"], marker="o", label=c)
        ax.set_xscale("log")
        ax.set_xlabel("cardinality of the noise attribute")
        ax.set_ylabel("rate of wrong root choice")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "cardinality_bias.png"), dpi=160)
        plt.close(fig)

        rt = E.runtime_scaling()
        rt.to_csv(os.path.join(out_dir, "runtime_scaling.csv"), index=False)
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.loglog(rt["n"], rt["fast_s"], marker="o", label="AP O(n log n)")
        ax.loglog(rt["n"], rt["naive_s"], marker="s", label="naive O(n^2)")
        ax.set_xlabel("n")
        ax.set_ylabel("seconds")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "runtime_scaling.png"), dpi=160)
        plt.close(fig)

    noise_res = None
    if noise:
        ndf = E.run_noise_injection(datasets, n_splits, noise_repeats, seed=seed)
        noise_res = E.noise_report(ndf, out_dir)

    inter_res = None
    if interaction:
        print("\nInteraction study (synthetic): multi-head AP vs single-attribute criteria")
        idf, iroots = E.run_interaction_study(seed=seed)
        inter_res = E.interaction_report(idf, iroots, out_dir)
    mh_res = None
    if mh_study:
        print("\nMulti-head AP on the benchmark datasets with n <= %d and <= %d attributes:" % (mh_max_n, mh_max_attrs))
        mdf = E.run_mh_study(datasets, n_splits, 1, seed, class_weight, mh_max_n, mh_max_attrs)
        mh_res = E.mh_report(mdf, out_dir) if len(mdf) else None
    stop_res = None
    if stopping:
        print("\nStopping-rule study (statistical stopping vs pruning):")
        sdf = E.run_stopping_study(datasets, n_splits, n_repeats, seed, class_weight)
        stop_res = E.stopping_report(sdf, out_dir)
    noise_tests_res = None
    if noise_tests:
        print("\nNoise injection with test-based trees:")
        tdf = E.run_noise_injection(datasets, n_splits, 1, levels=E.NOISE_LEVELS_TESTS, methods=E.NOISE_METHODS_TESTS, seed=seed)
        noise_tests_res = E.noise_report(tdf, out_dir, prefix="noise_tests")

    weak = None
    if weak_signal:
        weak = E.cardinality_bias_grid()
        weak.to_csv(os.path.join(out_dir, "weak_signal_numeric_bias.csv"), index=False)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
        for ax, agree in zip(axes, sorted(weak["agree"].unique())):
            for (kind, m, c), g in weak[(weak["agree"] == agree)].groupby(["kind", "n_noise", "criterion"]):
                if kind == "cat" and m == 5:
                    ax.plot(g["cardinality"], g["wrong_root_rate"], marker="o", label=f"{c}" if agree == 0.55 else None)
            ax.set_xscale("log"); ax.set_title(f"agreement {agree}, 5 categorical noise attrs"); ax.set_xlabel("cardinality")
        axes[0].set_ylabel("rate of wrong root"); axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "weak_signal_bias.png"), dpi=160); plt.close(fig)
        print("\nNumeric (continuous) noise attributes: rate of wrong root choice")
        print(weak[weak["kind"] == "num"].pivot_table(index=["agree", "n_noise"], columns="criterion",
                                                      values="wrong_root_rate").round(2).to_string())

    diag = None
    if diagnose:
        diag = D.run_diagnosis(datasets, diagnose_names, out_dir=out_dir)

    ens = None
    if ensembles:
        rows = [r for d in datasets for r in E.run_ensembles(d, n_splits, seed, ensemble_trees)]
        ens = pd.DataFrame(rows)
        E.ensemble_report(ens, out_dir)
    return dict(df=df, meta=meta, summary=summary, holm=hw, sensitivity=sens, bias=bias,
                runtime=rt, ensembles=ens, noise=noise_res, stopping=stop_res, noise_tests=noise_tests_res, interaction=inter_res, mh=mh_res, weak=weak, diagnosis=diag, datasets=datasets)
