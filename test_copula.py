"""
test_copula.py -- property tests for CopulaAngleEncoder, plus an optional label-free real-data diagnostic.

  python test_copula.py
  python test_copula.py --real --all-cells --skip-synthetic --data-dir Dataset
  python test_copula.py --real --all-cells --skip-synthetic --data-dir Dataset --onboard-minutes 2   (WESAD only)
"""
import argparse
import hashlib
import os

import numpy as np
from scipy import stats

from copula_encoding import CopulaAngleEncoder

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def synthetic(rng, n, shift=None):
    G = np.column_stack([rng.lognormal(0.0, 0.8, n),
                         rng.standard_t(3, n),
                         rng.gamma(2.0, 1.0, n),
                         np.round(rng.normal(0.0, 1.0, n), 1),
                         rng.exponential(1.0, n)])
    return G if shift is None else G + shift


def wrap_pi(theta):
    return (theta + np.pi / 2) % np.pi - np.pi / 2


def legacy_angles(G_fit, G, gamma):
    return np.pi * np.tanh(gamma * (G - G_fit.mean(0)) / G_fit.std(0))


def run_synthetic():
    rng = np.random.default_rng(0)
    G_fit = synthetic(rng, 350)
    G_test = np.vstack([synthetic(rng, 300), synthetic(rng, 300, np.array([3.0, 0.0, 4.0, 0.0, 2.0]))])
    scale = np.pi / 4

    for d in (0.2, 0.0):
        print(f"\n=== tail_reserve = {d} ===")
        enc = CopulaAngleEncoder(scale, d).fit(G_fit)
        th_fit, th_test = enc.transform(G_fit), enc.transform(G_test)

        ok = (np.abs(th_test) < scale).all() if d > 0 else (np.abs(th_test) <= scale + 1e-12).all()
        check("1 |theta| bounded by pi/4", ok, f"max |theta| = {np.abs(th_test).max():.6f}")

        grid = np.column_stack([np.linspace(v[0] - 5 * s, v[-1] + 5 * s, 4000) for v, _, s in enc.nodes_])
        step = np.diff(enc.transform(grid), axis=0)
        ok = (step > 0).all() if d > 0 else (step >= 0).all()
        check("2 strictly increasing per node" if d > 0 else "2 non-decreasing (flat tails at d=0)",
              ok, f"min step = {step.min():.2e}")

        w = ((th_fit / scale + 1) / 2 - d / 2) / (1 - d)
        ks = max(stats.kstest(w[:, j], "uniform").statistic for j in range(w.shape[1]))
        check("3 fit windows uniform on inner band", ks < 0.1, f"max KS = {ks:.4f}")

        a, b = rng.uniform(0.2, 5.0, G_fit.shape[1]), rng.normal(0, 10, G_fit.shape[1])
        err = np.abs(CopulaAngleEncoder(scale, d).fit(a * G_fit + b).transform(a * G_test + b) - th_test).max()
        check("4 affine equivariance", err < 1e-10, f"max diff = {err:.1e}")

        enc_f = CopulaAngleEncoder(scale, d).fit(np.sinh(G_fit))
        err_fit = np.abs(enc_f.transform(np.sinh(G_fit)) - th_fit).max()
        th_f = enc_f.transform(np.sinh(G_test))
        dev, bound = [], []
        for j, (v, p, _) in enumerate(enc.nodes_):
            m = (G_test[:, j] >= v[0]) & (G_test[:, j] <= v[-1])
            dev.append(np.abs(th_f[m, j] - th_test[m, j]).max(initial=0.0))
            bound.append(2 * scale * (1 - d) * np.diff(p).max() / (p[-1] - p[0]))
        check("5a sinh: identical at fit windows", err_fit < 1e-10, f"max diff = {err_fit:.1e}")
        check("5b sinh: inside-range shift <= one rank step", all(x <= y + 1e-12 for x, y in zip(dev, bound)),
              f"max shift = {max(dev):.4f} rad, bound = {max(bound):.4f} rad")

        order = np.argsort(G_test[:, 2])
        ref = np.argmin(np.abs(G_test[:, 2] - np.median(G_fit[:, 2])))
        top = order[-1]
        breaks = np.mean(np.diff(wrap_pi(th_test[order, 2])) < -1e-12)
        check("6 copula: no order breaks modulo pi", breaks == 0, f"breaks = {breaks:.3f}")
        if d > 0:
            print("   encoding                 order breaks mod pi   fidelity(typical, most extreme)")
            rows = [("copula", th_test[:, 2])] + [(f"pi*tanh, gamma={g}", legacy_angles(G_fit, G_test, g)[:, 2])
                                                  for g in (0.1, 1.0, 6.75)]
            for name, th in rows:
                br = np.mean(np.diff(wrap_pi(th[order])) < -1e-12)
                print(f"   {name:22s}   {br:8.3f}             {np.cos(th[top] - th[ref]) ** 2:8.3f}")

        rows_ = np.vstack([enc.transform(G_test[i:i + 1]) for i in range(0, len(G_test), 37)])
        check("7 row-wise transform", np.allclose(rows_, th_test[::37], rtol=0, atol=1e-14))

        span = (th_test.max(0) - th_test.min(0)).max()
        check("8 max pairwise |dtheta| within pi/2", span <= np.pi / 2 + 1e-12, f"max span = {span:.4f}")

        m = G_test[:, 2] > enc.nodes_[2][0][-1]
        print(f"   node 2: {m.sum()} windows above baseline max -> {len(np.unique(th_test[m, 2]))} distinct angles")


def supernode_signals(enc, X):
    if hasattr(enc, "supernode_signals"):
        return enc.supernode_signals(X)
    G = enc._to_branches((enc._impute(X) - enc.f_mu_) / enc.f_sd_)
    return (G - enc.g_mu_) / enc.g_sd_


def run_real(data_dir, dataset, modality, tail_reserve, seed, onboard_minutes=0.0):
    """Label-free: uses only BASE windows inside each training fold (fit vs calibration subjects)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    import qad_core as C

    if onboard_minutes > 0 and (dataset != "wesad" or modality not in ("hrv", "resp")):
        print(f"\n[skip] mode P is pre-specified for WESAD HRV and RESP only; {dataset}/{modality} not run")
        return
    cfg = C.Config(data_dir=data_dir, dataset=dataset, modality=modality, seed=seed,
                   onboard_minutes=onboard_minutes).finalize()
    X, feats, y, subj = C.load_dataset(cfg)
    onboard = np.zeros(len(X), bool)
    if onboard_minutes > 0:
        X, onboard = C.personalise(X, y, subj, cfg)       # centre on each subject's first N minutes of rest
    suffix = f"_P{onboard_minutes:g}" if onboard_minutes > 0 else ""
    mode = f"mode P ({onboard_minutes:g} min onboarding)" if onboard_minutes > 0 else "subject-independent"

    scale, recs, pf, pc, branches = np.pi / 4, [], [], [], None
    for s in np.unique(subj):
        rng = np.random.default_rng(seed + int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16) % 10000)
        train = (subj != s) & (y == "BASE")
        cal_subj = list(C._subject_split(subj[train], cfg.cal_frac, rng))
        fit_idx = np.where(train & ~np.isin(subj, cal_subj))[0]
        cal_idx = np.where(train & np.isin(subj, cal_subj) & ~onboard)[0]   # new person: onboarding windows unseen
        if len(fit_idx) < 10 or len(cal_idx) < 10:
            continue
        fit_idx, cal_idx = C._cap(fit_idx, cfg.fit_cap, rng), C._cap(cal_idx, cfg.cal_cap, rng)
        enc = C.SuperNodeEncoder(feats, cfg).fit(X[fit_idx])
        branches = enc.branches
        G_fit, G_cal = supernode_signals(enc, X[fit_idx]), supernode_signals(enc, X[cal_idx])
        cop = CopulaAngleEncoder(scale, tail_reserve).fit(G_fit)
        th_fit, th_cal = cop.transform(G_fit), cop.transform(G_cal)
        legacy = np.pi * np.tanh(0.1 * G_cal)
        for j, b in enumerate(branches):
            v = cop.nodes_[j][0]
            recs.append(dict(fold=s, node=b,
                             out_of_range=np.mean((G_cal[:, j] < v[0]) | (G_cal[:, j] > v[-1])),
                             ks_fit_vs_cal=stats.ks_2samp(th_fit[:, j], th_cal[:, j]).statistic,
                             legacy_alias_zone=np.mean(np.abs(legacy[:, j]) > np.pi / 2)))
        pf.append(th_fit)
        pc.append(th_cal)

    summary = pd.DataFrame(recs).groupby("node", sort=False)[
        ["out_of_range", "ks_fit_vs_cal", "legacy_alias_zone"]].mean()
    print(f"\n=== {dataset}/{modality}, {mode}: calibration-subject vs fit-subject baselines (mean over folds) ===")
    print(f"    features used ({len(feats)}): {', '.join(feats)}")
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))
    os.makedirs("Output", exist_ok=True)
    summary.to_csv(os.path.join("Output", f"shift_{dataset}_{modality}{suffix}.csv"))

    F, Cc = np.vstack(pf), np.vstack(pc)
    Q, ncol = F.shape[1], 3
    nrow = int(np.ceil(Q / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    bins = np.linspace(-scale, scale, 41)
    for j, ax in enumerate(axes.flat):
        if j >= Q:
            ax.axis("off")
            continue
        ax.hist(F[:, j], bins, density=True, alpha=0.6, label="fit subjects")
        ax.hist(Cc[:, j], bins, density=True, alpha=0.6, label="calibration subjects")
        if tail_reserve > 0:
            for x in (-scale * (1 - tail_reserve), scale * (1 - tail_reserve)):
                ax.axvline(x, ls="--", lw=1, color="gray")
        ax.set_title(f"{branches[j]} (out of range {summary.loc[branches[j], 'out_of_range']:.1%})", fontsize=9)
        ax.set_xlabel("theta (rad)", fontsize=8)
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Copula angles on baseline windows, {dataset}/{modality}, {mode} (dashed = tail band)", fontsize=10)
    fig.tight_layout()
    path = f"copula_diag_{dataset}_{modality}{suffix}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--all-cells", action="store_true", help="wesad resp/eda/hrv + swell hrv/eda")
    ap.add_argument("--data-dir", default="Dataset")
    ap.add_argument("--dataset", default="wesad")
    ap.add_argument("--modality", default="resp")
    ap.add_argument("--tail-reserve", type=float, default=0.2)
    ap.add_argument("--onboard-minutes", type=float, default=0.0, help="mode P diagnostic (WESAD only)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not a.skip_synthetic:
        run_synthetic()
        print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")

    if a.real:
        cells = ([("wesad", "resp"), ("wesad", "eda"), ("wesad", "hrv"), ("swell", "hrv"), ("swell", "eda")]
                 if a.all_cells else [(a.dataset, a.modality)])
        present = [(ds, m) for ds, m in cells if os.path.exists(os.path.join(a.data_dir, f"{ds}_{m}.csv"))]
        missing = [f"{ds}_{m}.csv" for ds, m in cells if (ds, m) not in present]
        if missing:
            print(f"\n[skip] not found in '{os.path.abspath(a.data_dir)}': {missing}")
        if not present:
            raise SystemExit("No feature CSVs found. Pass --data-dir <folder with them>.")
        for ds, m in present:
            run_real(a.data_dir, ds, m, a.tail_reserve, a.seed, a.onboard_minutes) 