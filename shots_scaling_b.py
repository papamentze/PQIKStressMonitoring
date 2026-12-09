#!/usr/bin/env python
"""shots_scaling_b.py (part B) - reference gaps vs shot noise: why fidelity Q-IK needs far more shots than PQ-IK.

The gap model (Eq. 7 of the paper) compares shots S with the gap d_k between the best and second-best reference similarity.
A reference assignment flips when the shot noise on that gap is comparable to the gap:
    P(flip) ~ Phi(-z1 * sqrt(S)),   z1 = d_k / s_k,   s_k = noise SD of the gap at one shot,
so the flip probability depends on S * d_k^2 / s_k^2 (two-candidate approximation).

For seed 42 and every LOSO fold this script
  1. rebuilds the fold as run_fold does up to the encoder (same subject split, same fit/cal caps),
  2. draws the noisy-run caps (200 fit, 200 cal, 220 test) and the isolation references with a separate
     generator: a distribution-level replica of the pipeline run, not the same draws,
  3. computes the exact noisy similarities without shots (fidelity: Tr[rho rho'] read by the SWAP test;
     PQ-IK: noisy <X>, <Y> with readout scaling, baseline-standardised),
  4. predicts the share of test-window reference assignments flipped at each S from the gaps,
  5. runs R Monte Carlo shot replicates per S (exact binomial shots, independent streams) and recomputes
     the isolation scores, conformal p-values and AUROC exactly as the pipeline does.
Writes Output/shots_scaling/{partB_raw.csv, partB_summary.csv, partB_gaps.csv, partB_shots.png/.pdf}.
Run:  python shots_scaling_b.py --jobs 3      (roughly 15-60 minutes; --reps sets R, default 10)
"""
import argparse
import hashlib
import os
import time
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import qad_core as qc

SHOTS = [256, 1024, 4096, 8192]
SEED = 42
OUT = os.path.join("Output", "shots_scaling")
KERNELS = ("IK", "PQIK")
NAMES = {"IK": "fidelity Q-IK", "PQIK": "PQ-IK"}
COLORS = {"IK": "#d62728", "PQIK": "#1f77b4"}


def fold_setup(s, X, feats, y_state, subjects, cfg):
    """Rebuild the fold as run_fold does up to the encoder; draw the noisy caps and references separately."""
    rng = np.random.default_rng(cfg.seed + int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16) % 10000)
    is_test = subjects == s
    train_mask = (~is_test) & (y_state == "BASE")
    cal_subj = qc._subject_split(subjects[train_mask], cfg.cal_frac, rng)
    fit_idx = np.where(train_mask & ~np.isin(subjects, list(cal_subj)))[0]
    cal_idx = np.where(train_mask & np.isin(subjects, list(cal_subj)))[0]
    test_idx = np.where(is_test)[0]
    if len(fit_idx) < 10 or len(cal_idx) < 10 or len(test_idx) < 5:
        return None
    fit_idx = qc._cap(fit_idx, cfg.fit_cap, rng)
    cal_idx = qc._cap(cal_idx, cfg.cal_cap, rng)
    enc = qc.SuperNodeEncoder(feats, cfg).fit(X[fit_idx])

    r2 = np.random.default_rng([SEED, zlib.crc32(str(s).encode()), 1])
    f_idx = qc._cap(fit_idx, cfg.noisy_fit_cap, r2)
    c_idx = qc._cap(cal_idx, cfg.noisy_fit_cap, r2)
    keep = np.sort(qc._cap(np.arange(len(test_idx)), 220, r2))
    t_idx = test_idx[keep]
    st = y_state[t_idx]
    det = np.isin(st, ["BASE", "STRESS"])
    y_det = (st[det] == "STRESS").astype(int)
    if len(np.unique(y_det)) < 2:
        return None
    th = {"f": enc.transform_angles(X[f_idx]), "c": enc.transform_angles(X[c_idx]),
          "t": enc.transform_angles(X[t_idx])}
    n_fit = len(f_idx)
    psi_set = tuple(sorted({max(2, min(int(p), n_fit)) for p in cfg.iso_psi_set}))
    refs = {psi: [r2.choice(n_fit, size=psi, replace=False) for _ in range(cfg.iso_t)] for psi in psi_set}
    return dict(Qn=len(enc.branches), th=th, det=det, y_det=y_det, refs=refs, psi_set=psi_set)


def iso_scores(FF, CF, TF, refs, psi_set, t):
    """Same multi-psi IDK scoring as qad_core.isolation_kernel_scores; also returns the test cells."""
    n_fit = FF.shape[0]
    acc_c, acc_t, cells_t = np.zeros(CF.shape[0]), np.zeros(TF.shape[0]), {}
    for psi in psi_set:
        cf = np.empty((t, n_fit), np.int64)
        cc = np.empty((t, CF.shape[0]), np.int64)
        ct = np.empty((t, TF.shape[0]), np.int64)
        for m in range(t):
            R = refs[psi][m]
            cf[m], cc[m], ct[m] = qc._iso_cells(FF, R), qc._iso_cells(CF, R), qc._iso_cells(TF, R)
        a_fit = qc._iso_idk_anomaly(cf, cf, psi)
        mu, sd = float(a_fit.mean()), float(a_fit.std()) + 1e-9
        acc_c += (qc._iso_idk_anomaly(cf, cc, psi) - mu) / sd
        acc_t += (qc._iso_idk_anomaly(cf, ct, psi) - mu) / sd
        cells_t[psi] = ct
    n = len(psi_set)
    return acc_c / n, acc_t / n, cells_t


def auroc(a_cal, a_test, det, y_det):
    _, pi = qc.conformal_pvalues(a_cal, a_test)
    return qc.ranking_metrics(pi[det], y_det)["auroc"]


def pq_standardise(Mf, Mc, Mt):
    mu, sd = Mf.mean(0), Mf.std(0)
    sd[sd == 0] = 1.0
    return (Mf - mu) / sd, (Mc - mu) / sd, (Mt - mu) / sd, sd


def shots_M(M, S, rng):
    return 2.0 * rng.binomial(S, np.clip((1.0 + M) / 2.0, 0.0, 1.0)) / S - 1.0


def shots_K(P0, S, rng):
    return np.abs(2.0 * rng.binomial(S, P0) / S - 1.0)


def z_fidelity(Kt, P0t, refs, psi_set, t):
    """Gap between the two most similar references over its shot-noise SD at one shot."""
    out, rows = [], np.arange(Kt.shape[0])
    for psi in psi_set:
        for m in range(t):
            R = refs[psi][m]
            v, p = Kt[:, R], P0t[:, R]
            o = np.argsort(-v, axis=1)[:, :2]
            gap = v[rows, o[:, 0]] - v[rows, o[:, 1]]
            p1, p2 = p[rows, o[:, 0]], p[rows, o[:, 1]]
            var1 = 4.0 * (p1 * (1 - p1) + p2 * (1 - p2))
            out.append(gap / np.sqrt(np.maximum(var1, 1e-12)))
    return np.concatenate(out)


def z_projected(Zt, Zf, vt, vf, refs, psi_set, t):
    """Gap in squared distance between the two nearest references over its shot-noise SD at one shot."""
    out, rows = [], np.arange(Zt.shape[0])
    sq = -qc._iso_neg_sqdist(Zt, Zf)
    for psi in psi_set:
        for m in range(t):
            R = refs[psi][m]
            v = sq[:, R]
            o = np.argsort(v, axis=1)[:, :2]
            j1, j2 = R[o[:, 0]], R[o[:, 1]]
            gap = v[rows, o[:, 1]] - v[rows, o[:, 0]]
            r1, r2 = Zf[j1], Zf[j2]
            var1 = 4.0 * (((r1 - r2) ** 2 * vt).sum(1) + ((Zt - r1) ** 2 * vf[j1]).sum(1)
                          + ((Zt - r2) ** 2 * vf[j2]).sum(1))
            out.append(gap / np.sqrt(np.maximum(var1, 1e-12)))
    return np.concatenate(out)


def fold_job(cell, s, X, feats, y_state, subjects, reps):
    cfg = qc.Config(dataset="wesad", modality=cell, noisy=True, seed=SEED).finalize()
    fs = fold_setup(s, X, feats, y_state, subjects, cfg)
    if fs is None:
        return [], []
    th, det, y_det, refs, psi_set, Qn = fs["th"], fs["det"], fs["y_det"], fs["refs"], fs["psi_set"], fs["Qn"]
    t, p = cfg.iso_t, float(cfg.readout_err)
    key = zlib.crc32(str(s).encode())
    mc = np.random.default_rng([SEED, key, 2])
    zsub = np.random.default_rng([SEED, key, 3])
    rows, zrows = [], []

    for fmap in cfg.maps:
        qk = qc.QuantumKernel(cfg, feature_map=fmap, noisy=True, n_qubits=Qn)
        E = {k: qk._embed(v) for k, v in th.items()}
        P0 = {k: np.clip(p + (1 - 2 * p) * (1 + qk._overlap(E[k], E["f"])) / 2, 0, 1) for k in th}
        K0 = {k: np.abs(2 * P0[k] - 1) for k in th}
        pr = qc.ProjectedReadout(cfg, fmap, True, Qn)
        M0 = {k: pr.measure(v, None) for k, v in th.items()}
        Zf0, Zc0, Zt0, sd0 = pq_standardise(M0["f"], M0["c"], M0["t"])

        ac, at, cells0_ik = iso_scores(K0["f"], K0["c"], K0["t"], refs, psi_set, t)
        base = {"IK": auroc(ac, at, det, y_det)}
        ac, at, cells0_pq = iso_scores(qc._iso_neg_sqdist(Zf0, Zf0), qc._iso_neg_sqdist(Zc0, Zf0),
                                       qc._iso_neg_sqdist(Zt0, Zf0), refs, psi_set, t)
        base["PQIK"] = auroc(ac, at, det, y_det)

        z = {"IK": z_fidelity(K0["t"], P0["t"], refs, psi_set, t),
             "PQIK": z_projected(Zt0, Zf0, (1 - M0["t"] ** 2) / sd0 ** 2, (1 - M0["f"] ** 2) / sd0 ** 2,
                                 refs, psi_set, t)}
        for kern in KERNELS:
            zz = z[kern]
            pick = zsub.choice(len(zz), size=min(20000, len(zz)), replace=False)
            zrows.append(dict(cell=cell, subject=s, fmap=fmap, kernel=kern, z=zz[pick]))
            for S in SHOTS:
                rows.append(dict(cell=cell, subject=s, fmap=fmap, kernel=kern, S=S, rep=-1,
                                 auroc0=base[kern], auroc=np.nan, flip_mc=np.nan,
                                 flip_pred=float(norm.cdf(-zz * np.sqrt(S)).mean())))

        for S in SHOTS:
            for r in range(reps):
                K = {k: shots_K(P0[k], S, mc) for k in th}
                ac, at, cells = iso_scores(K["f"], K["c"], K["t"], refs, psi_set, t)
                flip = float(np.mean([np.mean(cells[q] != cells0_ik[q]) for q in psi_set]))
                rows.append(dict(cell=cell, subject=s, fmap=fmap, kernel="IK", S=S, rep=r, auroc0=base["IK"],
                                 auroc=auroc(ac, at, det, y_det), flip_mc=flip, flip_pred=np.nan))
                M = {k: shots_M(M0[k], S, mc) for k in th}
                Zf, Zc, Zt, _ = pq_standardise(M["f"], M["c"], M["t"])
                ac, at, cells = iso_scores(qc._iso_neg_sqdist(Zf, Zf), qc._iso_neg_sqdist(Zc, Zf),
                                           qc._iso_neg_sqdist(Zt, Zf), refs, psi_set, t)
                flip = float(np.mean([np.mean(cells[q] != cells0_pq[q]) for q in psi_set]))
                rows.append(dict(cell=cell, subject=s, fmap=fmap, kernel="PQIK", S=S, rep=r, auroc0=base["PQIK"],
                                 auroc=auroc(ac, at, det, y_det), flip_mc=flip, flip_pred=np.nan))
    return rows, zrows


def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    b = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def plot(summ, cells, path):
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, len(cells), figsize=(7.16, 5.8), squeeze=False)
    for j, cell in enumerate(cells):
        name = {"resp": "WESAD RESP", "eda": "WESAD EDA"}.get(cell, cell)
        ax = axes[0, j]
        for kern in KERNELS:
            for fmap, ls, filled in (("entangle", "-", True), ("shallow", "--", False)):
                r = summ[(summ.cell == cell) & (summ.kernel == kern) & (summ.fmap == fmap)].sort_values("S")
                if r.empty:
                    continue
                ax.plot(r.S, r.flip_pred, ls=ls, color=COLORS[kern],
                        label=f"{NAMES[kern]} {fmap}: predicted from gaps")
                ax.plot(r.S, r.flip_mc, ls="none", marker="o", color=COLORS[kern],
                        mfc=COLORS[kern] if filled else "white", label=f"{NAMES[kern]} {fmap}: Monte Carlo")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"({'ab'[j]}) {name}: assignments flipped", loc="left")
        ax.set_xlabel("shots per circuit")
        ax.set_ylabel("share of test assignments flipped")
        ax = axes[1, j]
        for kern in KERNELS:
            r = summ[(summ.cell == cell) & (summ.kernel == kern) & (summ.fmap == "entangle")].sort_values("S")
            if r.empty:
                continue
            ax.plot(r.S, r.rms_mc, ls="-", color=COLORS[kern],
                    label=f"{NAMES[kern]} entangling: Monte Carlo expectation")
            if "rms_obs" in r.columns:
                ax.plot(r.S, r.rms_obs, ls="none", marker="s", mfc="white", color=COLORS[kern],
                        label=f"{NAMES[kern]} entangling: observed (part A)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"({'cd'[j]}) {name}: RMS AUROC shot effect", loc="left")
        ax.set_xlabel("shots per circuit")
        ax.set_ylabel("RMS AUROC change over subjects")
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(path + ".png", dpi=200)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="+", default=["resp", "eda"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.jobs > 1:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(v, "1")

    t0, all_rows, all_z = time.time(), [], []
    for cell in args.cells:
        cfg = qc.Config(dataset="wesad", modality=cell, noisy=True, seed=SEED).finalize()
        print(f"[{cell}] noise: depol_1q={cfg.depol_1q} depol_2q={cfg.depol_2q} amp={cfg.amp_damp} "
              f"phase={cfg.phase_damp} readout={cfg.readout_err}; reps={args.reps}; jobs={args.jobs}", flush=True)
        X, feats, y_state, subjects = qc.load_dataset(cfg)
        subs = list(np.unique(subjects))
        if args.jobs > 1:
            res = Parallel(n_jobs=args.jobs, backend="loky")(
                delayed(fold_job)(cell, s, X, feats, y_state, subjects, args.reps) for s in subs)
        else:
            res = []
            for i, s in enumerate(subs):
                res.append(fold_job(cell, s, X, feats, y_state, subjects, args.reps))
                print(f"  [{cell}] fold {i + 1}/{len(subs)} ({s}) [{time.time() - t0:.0f}s]", flush=True)
        for r, z in res:
            all_rows += r
            all_z += z
        print(f"[{cell}] done [{time.time() - t0:.0f}s]", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT, "partB_raw.csv"), index=False)
    g = ["cell", "fmap", "kernel", "S"]
    mc = df[df.rep >= 0].copy()
    mc["d"] = mc.auroc - mc.auroc0
    summ = (mc.groupby(g)
              .agg(flip_mc=("flip_mc", "mean"), bias_mc=("d", "mean"),
                   rms_mc=("d", lambda v: float(np.sqrt(np.mean(np.square(v))))), auroc0=("auroc0", "mean"))
              .reset_index())
    summ = summ.merge(df[df.rep < 0].groupby(g)["flip_pred"].mean().reset_index(), on=g)
    subj = mc.groupby(g + ["subject"])["d"].mean().reset_index()
    ci_rows = []
    for k, gg in subj.groupby(g):
        lo, hi = boot_ci(gg["d"].values)
        ci_rows.append(dict(zip(g, k), bias_lo=lo, bias_hi=hi))
    summ = summ.merge(pd.DataFrame(ci_rows), on=g)
    obs_path = os.path.join(OUT, "shots_scaling.csv")
    if os.path.exists(obs_path):
        obs = pd.read_csv(obs_path)
        obs = obs[obs.kind.isin(KERNELS)].rename(columns={"kind": "kernel", "shot_rms": "rms_obs",
                                                          "shot_mean": "bias_obs"})
        summ = summ.merge(obs[g + ["rms_obs", "bias_obs"]], on=g, how="left")
    summ.to_csv(os.path.join(OUT, "partB_summary.csv"), index=False)

    n_ref = qc.Config().noisy_fit_cap
    zall = pd.DataFrame(all_z)
    zr = []
    for (cell, fmap, kern), gg in zall.groupby(["cell", "fmap", "kernel"]):
        zz = np.concatenate(list(gg["z"].values))
        med, q10 = float(np.median(zz)), float(np.quantile(zz, 0.10))
        circ = 2 if kern == "PQIK" else n_ref
        s_med = (2 / med) ** 2 if med > 0 else np.inf
        s_q10 = (2 / q10) ** 2 if q10 > 0 else np.inf
        zr.append(dict(cell=cell, fmap=fmap, kernel=kern, z1_median=med, z1_q10=q10,
                       S_median_z2=s_med, S_q10_z2=s_q10, circuits_per_window=circ,
                       shots_per_window_q10=s_q10 * circ))
    zdf = pd.DataFrame(zr)
    zdf.to_csv(os.path.join(OUT, "partB_gaps.csv"), index=False)

    pd.set_option("display.width", 230)
    cols = ["cell", "fmap", "kernel", "S", "flip_pred", "flip_mc", "bias_mc", "bias_lo", "bias_hi",
            "bias_obs", "rms_mc", "rms_obs", "auroc0"]
    print("\nShots vs reference gaps (seed 42, distribution-level replica; Monte Carlo over shot draws)")
    print(summ[[c for c in cols if c in summ.columns]].round(4).to_string(index=False))
    print("\nGap ratio z1 = d_k / s_k at one shot; shots needed for z = 2 (flip probability about 2%)")
    print(zdf.round(4).to_string(index=False))

    print("\nSanity check: replica AUROC without shots vs pipeline noisy run (subject means)")
    for cell in args.cells:
        pth = os.path.join("Output", f"noisy_wesad_{cell}_s{SEED}", "perfold.csv")
        if not os.path.exists(pth):
            continue
        pf = pd.read_csv(pth)
        for fmap in ("shallow", "entangle"):
            for kern in KERNELS:
                pipe = pf[pf.arm == f"UQ:{fmap}:noisy:{kern}"]["auroc"].mean()
                rep = summ[(summ.cell == cell) & (summ.fmap == fmap) & (summ.kernel == kern)]["auroc0"].mean()
                print(f"  {cell:<4} {fmap:<8} {kern:<4}  pipeline {pipe:.3f}   replica {rep:.3f}")

    plot(summ, args.cells, os.path.join(OUT, "partB_shots"))
    print(f"\nsaved {os.path.join(OUT, 'partB_shots.png')}  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main() 