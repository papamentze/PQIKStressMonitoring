#!/usr/bin/env python
"""shots_scaling.py (part A) - how finite shots move PQ-IK and fidelity Q-IK. Descriptive (Section V-C and Table III of the paper).

Inputs (seed 42): Output/shots{S}_wesad_{cell}_s42/perfold.csv for S in 256, 1024, 4096, 8192
                  Output/noisy_wesad_{cell}_s42/perfold.csv (same noise, no shots)
For every quantum arm a and subject i:
    shot effect   d_S(a,i) = AUROC_S(a,i) - AUROC_noshots(a,i)               (shots only)
    total effect  t_S(a,i) = AUROC_S(a,i) - AUROC_S(cleancap twin of a, i)   (noise + shots, same run)
Reports per S: mean, RMS and max |.| over subjects (bootstrap CI for RMS); the log-log slope of
RMS vs S with a subject-bootstrap 95% CI; shots per test window; and an RNG alignment check
(cleancap arms should be identical across runs if shot sampling does not shift the random stream).
Writes Output/shots_scaling/{shots_scaling.csv, slopes.csv, rng_check.csv, shots_scaling.png/.pdf}.
Runs in seconds.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHOTS = [256, 1024, 4096, 8192]
CELLS = ["resp", "eda"]
SEED = 42
N_BOOT = 2000
OUT = os.path.join("Output", "shots_scaling")
ARM_PAT = r"^UQ:(shallow|entangle):(clean|cleancap|noisy):(IK|PQIK|KME|OCSVM)$"
ARM_RE = re.compile(ARM_PAT)
STYLE = {
    ("entangle", "PQIK"): dict(color="#1f77b4", marker="o", ls="-", label="PQ-IK entangling"),
    ("shallow", "PQIK"): dict(color="#1f77b4", marker="o", ls="--", mfc="white", label="PQ-IK shallow"),
    ("entangle", "IK"): dict(color="#d62728", marker="s", ls="-", label="fidelity Q-IK entangling"),
    ("shallow", "IK"): dict(color="#d62728", marker="s", ls="--", mfc="white", label="fidelity Q-IK shallow"),
}


def load(path):
    if not os.path.exists(path):
        sys.exit(f"[stop] missing {path}")
    return pd.read_csv(path)


def auroc_table(pf):
    q = pf[pf["arm"].str.match(ARM_PAT)]
    return q.pivot_table(index="subject", columns="arm", values="auroc")


def rms(m, axis=0):
    return np.sqrt((np.asarray(m) ** 2).mean(axis=axis))


def boot_rms_ci(d, rng):
    d = np.asarray(d)
    bs = [rms(d[rng.integers(0, len(d), len(d))]) for _ in range(N_BOOT)]
    return np.percentile(bs, [2.5, 97.5])


def slope_ci(M, rng):
    x = np.log(SHOTS)

    def slope(m):
        r = rms(m, axis=0)
        return np.nan if np.any(r <= 0) else np.polyfit(x, np.log(r), 1)[0]

    est = slope(M)
    bs = np.array([slope(M[rng.integers(0, len(M), len(M))]) for _ in range(N_BOOT)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return est, lo, hi


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, slope_rows, rng_rows = [], [], []

    for cell in CELLS:
        base = load(os.path.join("Output", f"noisy_wesad_{cell}_s{SEED}", "perfold.csv"))
        A0 = auroc_table(base)
        noisy_arms = [a for a in A0.columns if ":noisy:" in a]
        if not noisy_arms:
            sys.exit(f"[stop] no ':noisy:' arms in noisy_wesad_{cell}_s{SEED}; quantum arms: {list(A0.columns)}")
        nfit = base[base["arm"].isin(noisy_arms)].groupby("arm")["n_fit"].median()
        per_subject = {a: {} for a in noisy_arms}

        for S in SHOTS:
            pf = load(os.path.join("Output", f"shots{S}_wesad_{cell}_s{SEED}", "perfold.csv"))
            A = auroc_table(pf)
            missing = [a for a in noisy_arms if a not in A.columns]
            if len(missing) == len(noisy_arms):
                sys.exit(f"[stop] shots{S}_wesad_{cell}: none of the noisy arms found; arms: {list(A.columns)}")
            for a in [c for c in A0.columns if ":cleancap:" in c and c in A.columns]:
                both = pd.concat([A[a], A0[a]], axis=1).dropna()
                rng_rows.append(dict(cell=cell, S=S, arm=a,
                                     max_abs_diff=float((both.iloc[:, 0] - both.iloc[:, 1]).abs().max())))
            for a in noisy_arms:
                if a not in A.columns:
                    continue
                fmap, _, kind = ARM_RE.match(a).groups()
                d = (A[a] - A0[a]).dropna()
                per_subject[a][S] = d
                twin = a.replace(":noisy:", ":cleancap:")
                t = (A[a] - A[twin]).dropna() if twin in A.columns else pd.Series(dtype=float)
                circ = 2.0 if kind == "PQIK" else float(nfit.get(a, np.nan))
                lo, hi = boot_rms_ci(d.values, rng)
                rows.append(dict(cell=cell, S=S, arm=a, fmap=fmap, kind=kind, n=len(d),
                                 shot_mean=d.mean(), shot_rms=rms(d.values), rms_lo=lo, rms_hi=hi,
                                 shot_max=d.abs().max(),
                                 total_mean=t.mean() if len(t) else np.nan,
                                 total_max=t.abs().max() if len(t) else np.nan,
                                 circuits_per_window=circ, shots_per_window=circ * S))

        for a, byS in per_subject.items():
            if len(byS) != len(SHOTS):
                continue
            M = pd.concat([byS[S] for S in SHOTS], axis=1).dropna().values
            est, lo, hi = slope_ci(M, rng)
            fmap, _, kind = ARM_RE.match(a).groups()
            slope_rows.append(dict(cell=cell, arm=a, fmap=fmap, kind=kind, n=len(M),
                                   slope=est, slope_lo=lo, slope_hi=hi))

    res = pd.DataFrame(rows)
    slopes = pd.DataFrame(slope_rows)
    rngc = pd.DataFrame(rng_rows)
    res.to_csv(os.path.join(OUT, "shots_scaling.csv"), index=False)
    slopes.to_csv(os.path.join(OUT, "slopes.csv"), index=False)
    rngc.to_csv(os.path.join(OUT, "rng_check.csv"), index=False)

    pd.set_option("display.width", 220)
    show = res[res.kind.isin(["IK", "PQIK"])][["cell", "arm", "S", "n", "shot_mean", "shot_rms",
                                               "rms_lo", "rms_hi", "shot_max", "total_max",
                                               "circuits_per_window", "shots_per_window"]]
    print("Shot effect = AUROC(shots S) - AUROC(same noise, no shots), seed 42")
    print(show.round(4).to_string(index=False))
    print("\nLog-log slope of RMS shot effect vs S (pure 1/sqrt(S) scaling would give -0.5)")
    print(slopes.round(3).to_string(index=False))
    print("\nRNG alignment check: largest |AUROC difference| of cleancap arms between shots run and no-shot run")
    if rngc.empty:
        print("  no cleancap arms in common - check not possible")
    else:
        print(rngc.groupby(["cell", "S"])["max_abs_diff"].max().to_string())
        print("  0 everywhere -> shot sampling does not shift the random stream before the cleancap arms")

    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.4))
    for j, cell in enumerate(CELLS):
        for (fmap, kind), style in STYLE.items():
            r = res[(res.cell == cell) & (res.fmap == fmap) & (res.kind == kind)].sort_values("S")
            if r.empty:
                continue
            yerr = [r.shot_rms - r.rms_lo, r.rms_hi - r.shot_rms]
            axes[0, j].errorbar(r.S, r.shot_rms, yerr=yerr, capsize=2, **style)
            axes[1, j].errorbar(r.shots_per_window, r.shot_rms, yerr=yerr, capsize=2, **style)
        ref = res[(res.cell == cell) & (res.fmap == "entangle") & (res.kind == "PQIK")].sort_values("S")
        if not ref.empty:
            r0 = ref.shot_rms.iloc[0]
            s = np.array(SHOTS, dtype=float)
            axes[0, j].plot(s, r0 * np.sqrt(SHOTS[0] / s), color="grey", ls=":", lw=1, label="1/√S reference")
        name = {"resp": "WESAD RESP", "eda": "WESAD EDA"}[cell]
        axes[0, j].set_title(f"({'ab'[j]}) {name}: shot effect vs shots", loc="left")
        axes[1, j].set_title(f"({'cd'[j]}) {name}: vs shots per test window", loc="left")
        axes[0, j].set_xscale("log", base=2)
        axes[1, j].set_xscale("log")
        for i in range(2):
            axes[i, j].set_yscale("log")
            axes[i, j].set_ylabel("RMS AUROC change over subjects")
        axes[0, j].set_xlabel("shots per circuit")
        axes[1, j].set_xlabel("shots per test window (circuits × shots)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "shots_scaling.png"), dpi=200)
    fig.savefig(os.path.join(OUT, "shots_scaling.pdf"))
    print(f"\nsaved {os.path.join(OUT, 'shots_scaling.png')}")


if __name__ == "__main__":
    main() 