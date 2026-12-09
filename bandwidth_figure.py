#!/usr/bin/env python
"""bandwidth_figure.py - legacy pi*tanh(gamma*g) angle map vs the copula map (Fig. 4 of the paper). Descriptive.

Reads Output/gamma{g}_wesad_{cell}_s{seed}/perfold.csv (legacy map) and, for the same seeds,
Output/ms_wesad_{cell}_s{seed}/perfold.csv (copula map, main runs). Per arm: per-subject AUROC averaged over
seeds, then the mean over subjects with a t-based 95% CI.
From the fold encoders (pipeline code) it also computes the share of test windows with at least one qubit
past the half-period of the legacy map, |pi*tanh(gamma*g)| > pi/2, i.e. |g| > atanh(1/2)/gamma,
separately for baseline and stress windows. The copula map (|theta| <= pi/4) never aliases.
Writes Output/bandwidth/{bandwidth_auroc.csv, alias_share.csv, bandwidth_figure.png/.pdf}. About a minute.
"""
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import qad_core as qc

OUT = os.path.join("Output", "bandwidth")
ARMS = {"UQ:entangle:clean:PQIK": "PQ-IK (entangling)",
        "UQ:entangle:clean:IK": "fidelity Q-IK (entangling)",
        "UC:IK-matched": "Euclidean IK twin",
        "UC:IForest": "Isolation Forest"}
COLORS = {"UQ:entangle:clean:PQIK": "#1f77b4", "UQ:entangle:clean:IK": "#d62728",
          "UC:IK-matched": "#2ca02c", "UC:IForest": "#7f7f7f"}
RUN_RE = re.compile(r"^gamma([0-9.]+)_wesad_(resp|eda)_s(\d+)$")


def subject_means(files):
    pf = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    pf = pf[pf["arm"].isin(list(ARMS))]
    return pf.groupby(["arm", "subject"])["auroc"].mean().reset_index(), pf


def mean_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    m = float(v.mean()) if n else np.nan
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return m, m - h, m + h, n


def alias_share(cell, gammas, seeds):
    cfg0 = qc.Config(dataset="wesad", modality=cell).finalize()
    X, feats, y_state, subjects = qc.load_dataset(cfg0)
    thr = {g: np.arctanh(0.5) / g for g in gammas}
    rows = []
    for seed in seeds:
        cfg = qc.Config(dataset="wesad", modality=cell, seed=seed).finalize()
        for s in np.unique(subjects):
            rng = np.random.default_rng(cfg.seed + int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16) % 10000)
            is_test = subjects == s
            train = (~is_test) & (y_state == "BASE")
            cal = qc._subject_split(subjects[train], cfg.cal_frac, rng)
            fit_idx = qc._cap(np.where(train & ~np.isin(subjects, list(cal)))[0], cfg.fit_cap, rng)
            enc = qc.SuperNodeEncoder(feats, cfg).fit(X[fit_idx])
            G = np.abs(enc.supernode_signals(X[is_test]))
            st = y_state[is_test]
            for g in gammas:
                hit = (G > thr[g]).any(axis=1)
                for state in ("BASE", "STRESS"):
                    if (st == state).any():
                        rows.append(dict(cell=cell, seed=seed, subject=s, gamma=g, state=state,
                                         share=float(hit[st == state].mean())))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = {}
    for d in sorted(os.listdir("Output")):
        m = RUN_RE.match(d)
        if m and os.path.exists(os.path.join("Output", d, "perfold.csv")):
            runs.setdefault((m.group(2), float(m.group(1))), []).append(
                (int(m.group(3)), os.path.join("Output", d, "perfold.csv")))
    if not runs:
        sys.exit("[stop] no Output/gamma*_wesad_*_s*/perfold.csv found")
    cells = [c for c in ("resp", "eda") if any(k[0] == c for k in runs)]
    gammas = sorted({g for _, g in runs})

    rows, checks = [], []
    for (cell, g), lst in sorted(runs.items()):
        sm, pf = subject_means([f for _, f in lst])
        gsel = sorted(np.round(pf["gamma_sel"].dropna().unique(), 4).tolist())
        checks.append(f"  {cell} gamma={g:g}: seeds {sorted(s for s, _ in lst)}, gamma_sel in runs {gsel}")
        for arm in ARMS:
            mu, lo, hi, n = mean_ci(sm[sm.arm == arm]["auroc"])
            rows.append(dict(cell=cell, map="legacy tanh", gamma=g, arm=arm, n_seeds=len(lst), n=n,
                             auroc=mu, lo=lo, hi=hi))
    seeds_by_cell = {}
    for cell in cells:
        seeds = sorted({s for (c, _), lst in runs.items() if c == cell for s, _ in lst})
        seeds_by_cell[cell] = seeds
        files = [os.path.join("Output", f"ms_wesad_{cell}_s{s}", "perfold.csv") for s in seeds]
        files = [f for f in files if os.path.exists(f)]
        if not files:
            continue
        sm, _ = subject_means(files)
        for arm in ARMS:
            mu, lo, hi, n = mean_ci(sm[sm.arm == arm]["auroc"])
            rows.append(dict(cell=cell, map="copula", gamma=np.nan, arm=arm, n_seeds=len(files), n=n,
                             auroc=mu, lo=lo, hi=hi))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "bandwidth_auroc.csv"), index=False)

    alias = pd.concat([alias_share(c, gammas, seeds_by_cell[c]) for c in cells], ignore_index=True)
    alias_sum = alias.groupby(["cell", "gamma", "state"])["share"].mean().reset_index()
    alias_sum.to_csv(os.path.join(OUT, "alias_share.csv"), index=False)

    pd.set_option("display.width", 200)
    print("Legacy runs found (gamma_sel should equal gamma if bandwidth selection was off):")
    print("\n".join(checks))
    for cell in cells:
        r = res[res.cell == cell].copy()
        r["col"] = np.where(r["map"] == "copula", "copula", r["gamma"].map(lambda g: f"g={g:g}"))
        tab = r.pivot_table(index="arm", columns="col", values="auroc", sort=False)
        tab = tab[[c for c in [f"g={g:g}" for g in gammas] + ["copula"] if c in tab.columns]]
        print(f"\nWESAD {cell.upper()}: AUROC, subject mean over seeds {seeds_by_cell[cell]}")
        print(tab.rename(index=ARMS).round(3).to_string())
        a = alias_sum[alias_sum.cell == cell].pivot_table(index="state", columns="gamma", values="share")
        print(f"share of test windows with a qubit past |theta| = pi/2 (legacy map):")
        print(a.round(3).to_string())

    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(2, len(cells), figsize=(7.16, 5.6), squeeze=False, sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for j, cell in enumerate(cells):
        ax = axes[0, j]
        leg = res[(res.cell == cell) & (res["map"] == "legacy tanh")]
        cop = res[(res.cell == cell) & (res["map"] == "copula")]
        for arm, lab in ARMS.items():
            r = leg[leg.arm == arm].sort_values("gamma")
            ax.errorbar(r.gamma, r.auroc, yerr=[r.auroc - r.lo, r.hi - r.auroc], marker="o", ms=4, capsize=2,
                        color=COLORS[arm], label=f"{lab}, legacy map")
            c = cop[cop.arm == arm]
            if len(c):
                ax.axhline(float(c.auroc.iloc[0]), color=COLORS[arm], ls=":", lw=1,
                           label=f"{lab}, copula map")
        ax.axhline(0.5, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_ylabel("AUROC (subject mean, 95% CI)")
        ax.set_title(f"({'ab'[j]}) WESAD {cell.upper()}", loc="left")
        ax2 = axes[1, j]
        a = alias_sum[alias_sum.cell == cell]
        for state, ls, lab in (("STRESS", "-", "stress windows"), ("BASE", "--", "baseline windows")):
            r = a[a.state == state].sort_values("gamma")
            ax2.plot(r.gamma, r.share, ls=ls, marker="o", ms=3, color="k", label=lab)
        ax2.set_ylim(0, 1)
        ax2.set_xscale("log")
        ax2.set_xticks(gammas)
        ax2.set_xticklabels([f"{g:g}" for g in gammas])
        ax2.set_xlabel("legacy bandwidth γ")
        ax2.set_ylabel("share past π/2")
        ax2.set_title(f"({'cd'[j]}) test windows with a qubit past |θ| = π/2", loc="left")
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    names = list(ARMS.values())
    order = sorted(range(len(l0)), key=lambda i: (names.index(l0[i].rsplit(",", 1)[0]), "copula" in l0[i]))
    fig.legend([h0[i] for i in order], [l0[i] for i in order], loc="lower center", ncol=4,
               frameon=False, fontsize=6.5)
    axes[1, 0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout(rect=(0, 0.09, 1, 1)) 
    fig.savefig(os.path.join(OUT, "bandwidth_figure.png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "bandwidth_figure.pdf"), bbox_inches="tight")
    print(f"\nsaved {os.path.join(OUT, 'bandwidth_figure.png')}")


if __name__ == "__main__":
    main()