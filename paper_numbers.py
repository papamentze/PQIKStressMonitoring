#!/usr/bin/env python
"""paper_numbers.py - every number in the paper, regenerated from the run outputs.

Writes
  Output/paper/numbers.tex   \input{numbers.tex} in the preamble, then \pn{key} prints the value;
                             a missing key prints as bold ??key
  Output/paper/numbers.csv   key, LaTeX value, raw value, source file (lookup and audit)
  Output/paper/primary_paired.png/.pdf   per-subject paired plot of the primary endpoint
Derived numbers: minimum detectable effect of the primary design (80% power, two-sided alpha 0.05, paired t),
subjects needed for the observed difference, and the invariance-check summary. Runs in seconds.
"""
import glob
import math
import os
import re

import numpy as np
import pandas as pd
from scipy import optimize, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("Output", "paper")
PQ, TWIN = "UQ:entangle:clean:PQIK", "UC:IK-matched"
MARGIN = 0.03

SPECS = [
    dict(src="Output/endpoints/endpoints.csv", prefix="ep", keys=["family", "cell", "metric", "contrast"],
         vals={"n": "int", "mean_diff": "sdiff", "ci95_lo": "sdiff", "ci95_hi": "sdiff", "ci90_lo": "sdiff",
               "ci90_hi": "sdiff", "p_two_sided": "p", "p_holm": "p", "p_tost": "p", "p_wilcoxon": "p",
               "verdict": "text"}),
    dict(src="Output/endpoints/summary_auroc.csv", prefix="auroc", keys=["arm"], vals="*", default="f3"),
    dict(src="Output/endpoints/summary_auprc.csv", prefix="auprc", keys=["arm"], vals="*", default="f3"),
    dict(src="Output/endpoints/detection_rate.csv", prefix="det", keys=["arm"],
         vals={"n_folds": "int", "detection_rate": "f3", "latency_median_windows": "f1",
               "latency_mean_windows": "f1", "latency_median_s": "int"}),
    dict(src="Output/negctrl/negctrl_noise_effect.csv", prefix="neg", keys=["control", "level", "fmap", "arm"],
         vals={"mean": "sdiff4", "ci90_lo": "sdiff4", "ci90_hi": "sdiff4", "wilcoxon_p": "p", "max_abs": "f3"}),
    dict(src="Output/noise_penalty/*/noise_penalty_*.csv", prefix="noise",
         keys=["{run}", "fmap", "arm", "quantity"],
         vals={"n": "int", "mean": "sdiff4", "ci90_lo": "sdiff4", "ci90_hi": "sdiff4", "wilcoxon_p": "p",
               "max_abs": "f3"}),
    dict(src="Output/shots_scaling/shots_scaling.csv", prefix="shots", keys=["cell", "arm", "S"],
         vals={"shot_mean": "sdiff4", "shot_rms": "f4", "rms_lo": "f4", "rms_hi": "f4", "shot_max": "f3",
               "total_max": "f3", "circuits_per_window": "int", "shots_per_window": "sci"}),
    dict(src="Output/shots_scaling/slopes.csv", prefix="slope", keys=["cell", "arm"],
         vals={"slope": "sf2", "slope_lo": "sf2", "slope_hi": "sf2"}),
    dict(src="Output/shots_scaling/partB_summary.csv", prefix="pb", keys=["cell", "fmap", "kernel", "S"],
         vals={"flip_pred": "f3", "flip_mc": "f3", "bias_mc": "sdiff3", "bias_lo": "sdiff3",
               "bias_hi": "sdiff3", "rms_mc": "f3", "rms_obs": "f3", "auroc0": "f3"}),
    dict(src="Output/shots_scaling/partB_gaps.csv", prefix="gap", keys=["cell", "fmap", "kernel"],
         vals={"z1_median": "f3", "z1_q10": "f4", "S_median_z2": "intk", "S_q10_z2": "intk",
               "circuits_per_window": "int", "shots_per_window_q10": "sci"}),
    dict(src="Output/bandwidth/bandwidth_auroc.csv", prefix="bw", keys=["cell", "map", "gamma", "arm"],
         vals={"auroc": "f3", "lo": "f3", "hi": "f3"}),
    dict(src="Output/bandwidth/alias_share.csv", prefix="alias", keys=["cell", "gamma", "state"],
         vals={"share": "pct0"}),
    dict(src="Output/tost_*/tost_verdict_*.csv", prefix="tost", keys=["{run}", "{stem}", "metric", "contrast"],
         vals={"mean_diff": "sdiff", "ci90_lo": "sdiff", "ci90_hi": "sdiff", "equiv_at_3pp": "text"}),
    dict(src="Output/*_multiseed/stability.csv", prefix="stab", keys=["{run}", "arm"],
         vals={"auroc_mean": "f3", "auprc_mean": "f3", "bacc_alpha_mean": "f3", "far_mean": "f3",
               "amuse_far_mean": "f3"}),
        dict(src="Output/shift_*.csv", prefix="shift", keys=["{stem}", "node"],
         vals={"out_of_range": "pct0", "ks_fit_vs_cal": "f3"}),
    dict(src="Output/bench/bench_inference.csv", prefix="bench", keys=["arm"], vals={"ms": "f2"}),
]


def slug(x):
    s = re.sub(r"[^a-z0-9]+", "-", str(x).lower()).strip("-")
    return s or "x"


def fmt(v, kind):
    if kind == "text":
        return str(v).replace("_", r"\_").replace("%", r"\%")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(v):
        return "--"
    if kind == "p":
        return r"\ensuremath{<0.001}" if v < 0.001 else f"{v:.3f}"
    if kind.startswith("sdiff"):
        d = int(kind[5:] or 3)
        return rf"\ensuremath{{{v:+.{d}f}}}"
    if kind.startswith("sf"):
        return rf"\ensuremath{{{v:+.{int(kind[2:])}f}}}"
    if kind.startswith("f"):
        return f"{v:.{int(kind[1:])}f}"
    if kind == "int":
        return f"{int(round(v))}"
    if kind == "intk":
        return f"{int(round(v)):,}".replace(",", "{,}")
    if kind == "sci":
        if v == 0:
            return "0"
        e = int(math.floor(math.log10(abs(v))))
        return rf"\ensuremath{{{v / 10 ** e:.1f}\times10^{{{e}}}}}"
    if kind == "pct0":
        return rf"{100 * v:.0f}\%"
    return str(v)


def collect():
    entries, missing, dups = {}, [], []
    for spec in SPECS:
        files = sorted(glob.glob(spec["src"]))
        if not files:
            missing.append(spec["src"])
            continue
        for f in files:
            df = pd.read_csv(f)
            run = os.path.basename(os.path.dirname(f))
            stem = os.path.splitext(os.path.basename(f))[0].replace("tost_verdict_", "")
            vals = spec["vals"]
            if vals == "*":
                vals = {c: spec["default"] for c in df.columns if c not in spec["keys"]}
            for _, r in df.iterrows():
                parts = [spec["prefix"]]
                for k in spec["keys"]:
                    parts.append(slug(run if k == "{run}" else stem if k == "{stem}" else r[k]))
                for col, kind in vals.items():
                    if col not in df.columns:
                        continue
                    key = "-".join(parts + [slug(col)])
                    if key in entries:
                        dups.append((key, entries[key][2], f))
                    entries[key] = (fmt(r[col], kind), r[col], f)
    return entries, missing, dups


def power_paired(delta, sd, n, alpha=0.05):
    """Power of the two-sided paired t-test for a true mean difference delta."""
    df = n - 1
    tc = stats.t.ppf(1 - alpha / 2, df)
    nc = delta / (sd / np.sqrt(n))
    if nc > 10:                      # power is 1 to machine precision; scipy's nct can return NaN here
        return 1.0
    p = stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
    return float(p) if np.isfinite(p) else 1.0


def derived(entries):
    def add(key, v, kind, src):
        entries[key] = (fmt(v, kind), v, src)

    files = sorted(glob.glob("Output/ms_wesad_resp_s*/perfold.csv"))
    pf = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    sm = pf[pf.arm.isin([PQ, TWIN])].groupby(["subject", "arm"])["auroc"].mean().unstack().dropna()
    d = sm[PQ] - sm[TWIN]
    n, mean, sd = len(d), float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    lo, hi = mean - tc * se, mean + tc * se
    mde = optimize.brentq(lambda x: power_paired(x, sd, n) - 0.80, 1e-9, 8.0 * se)
    n_need = next((k for k in range(5, 5001) if power_paired(abs(mean), sd, k) >= 0.80), np.nan)
    src = "ms_wesad_resp_s*/perfold.csv"
    for key, v, kind in (("prim-n", n, "int"), ("prim-sd", sd, "f3"), ("prim-se", se, "f4"),
                         ("prim-mde80", mde, "f3"), ("prim-nneeded80", n_need, "int"),
                         ("prim-nsubj-higher", int((d > 0).sum()), "int"),
                         ("prim-nsubj-lower", int((d < 0).sum()), "int"),
                         ("prim-largest-loss", float(d.min()), "sdiff"),
                         ("prim-largest-gain", float(d.max()), "sdiff")):
        add(key, v, kind, src)

    ep = pd.read_csv("Output/endpoints/endpoints.csv")
    prim = ep[ep["family"].astype(str).str.lower() == "primary"]
    if len(prim):
        r = prim.iloc[0]
        for key, col, kind in (("prim-diff", "mean_diff", "sdiff"), ("prim-ci95-lo", "ci95_lo", "sdiff"),
                               ("prim-ci95-hi", "ci95_hi", "sdiff"), ("prim-ci90-lo", "ci90_lo", "sdiff"),
                               ("prim-ci90-hi", "ci90_hi", "sdiff"), ("prim-p", "p_two_sided", "p"),
                               ("prim-pwilcoxon", "p_wilcoxon", "p"), ("prim-verdict", "verdict", "text")):
            add(key, r[col], kind, "endpoints.csv")
        print(f"primary cross-check: endpoints.csv {r['mean_diff']:+.4f} ({r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}) "
              f"| recomputed {mean:+.4f} ({lo:+.4f}, {hi:+.4f})")
    else:
        print("[warn] no 'primary' row in endpoints.csv")

    inv_path = "Output/invariance_check/invariance_check.csv"
    if os.path.exists(inv_path):
        inv = pd.read_csv(inv_path)
        conf = inv["confirmed"].astype(bool)
        add("inv-total", len(inv), "int", inv_path)
        add("inv-confirmed", int(conf.sum()), "int", inv_path)
        add("inv-ncases", inv["case"].nunique(), "int", inv_path)
        add("inv-max-invariant", float(inv.loc[inv.predicted == "INVARIANT", "max_abs_dz"].max()), "sci", inv_path)
        add("inv-min-breaks", float(inv.loc[inv.predicted == "BREAKS", "max_abs_dz"].min()), "f3", inv_path)

    dsv = "Output/deepsvdd_check.csv"
    if os.path.exists(dsv):
        cm = pd.read_csv(dsv).groupby(["cell", "subject"])[["auroc", "auprc"]].mean().groupby("cell").mean()
        for cell, r in cm.iterrows():
            add(f"dsvdd-auroc-{cell.replace('/', '-')}", r["auroc"], "f3", dsv)
            add(f"dsvdd-auprc-{cell.replace('/', '-')}", r["auprc"], "f3", dsv)
    for arm in (PQ, TWIN):
        add(f"carry-{slug(arm)}", int(pf.loc[pf.arm == arm, "latency"].isin([0, 1]).sum()), "int", src)
    if os.path.exists(inv_path):
        inv_b9 = pd.read_csv(inv_path)
        add("inv-b9-shallow-max", float(inv_b9.loc[(inv_b9["case"] == "B9") & (inv_b9["map"] == "shallow"),
                                                   "max_abs_dz"].max()), "f3", inv_path)
    s2 = pf[pf["subject"].astype(str) == "S2"].groupby("arm")["auroc"].mean()
    for arm in (PQ, TWIN):
        if arm in s2.index:
            add(f"s2-{slug(arm)}", float(s2[arm]), "f3", src)
    lrp = "Output/endpoints/latency_reset.csv"
    if os.path.exists(lrp):
        lr = pd.read_csv(lrp)
        for arm in (PQ, TWIN):
            g = lr[lr["arm"] == arm]["latency_reset"]
            add(f"latreset-{slug(arm)}-median", float(g.median()), "f1", lrp)
            add(f"latreset-{slug(arm)}-detection-rate", float(g.notna().mean()), "f3", lrp)
        a = lr[lr["arm"] == PQ].groupby("subject")["latency_reset"].mean()
        b = lr[lr["arm"] == TWIN].groupby("subject")["latency_reset"].mean()
        dl = (a - b).dropna()
        hh = stats.t.ppf(0.975, len(dl) - 1) * dl.std(ddof=1) / np.sqrt(len(dl))
        add("latreset-diff-mean", float(dl.mean()), "sdiff1", lrp)
        add("latreset-diff-ci95-lo", float(dl.mean() - hh), "sdiff1", lrp)
        add("latreset-diff-ci95-hi", float(dl.mean() + hh), "sdiff1", lrp)
    devp = "Output/device_noise/device_summary.csv"
    if os.path.exists(devp):
        for _, r in pd.read_csv(devp).iterrows():
            it, v = str(r["item"]), float(r["value"])
            kind = ("int" if it.startswith("ent-twoq") else "sdiff3" if "-mean-" in it
                    else "sci" if 0 < abs(v) < 1e-3 else "f3")
            add(f"dev-{it}", v, kind, devp)

    print(f"primary design: n = {n}, SD of differences = {sd:.3f}; minimum detectable effect (80% power) = "
          f"{mde:.3f}; subjects needed for the observed {mean:+.3f}: {n_need}")
    print(f"subjects with PQ-IK above / below the twin: {(d > 0).sum()} / {(d < 0).sum()}; "
          f"largest loss {d.min():+.3f}, largest gain {d.max():+.3f}")
    return sm, d, mean, lo, hi


def paired_plot(sm, d, mean, lo, hi, path):
    plt.rcParams.update({"font.size": 8})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw={"width_ratios": [1, 1.6]})
    for _, row in sm.iterrows():
        up = row[PQ] >= row[TWIN]
        a1.plot([0, 1], [row[TWIN], row[PQ]], "-o", ms=3, lw=0.8, alpha=0.85,
                color="#1f77b4" if up else "#d62728")
    a1.set_xticks([0, 1])
    a1.set_xticklabels(["Euclidean IK twin", "PQ-IK (entangling)"])
    a1.set_xlim(-0.3, 1.3)
    a1.set_ylabel("AUROC (mean over seeds)")
    a1.set_title("(a) per subject", loc="left")
    ds = d.sort_values()
    y = np.arange(len(ds))
    a2.axvspan(-MARGIN, MARGIN, color="0.9", label="±3 pp equivalence margin")
    a2.axvspan(lo, hi, color="#1f77b4", alpha=0.15, label="95% CI of the mean")
    a2.axvline(0, color="k", lw=0.6)
    a2.axvline(mean, color="k", ls="--", lw=0.8, label=f"mean {mean:+.3f}")
    a2.scatter(ds.values, y, s=14, zorder=3, color=["#1f77b4" if v >= 0 else "#d62728" for v in ds.values])
    a2.set_yticks(y)
    a2.set_yticklabels(ds.index, fontsize=6.5)
    a2.set_xlabel("AUROC difference, PQ-IK − Euclidean twin")
    a2.set_title("(b) per-subject differences (WESAD RESP)", loc="left")
    a2.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=200)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    entries, missing, dups = collect()
    sm, d, mean, lo, hi = derived(entries)
    paired_plot(sm, d, mean, lo, hi, os.path.join(OUT, "primary_paired"))

    tex = ["% generated by paper_numbers.py - do not edit by hand",
           r"\providecommand{\pn}[1]{\ifcsname pnum-#1\endcsname\csname pnum-#1\endcsname\else\textbf{??#1}\fi}"]
    tex += [rf"\expandafter\def\csname pnum-{k}\endcsname{{{entries[k][0]}}}" for k in sorted(entries)]
    with open(os.path.join(OUT, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    pd.DataFrame([(k, v[0], v[1], v[2]) for k, v in sorted(entries.items())],
                 columns=["key", "latex", "raw", "source"]).to_csv(os.path.join(OUT, "numbers.csv"), index=False)

    print(f"\n{len(entries)} numbers written to {os.path.join(OUT, 'numbers.tex')}")
    if dups:
        print(f"[warn] {len(dups)} keys were defined twice; the later source won. Examples:")
        for key, first, second in dups[:5]:
            print(f"   {key}\n      {first}\n      {second}")
    for m in missing:
        print(f"[missing source] {m}")
    print("\nkeys for the primary endpoint and the invariance check:")
    for k in sorted(entries):
        if k.startswith(("prim-", "inv-")):
            print(f"  \\pn{{{k}}} = {entries[k][0]}")
    print(f"\nsaved {os.path.join(OUT, 'primary_paired.png')}")


if __name__ == "__main__":
    main() 