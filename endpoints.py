"""
endpoints.py -- primary and secondary endpoints (Section IV-B of the paper) from the main runs.

Per subject, each metric is averaged over the 5 seeds; a contrast is arm A minus arm B, paired over subjects.
Primary: superiority if the 95% CI lies above 0; equivalence if the 90% CI lies within +-3 pp
(TOST); otherwise inconclusive.
Secondary: one Holm family, two-sided paired t-tests, all on WESAD RESP with the entangling map
except the same-contrast rows for the other four cells.
Exploratory rows are unadjusted. Wilcoxon signed-rank p-values are reported as a robustness check.

  python endpoints.py
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("Output", "endpoints")
MARGIN, ALPHA = 0.03, 0.05
CELLS = ["wesad/resp", "wesad/eda", "wesad/hrv", "swell/hrv", "swell/eda"]
PQ, PQS = "UQ:entangle:clean:PQIK", "UQ:shallow:clean:PQIK"
TWIN, TWINS = "UC:IK-matched", "UC:shallow-IK-matched"
FIDE, FIDS = "UQ:entangle:clean:IK", "UQ:shallow:clean:IK"
IFOREST = "UC:IForest"
FAR_COL = "far"  # must be the sustained false-alarm rate (debounce m = 3); change if your column differs
LATENCY_CANDIDATES = ("latency", "latency_s", "latency_min", "detection_latency", "delay")
SHORT = {PQ: "PQ-IK(ent)", PQS: "PQ-IK(sh)", TWIN: "Eucl-IK", TWINS: "Eucl-IK(sh)",
         FIDE: "Fid-IK(ent)", FIDS: "Fid-IK(sh)", IFOREST: "IForest"}
COLORS = {"primary": "#c0392b", "secondary": "#2c3e50", "exploratory": "#95a5a6"}

_raw = {}


def raw(cell):
    if cell not in _raw:
        ds, mod = cell.split("/")
        files = sorted(glob.glob(os.path.join("Output", f"ms_{ds}_{mod}_s*", "perfold.csv")))
        if not files:
            raise SystemExit(f"no main-run perfold.csv files for {cell}")
        _raw[cell] = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return _raw[cell]


def per_subject(cell, metric, arm):
    pf = raw(cell)
    if metric not in pf.columns:
        return None
    sub = pf[pf["arm"] == arm]
    return None if sub.empty else sub.groupby("subject")[metric].mean()


def contrast(x, y):
    d = (x - y).dropna()
    n = len(d)
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    t90, t95 = stats.t.ppf(0.95, n - 1), stats.t.ppf(0.975, n - 1)
    if se > 0:
        p2 = float(2 * stats.t.sf(abs(m) / se, n - 1))
        p_tost = float(max(stats.t.sf((m + MARGIN) / se, n - 1), stats.t.cdf((m - MARGIN) / se, n - 1)))
    else:
        p2 = 0.0 if m != 0 else 1.0
        p_tost = 0.0 if abs(m) < MARGIN else 1.0
    p_w = float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    return dict(n=n, mean_diff=m, ci95_lo=m - t95 * se, ci95_hi=m + t95 * se,
                ci90_lo=m - t90 * se, ci90_hi=m + t90 * se, p_two_sided=p2, p_tost=p_tost, p_wilcoxon=p_w)


def holm(p):
    p = np.asarray(p, float)
    adj, running = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def verdict(r):
    if r["family"] == "primary":
        if r["ci95_lo"] > 0:
            return "superior (95% CI above 0)"
        if -MARGIN < r["ci90_lo"] and r["ci90_hi"] < MARGIN:
            return "equivalent (90% CI within +-3 pp)"
        return "inconclusive"
    a_name = r["contrast"].split(" - ")[0]
    p = r["p_holm"] if r["family"] == "secondary" else r["p_two_sided"]
    v = f"{a_name} {'higher' if r['mean_diff'] > 0 else 'lower'}" if p < ALPHA else "no difference shown"
    if r["family"] == "secondary":
        return v + " (Holm)"
    if r["p_tost"] < ALPHA:
        v += "; equivalent within +-3 pp"
    return v + " [exploratory, unadjusted]"


os.makedirs(OUT, exist_ok=True)
cols = list(raw("wesad/resp").columns)
print("perfold columns:", cols)
latency = next((c for c in LATENCY_CANDIDATES if c in cols), None)
if latency is None:
    print("[warning] no detection-latency column in perfold.csv: the latency endpoint was not computed")

PRIMARY = [("wesad/resp", "auroc", PQ, TWIN)]
SECONDARY = ([(c, "auroc", PQ, TWIN) for c in CELLS[1:]]
             + [("wesad/resp", "auroc", PQ, FIDE), ("wesad/resp", "auroc", PQ, IFOREST)]
             + [("wesad/resp", m, PQ, TWIN) for m in ("auprc", "sens_alpha", "spec_alpha", "bacc_alpha", FAR_COL)]
             + ([("wesad/resp", latency, PQ, TWIN)] if latency else []))
EXPLORATORY = ([(c, "auroc", PQS, TWINS) for c in CELLS]
               + [(c, "auroc", FIDS, TWINS) for c in CELLS]
               + [(c, "auroc", PQ, PQS) for c in CELLS])

rows, missing = [], []
for family, items in (("primary", PRIMARY), ("secondary", SECONDARY), ("exploratory", EXPLORATORY)):
    for cell, metric, arm_a, arm_b in items:
        x, y = per_subject(cell, metric, arm_a), per_subject(cell, metric, arm_b)
        if x is None or y is None:
            missing.append(f"{family}: {cell} {metric} {arm_a} vs {arm_b}")
            continue
        rows.append(dict(family=family, cell=cell, metric=metric,
                         contrast=f"{SHORT[arm_a]} - {SHORT[arm_b]}", **contrast(x, y)))
res = pd.DataFrame(rows)
res.loc[~res["metric"].isin(["auroc", "auprc"]), "p_tost"] = np.nan
res["p_holm"] = np.nan
sec = res["family"] == "secondary"
res.loc[sec, "p_holm"] = holm(res.loc[sec, "p_two_sided"].values)
res["verdict"] = res.apply(verdict, axis=1)

show = ["family", "cell", "metric", "contrast", "n", "mean_diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi",
        "p_two_sided", "p_holm", "p_tost", "p_wilcoxon", "verdict"]
print(f"\n=== endpoints (secondary family: {int(sec.sum())} tests, Holm) ===")
print(res[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
res[show].to_csv(os.path.join(OUT, "endpoints.csv"), index=False)
for line in missing:
    print("[missing]", line)

for metric in ("auroc", "auprc"):
    summ = pd.DataFrame({c: raw(c).groupby(["arm", "subject"])[metric].mean().groupby(level="arm").mean()
                         for c in CELLS}).round(3)
    summ = summ.sort_values("wesad/resp", ascending=False)
    summ.to_csv(os.path.join(OUT, f"summary_{metric}.csv"))
    print(f"\n=== seed-averaged {metric} by arm and cell ===")
    print(summ.to_string())

fr = res[res["metric"] == "auroc"].reset_index(drop=True)
y = np.arange(len(fr))[::-1]
fig, ax = plt.subplots(figsize=(7.8, 0.3 * len(fr) + 1.4))
ax.axvspan(-MARGIN, MARGIN, color="#d5e8d4", alpha=0.6, lw=0)
ax.axvline(0, color="#444", lw=1)
for yi, r in zip(y, fr.itertuples()):
    c = COLORS[r.family]
    ax.plot([r.ci95_lo, r.ci95_hi], [yi, yi], color=c, lw=2)
    ax.plot(r.mean_diff, yi, "o", color=c, ms=5)
ax.set_yticks(y)
ax.set_yticklabels([f"{r.cell}: {r.contrast}" for r in fr.itertuples()], fontsize=7)
ax.set_xlabel("difference in AUROC (95% CI over subjects; seeds averaged); shaded band: +-3 pp")
ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, label=f) for f, c in COLORS.items()],
          frameon=False, fontsize=7, loc="lower right")
ax.grid(axis="x", ls=":", alpha=0.6)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"forest_auroc.{ext}"), dpi=300, bbox_inches="tight")
print(f"\nsaved {OUT}/endpoints.csv, summary_auroc.csv, summary_auprc.csv, forest_auroc.png/.pdf") 