"""
noise_penalty.py -- noise and cap effects per subject, seed-averaged, from per-seed perfold.csv files.
  noise_penalty = AUROC(noisy) - AUROC(capped clean)   same windows, same references -> pure noise effect
  cap_effect    = AUROC(capped clean) - AUROC(clean)   effect of the smaller noisy-pass caps alone
  noise_and_cap = AUROC(noisy) - AUROC(clean)          noise and capping together
 
  python noise_penalty.py --perfold "Output/noisy_wesad_resp_s*/perfold.csv" --cell wesad/resp
"""
import argparse
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--perfold", required=True, help="glob of per-seed perfold.csv files (quote it)")
ap.add_argument("--cell", default="")
ap.add_argument("--out", default="Output/noise_penalty")
a = ap.parse_args()

paths = sorted(glob.glob(a.perfold))
if not paths:
    raise SystemExit(f"no files match {a.perfold}")
pf = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
avg = pf.groupby(["arm", "subject"], as_index=False)["auroc"].mean()      # seed-averaged per subject


def per_subject(arm):
    return avg[avg["arm"] == arm].set_index("subject")["auroc"]


def summarise(d):
    d = d.dropna()
    n = len(d)
    if n < 3:
        return None
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    h = float(stats.t.ppf(0.95, n - 1) * sd / np.sqrt(n)) if sd > 0 else 0.0
    p = float(stats.wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    return dict(n=n, mean=mean, ci90_lo=mean - h, ci90_hi=mean + h, wilcoxon_p=p, max_abs=float(d.abs().max()))


rows = []
for fmap in ("shallow", "entangle"):
    for fam in ("IK", "PQIK", "IKr"):
        noisy, cap, clean = (per_subject(f"UQ:{fmap}:{t}:{fam}") for t in ("noisy", "cleancap", "clean"))
        for quantity, d in (("noise_penalty", noisy - cap), ("cap_effect", cap - clean), ("noise_and_cap", noisy - clean)):
            s = summarise(d)
            if s:
                rows.append(dict(fmap=fmap, arm=fam, quantity=quantity, **s))
res = pd.DataFrame(rows)
if res.empty:
    raise SystemExit("no noisy / cleancap / clean arm triplets found in these files")

print(f"\n=== noise and cap effects, {a.cell} ({len(paths)} seeds, seed-averaged per subject) ===")
print(res.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

os.makedirs(a.out, exist_ok=True)
tag = a.cell.replace("/", "_") or "cell"
res.to_csv(os.path.join(a.out, f"noise_penalty_{tag}.csv"), index=False)

qs = ["noise_penalty", "cap_effect", "noise_and_cap"]
colors = {"noise_penalty": "#2c3e50", "cap_effect": "#e67e22", "noise_and_cap": "#c0392b"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, fmap in zip(axes, ("shallow", "entangle")):
    sub = res[res["fmap"] == fmap]
    arms = list(dict.fromkeys(sub["arm"]))
    x = np.arange(len(arms))
    w = 0.26
    for k, q in enumerate(qs):
        r = sub[sub["quantity"] == q].set_index("arm").reindex(arms)
        err = np.vstack([r["mean"] - r["ci90_lo"], r["ci90_hi"] - r["mean"]])
        ax.bar(x + (k - 1) * w, r["mean"], w, yerr=err, capsize=3, color=colors[q], label=q.replace("_", " "))
    ax.axhline(0, color="#444", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_title(f"{fmap} map")
    ax.grid(axis="y", ls=":", alpha=0.6)
axes[0].set_ylabel("delta AUROC (90% CI over subjects)")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Noise vs capping effects, {a.cell}")
fig.tight_layout()
path = os.path.join(a.out, f"noise_penalty_{tag}.png")
fig.savefig(path, dpi=300, bbox_inches="tight")
print(f"saved {path}")