# negctrl_summary.py - negative controls (Fig. 3 of the paper): PQ-IK noise effect vs control strength.
# Prediction (Proposition 2): nonzero PQ-IK noise effect on the entangling map only.
# Reads Output/noise_penalty/neg_*/noise_penalty_*.csv. Runs in seconds.
import glob
import os
import re

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"mid": "mid-circuit amplitude damping, γ", "zz": "ZZ over-rotation, ε (rad)"}
OUT = os.path.join("Output", "negctrl")
os.makedirs(OUT, exist_ok=True)

rows = []
for f in sorted(glob.glob(os.path.join("Output", "noise_penalty", "neg_*", "noise_penalty_*.csv"))):
    run = os.path.basename(os.path.dirname(f))
    m = re.match(r"neg_([A-Za-z_]+?)([0-9.]+)_", run)
    if not m:
        print(f"[skip] cannot parse control and level from {run}")
        continue
    d = pd.read_csv(f)
    d = d[d.quantity == "noise_penalty"].copy()
    d["control"], d["level"], d["run"] = m.group(1), float(m.group(2)), run
    rows.append(d)
if not rows:
    raise SystemExit("[stop] no Output/noise_penalty/neg_* files found")
df = pd.concat(rows, ignore_index=True)
df.to_csv(os.path.join(OUT, "negctrl_noise_effect.csv"), index=False)

pq = df[df.arm == "PQIK"].sort_values(["control", "level", "fmap"])
cols = ["control", "level", "fmap", "n", "mean", "ci90_lo", "ci90_hi", "wilcoxon_p", "max_abs"]
print("PQ-IK noise effect (noisy - cleancap), seed 42, WESAD RESP")
print(pq[cols].to_string(index=False))

print("\nPrediction check (Proposition 2: nonzero on the entangling map only)")
ok_all = True
for (c, lv), g in pq.groupby(["control", "level"]):
    sh = float(g.loc[g.fmap == "shallow", "max_abs"].iloc[0])
    en = float(g.loc[g.fmap == "entangle", "max_abs"].iloc[0])
    ok = (sh < 1e-12) and (en > 0)
    ok_all &= ok
    print(f"  {c:<8} {lv:<5}  shallow max|d| = {sh:.2e}   entangling max|d| = {en:.4f}   "
          f"{'confirmed' if ok else 'NOT confirmed'}")
print("all six confirmed" if ok_all else "at least one prediction NOT confirmed")

fid = df[df.arm == "IK"]
print("\nFidelity Q-IK noise effect across runs (should not vary; the controls act on PQ-IK only):")
print(fid.groupby("fmap")["mean"].agg(["min", "max"]).to_string())
plt.rcParams.update({"font.size": 8})
LABELS = {"mid": ("(a) Mid-circuit amplitude damping", "γ"),
          "zz": ("(b) ZZ over-rotation", "ε (rad)")}
controls = sorted(pq.control.unique())
fig, axes = plt.subplots(1, len(controls), figsize=(7.16, 2.7), sharey=True, squeeze=False)
for ax, c in zip(axes[0], controls):
    g = pq[pq.control == c]
    en = g[g.fmap == "entangle"].sort_values("level")
    sh = g[g.fmap == "shallow"].sort_values("level")
    ax.axhline(0, color="k", lw=0.6, zorder=1)
    ax.errorbar(en.level, en["mean"], yerr=[en["mean"] - en.ci90_lo, en.ci90_hi - en["mean"]],
                fmt="o-", capsize=3, zorder=3, label="PQ-IK entangling: mean (90% CI)")
    ax.plot(en.level, en.max_abs, "s--", zorder=3,
            label="PQ-IK entangling: largest single-subject |Δ|")
    ax.plot(sh.level, sh.max_abs, "^", mfc="white", ms=6, zorder=4,
            label="PQ-IK shallow: largest single-subject |Δ| (all 0)")
    f_en = fid[(fid.control == c) & (fid.fmap == "entangle")]
    if len(f_en):
        ax.axhline(f_en.max_abs.mean(), color="grey", lw=0.8, ls="-.", zorder=2,
                   label="fidelity Q-IK entangling, ordinary noise: largest |Δ|")
    title, xlab = LABELS.get(c, (c, "control strength"))
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlab)
axes[0][0].set_ylabel("AUROC change\n(noisy − capped clean)") 
handles, labels = axes[0][0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.16, 1, 1)) 

fig.savefig(os.path.join(OUT, "negctrl_pqik.png"), dpi=200)
fig.savefig(os.path.join(OUT, "negctrl_pqik.pdf"))
print(f"\nsaved {os.path.join(OUT, 'negctrl_pqik.png')}") 