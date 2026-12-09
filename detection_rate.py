# detection_rate.py - share of folds with a sustained alarm in the stress segment, per arm,
# with latency conditional on detection. WESAD RESP main runs, all seeds. Runs in seconds.
import glob
import os
import re

import pandas as pd

HOP_S = 5  # window hop in seconds (Section IV-A of the paper)

files = sorted(glob.glob(os.path.join("Output", "ms_wesad_resp_s*", "perfold.csv")))
if not files:
    raise SystemExit("[stop] no Output/ms_wesad_resp_s*/perfold.csv found")
parts = []
for f in files:
    d = pd.read_csv(f)
    m = re.search(r"_s(\d+)$", os.path.basename(os.path.dirname(f)))
    d["seed"] = int(m.group(1)) if m else -1
    parts.append(d)
pf = pd.concat(parts, ignore_index=True)
for col in ("arm", "latency"):
    if col not in pf.columns:
        raise SystemExit(f"[stop] column '{col}' not in perfold.csv; columns: {list(pf.columns)}")

pf["detected"] = pf["latency"].notna()
det = pf[pf.detected]
by_seed = pf.groupby(["arm", "seed"])["detected"].mean().unstack("seed")
summary = pd.DataFrame({
    "n_folds": pf.groupby("arm").size(),
    "detection_rate": pf.groupby("arm")["detected"].mean(),
    "rate_min_seed": by_seed.min(axis=1),
    "rate_max_seed": by_seed.max(axis=1),
    "latency_median_windows": det.groupby("arm")["latency"].median(),
    "latency_mean_windows": det.groupby("arm")["latency"].mean(),
})
summary["latency_median_s"] = summary["latency_median_windows"] * HOP_S
summary = summary.sort_values("detection_rate", ascending=False)

os.makedirs(os.path.join("Output", "endpoints"), exist_ok=True)
summary.to_csv(os.path.join("Output", "endpoints", "detection_rate.csv"))
pd.set_option("display.width", 200)
print(f"{len(files)} seed files, seeds {sorted(pf['seed'].unique())}")
print("latency is conditional on detection; detection_rate = share of folds with a sustained alarm")
print(summary.round(3).to_string())