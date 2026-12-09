#!/usr/bin/env python
"""check_deepsvdd.py - one-class Deep SVDD (bias-free network, fixed centre, SVDD loss) on the same
LOSO folds and angles as qad_core.run_fold. Replaces the AE-latent 'Deep SVDD' row; report as a deviation.
Needs PyTorch (pip install torch). Run from the project root:  python check_deepsvdd.py
Writes Output/deepsvdd_check.csv and deepsvdd_summary.txt."""
import hashlib
import os

import numpy as np
import pandas as pd
import torch
from torch import nn

import qad_core as C

torch.set_num_threads(1)
SEEDS = [42, 7, 123, 2, 11]
CELLS = [("wesad", "resp"), ("wesad", "eda"), ("wesad", "hrv"), ("swell", "hrv"), ("swell", "eda")]
REF = {"UC:DeepSVDD": "DeepSVDD_old_", "UC:AE": "AE_", "UC:IForest": "IForest_"}


def deep_svdd(th_fit, th_cal, th_test, seed, epochs=150, eps=0.1):
    torch.manual_seed(seed)
    d = th_fit.shape[1]
    net = nn.Sequential(nn.Linear(d, 32, bias=False), nn.LeakyReLU(), nn.Linear(32, 16, bias=False))
    Xf = torch.tensor(th_fit, dtype=torch.float32)
    with torch.no_grad():
        c = net(Xf).mean(0)
        small = c.abs() < eps
        c[small & (c < 0)] = -eps
        c[small & (c >= 0)] = eps
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xf), generator=g).split(64):
            opt.zero_grad()
            ((net(Xf[idx]) - c) ** 2).sum(1).mean().backward()
            opt.step()
    with torch.no_grad():
        def dist(A):
            return ((net(torch.tensor(A, dtype=torch.float32)) - c) ** 2).sum(1).numpy()
        return dist(th_cal), dist(th_test)


rows = []
for ds, mod in CELLS:
    X, feats, y, subj = C.load_dataset(C.Config(dataset=ds, modality=mod).finalize())
    for seed in SEEDS:
        cfg = C.Config(dataset=ds, modality=mod, seed=seed).finalize()
        for s in np.unique(subj):
            rng = np.random.default_rng(cfg.seed + int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16) % 10000)
            is_test = subj == s
            train = (~is_test) & (y == "BASE")
            cal_subj = list(C._subject_split(subj[train], cfg.cal_frac, rng))
            fit_idx = np.where(train & ~np.isin(subj, cal_subj))[0]
            cal_idx = np.where(train & np.isin(subj, cal_subj))[0]
            test_idx = np.where(is_test)[0]
            if len(fit_idx) < 10 or len(cal_idx) < 10 or len(test_idx) < 5:
                continue
            fit_idx, cal_idx = C._cap(fit_idx, cfg.fit_cap, rng), C._cap(cal_idx, cfg.cal_cap, rng)
            enc = C.SuperNodeEncoder(feats, cfg).fit(X[fit_idx])
            th = [enc.transform_angles(X[i]) for i in (fit_idx, cal_idx, test_idx)]
            a_cal, a_test = deep_svdd(th[0], th[1], th[2], seed)
            st = y[test_idx]
            det = np.isin(st, ["BASE", "STRESS"])
            _, pi = C.conformal_pvalues(a_cal, a_test)
            rm = C.ranking_metrics(pi[det], (st[det] == "STRESS").astype(int))
            rows.append(dict(cell=f"{ds}/{mod}", seed=seed, subject=s, auroc=rm["auroc"], auprc=rm["auprc"]))
        print(f"{ds}/{mod} seed {seed} done", flush=True)

new = pd.DataFrame(rows)
os.makedirs("Output", exist_ok=True)
new.to_csv(os.path.join("Output", "deepsvdd_check.csv"), index=False)


def cell_means(df):
    return df.groupby(["cell", "subject"])[["auroc", "auprc"]].mean().groupby("cell").mean()


summary = cell_means(new).add_prefix("DeepSVDD_new_")
for arm, prefix in REF.items():
    parts = []
    for ds, mod in CELLS:
        for sd in SEEDS:
            f = os.path.join("Output", f"ms_{ds}_{mod}_s{sd}", "perfold.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                parts.append(d[d["arm"] == arm].assign(cell=f"{ds}/{mod}")[["cell", "subject", "auroc", "auprc"]])
    if parts:
        summary = summary.join(cell_means(pd.concat(parts)).add_prefix(prefix))
summary = summary.reindex([f"{ds}/{mod}" for ds, mod in CELLS])
text = summary.round(3).to_string()
print(text)
with open("deepsvdd_summary.txt", "w", encoding="utf-8") as f:
    f.write("AUROC / AUPRC per cell: subject mean of seed-averaged values\n" + text + "\n")
print("written deepsvdd_summary.txt and Output/deepsvdd_check.csv")