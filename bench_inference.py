#!/usr/bin/env python
"""bench_inference.py - per-window online scoring time (WESAD RESP, first LOSO fold, seed 42).
Times features + assignment in all t x |psi| reference sets + score lookup; fitting is excluded.
Run from the project root:  python bench_inference.py   -> writes bench_inference.txt"""
import hashlib
import platform
import time
import os
import pandas as pd

import numpy as np
from sklearn.ensemble import IsolationForest

import qad_core as C

lines = []


def out(s=""):
    print(s)
    lines.append(s)


cfg = C.Config(dataset="wesad", modality="resp", seed=42).finalize()
X, feats, y, subj = C.load_dataset(cfg)
s = np.unique(subj)[0]
rng = np.random.default_rng(cfg.seed + int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16) % 10000)
is_test = subj == s
train = (~is_test) & (y == "BASE")
cal = C._subject_split(subj[train], cfg.cal_frac, rng)
fit_idx = C._cap(np.where(train & ~np.isin(subj, list(cal)))[0], cfg.fit_cap, rng)
enc = C.SuperNodeEncoder(feats, cfg).fit(X[fit_idx])
th_fit = enc.transform_angles(X[fit_idx])
th_test = enc.transform_angles(X[is_test])[:200]
n, Q = th_fit.shape
edges = C._ring_edges(Q)
by_psi = {p: np.stack([rng.choice(n, p, replace=False) for _ in range(cfg.iso_t)]) for p in cfg.iso_psi_set}


def amin(A):
    return A.argmin(axis=-1)


def amax(A):
    return A.argmax(axis=-1)


def tables(S_ff, best):
    """Share of fit windows in each cell, for every reference set (computed once, offline)."""
    return {p: np.stack([np.bincount(best(S_ff[:, R]), minlength=p) / n for R in Rm]) for p, Rm in by_psi.items()}


def score(v, tab, best):
    """Online step for one window: v = distance or similarity to every fit window."""
    return np.mean([tab[p][np.arange(len(Rm)), best(v[Rm])].mean() for p, Rm in by_psi.items()])


Mf = C.iqp_bloch_closed_form(th_fit, edges)
mu, sd = Mf.mean(0), Mf.std(0)
sd[sd == 0] = 1.0
Zf = (Mf - mu) / sd
tab_pq = tables(-C._iso_neg_sqdist(Zf, Zf), amin)
tab_tw = tables(-C._iso_neg_sqdist(th_fit, th_fit), amin)
qk = C.QuantumKernel(cfg, feature_map="entangle", noisy=False, n_qubits=Q)
tab_fid = tables(qk.fit_reference(th_fit), amax)
iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=1).fit(th_fit)


def pq(x):
    z = (C.iqp_bloch_closed_form(x[None, :], edges)[0] - mu) / sd
    return score(((Zf - z) ** 2).sum(1), tab_pq, amin)


def twin(x):
    return score(((th_fit - x) ** 2).sum(1), tab_tw, amin)


def fid(x):
    return score(qk.kernel_to_ref(x[None, :])[0], tab_fid, amax)


def iforest(x):
    return iso.score_samples(x[None, :])[0]


arms = [("PQ-IK, closed form", pq), ("Euclidean twin", twin),
        ("fidelity Q-IK, PennyLane statevector", fid), ("Isolation Forest, one window per call", iforest)]
out(f"CPU: {platform.processor() or platform.machine()} | Python {platform.python_version()}")
out(f"Q = {Q}, n_fit = {n}, {sum(len(R) for R in by_psi.values())} reference sets, {len(th_test)} windows")
results = []
for name, fn in arms:
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        for x in th_test:
            fn(x)
        best = min(best, (time.perf_counter() - t0) / len(th_test))
    results.append((name, 1e3 * best))
t0 = time.perf_counter()
iso.score_samples(th_test)
results.append(("Isolation Forest, batch of all windows", 1e3 * (time.perf_counter() - t0) / len(th_test)))
for name, ms in results:
    out(f"{name:42s} {ms:9.3f} ms per window")
os.makedirs(os.path.join("Output", "bench"), exist_ok=True)
pd.DataFrame(results, columns=["arm", "ms"]).to_csv(os.path.join("Output", "bench", "bench_inference.csv"), index=False)
with open("bench_inference.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n") 