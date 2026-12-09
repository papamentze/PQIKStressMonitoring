#!/usr/bin/env python
"""extra_checks.py - (1) subject S2 per arm; (2) latency and FAR with the debounce counter reset at every
condition boundary (WESAD RESP, PQ-IK vs twin). Run from the project root:  python extra_checks.py"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd
from scipy import stats

import qad_core as C

SEEDS = [42, 7, 123, 2, 11]
PQ, TWIN = "UQ:entangle:clean:PQIK", "UC:IK-matched"
pd.set_option("display.width", 200)
log = open("extra_checks.txt", "w", encoding="utf-8")


def out(s=""):
    print(s)
    log.write(s + "\n")
    log.flush()


out("1. SUBJECT S2, WESAD RESP: seed-averaged AUROC per arm")
pf = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join("Output", "ms_wesad_resp_s*", "perfold.csv"))])
out(pf[pf.subject == "S2"].groupby("arm").auroc.mean().round(3).sort_values().to_string())
dsv = os.path.join("Output", "deepsvdd_check.csv")
if os.path.exists(dsv):
    dd = pd.read_csv(dsv)
    out(f"Deep SVDD, corrected: {dd[(dd.cell == 'wesad/resp') & (dd.subject == 'S2')].auroc.mean():.3f}")


def sustained_reset(p, st, alpha, m):
    sus, run = np.zeros(len(p), bool), 0
    for i in range(len(p)):
        if i > 0 and st[i] != st[i - 1]:
            run = 0
        run = run + 1 if p[i] <= alpha else 0
        sus[i] = run >= m
    return sus


def lat_far(sus, st):
    is_s = st == "STRESS"
    far = float(sus[~is_s].mean())
    if not is_s.any():
        return np.nan, far
    post = np.where(sus[int(np.argmax(is_s)):])[0]
    return (float(post[0]) if len(post) else np.nan), far


out("\n2. LATENCY AND FAR WITH THE DEBOUNCE COUNTER RESET AT CONDITION BOUNDARIES (WESAD RESP)")
X, feats, y, subj = C.load_dataset(C.Config(dataset="wesad", modality="resp").finalize())
rows = []
for seed in SEEDS:
    cfg = C.Config(dataset="wesad", modality="resp", seed=seed).finalize()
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
        fit_idx = C._cap(fit_idx, cfg.fit_cap, rng)
        cal_idx = C._cap(cal_idx, cfg.cal_cap, rng)
        enc = C.SuperNodeEncoder(feats, cfg).fit(X[fit_idx])
        st = y[test_idx]
        det = np.isin(st, ["BASE", "STRESS"])
        for fmap in cfg.maps:
            rng.permutation(len(fit_idx))  # replays select_nu() in run_fold, so the references match
            iso = C.isolation_kernel_scores(enc, X, fit_idx, cal_idx, test_idx, cfg, len(enc.branches), rng,
                                            np.nan, feature_map=fmap)
            for arm in (PQ, TWIN):
                if arm not in iso:
                    continue
                p, pi = C.conformal_pvalues(*iso[arm])
                auroc = C.ranking_metrics(pi[det], (st[det] == "STRESS").astype(int))["auroc"]
                lat0, far0 = C.alarm_metrics(p, st == "STRESS", cfg.alpha, cfg.debounce_m)
                lat1, far1 = lat_far(sustained_reset(p, st, cfg.alpha, cfg.debounce_m), st)
                rows.append(dict(seed=seed, subject=s, arm=arm, auroc=auroc, latency=np.nan if lat0 is None else lat0,
                                 far=far0, latency_reset=lat1, far_reset=far1))
    out(f"   seed {seed} done")

lr = pd.DataFrame(rows)
os.makedirs(os.path.join("Output", "endpoints"), exist_ok=True)
lr.to_csv(os.path.join("Output", "endpoints", "latency_reset.csv"), index=False)
pipe = pd.concat([pd.read_csv(os.path.join("Output", f"ms_wesad_resp_s{sd}", "perfold.csv")).assign(seed=sd)
                  for sd in SEEDS])
chk = lr.merge(pipe[["seed", "subject", "arm", "auroc", "latency", "far"]], on=["seed", "subject", "arm"],
               suffixes=("", "_pipe"))
same_lat = ((chk.latency == chk.latency_pipe) | (chk.latency.isna() & chk.latency_pipe.isna())).mean()
out(f"replication (should be 0, 0, 1.0): max |AUROC diff| {np.nanmax(np.abs(chk.auroc - chk.auroc_pipe)):.2e}, "
    f"max |FAR diff| {np.nanmax(np.abs(chk.far - chk.far_pipe)):.2e}, latency identical {same_lat:.3f}, rows {len(chk)}")
for arm in (PQ, TWIN):
    g = lr[lr.arm == arm]
    out(f"{arm:24s} detected {g.latency.notna().mean():.3f} -> {g.latency_reset.notna().mean():.3f} | "
        f"median latency {g.latency.median():.1f} -> {g.latency_reset.median():.1f} windows | "
        f"FAR {g.far.mean():.3f} -> {g.far_reset.mean():.3f}")
a = lr[lr.arm == PQ].groupby("subject")[["latency_reset", "far_reset"]].mean()
b = lr[lr.arm == TWIN].groupby("subject")[["latency_reset", "far_reset"]].mean()
for col in ("latency_reset", "far_reset"):
    d = (a[col] - b[col]).dropna()
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    out(f"PQ-IK minus twin, {col}: {d.mean():+.3f}, 95% CI [{d.mean() - h:+.3f}, {d.mean() + h:+.3f}], "
        f"p = {stats.ttest_1samp(d, 0).pvalue:.3f}, n = {len(d)}")
log.close() 