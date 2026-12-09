#!/usr/bin/env python
"""device_noise.py - PQ-IK under noise models built from IBM calibration snapshots (Section V-B of the paper).

Part A (feature level): the angle sets of pq_invariance_check.py (Q = 6, seed 48), shallow and entangling maps; standardized
features under device noise vs noise-free; INVARIANT if max |dz| < 1e-8, BREAKS if > 1e-4, otherwise UNCLEAR.
Part B (pipeline): WESAD RESP, seed 42, every LOSO fold, noisy-pass caps (200 fit, 200 cal, <= 220 test);
PQ-IK AUROC with device-noise features minus AUROC with noise-free features, same windows and references.
Noise per device, on the 6-qubit path with the lowest mean two-qubit error: depolarizing error matched to the reported
gate error, then thermal relaxation (T1, T2 <= 2 T1, gate duration), after every sx, x and two-qubit gate; readout
error as a factor 1 - 2p on each expectation value; R_Z virtual and noiseless. Circuits are transpiled once with
symbolic angles onto the path (line connectivity, fixed layout, optimization level 1, seed 0) and bound per window.

  python device_noise.py --list
  python device_noise.py                                # default: FakeSherbrooke FakeTorino
Writes Output/device_noise/{features.csv, pipeline.csv, circuits.csv, device_summary.csv, device_noise.txt}.
"""
import argparse
import hashlib
import os
import zlib

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
from qiskit_ibm_runtime import fake_provider as fp

import qad_core as C

OUT = os.path.join("Output", "device_noise")
Q, N_FEAT, SEED = 6, 150, 42
TOL_INV, TOL_BREAK, TOL_PIPE = 1e-8, 1e-4, 1e-9
LOG = []


def out(s=""):
    print(s, flush=True)
    LOG.append(s)


def two_qubit_gate(backend):
    names = set(backend.target.operation_names)
    for g in ("ecr", "cz", "cx"):
        if g in names:
            return g
    raise SystemExit(f"[stop] no two-qubit gate among {sorted(names)}")


def edge_props(tgt, g, a, b):
    props = tgt[g]
    return props.get((a, b)) or props.get((b, a))


def choose_path(backend, twoq, length=Q):
    tgt = backend.target
    good = set()
    for q in range(tgt.num_qubits):
        qp = tgt.qubit_properties[q] if tgt.qubit_properties else None
        sx, ms = tgt["sx"].get((q,)), tgt["measure"].get((q,))
        if (qp is not None and qp.t1 and qp.t2 and sx is not None and sx.error is not None and sx.error < 0.5
                and ms is not None and ms.error is not None and ms.error < 0.5):
            good.add(q)
    adj = {q: set() for q in good}
    for a, b in backend.coupling_map.get_edges():
        if a in good and b in good:
            p = edge_props(tgt, twoq, a, b)
            if p is not None and p.error is not None and p.error < 0.5:
                adj[a].add(b)
                adj[b].add(a)
    best = [None, np.inf]

    def dfs(path):
        if len(path) == length:
            err = float(np.mean([edge_props(tgt, twoq, path[i], path[i + 1]).error for i in range(length - 1)]))
            if err < best[1] - 1e-15:
                best[0], best[1] = list(path), err
            return
        for nb in sorted(adj[path[-1]]):
            if nb not in path:
                dfs(path + [nb])

    for q in sorted(adj):
        dfs([q])
    if best[0] is None:
        raise SystemExit("[stop] no usable path of 6 qubits")
    return best[0], best[1]


def noise_model(backend, path, twoq):
    tgt = backend.target
    t1 = [tgt.qubit_properties[q].t1 for q in path]
    t2 = [min(tgt.qubit_properties[q].t2, 2.0 * tgt.qubit_properties[q].t1) for q in path]
    nm = NoiseModel(basis_gates=["rz", "sx", "x", twoq])
    for k, q in enumerate(path):
        for g in ("sx", "x"):
            p = tgt[g].get((q,)) if g in tgt.operation_names else None
            if p is None:
                continue
            err = depolarizing_error(min(1.0, 2.0 * (p.error or 0.0)), 1)
            if p.duration:
                err = err.compose(thermal_relaxation_error(t1[k], t2[k], p.duration))
            nm.add_quantum_error(err, g, [k])
    for k in range(len(path) - 1):
        p = edge_props(tgt, twoq, path[k], path[k + 1])
        dep = depolarizing_error(min(1.0, 4.0 * (p.error or 0.0) / 3.0), 2)
        for i, j in ((k, k + 1), (k + 1, k)):
            err = dep
            if p.duration:
                err = dep.compose(thermal_relaxation_error(t1[i], t2[i], p.duration)
                                  .expand(thermal_relaxation_error(t1[j], t2[j], p.duration)))
            nm.add_quantum_error(err, twoq, [i, j])
    readout = np.array([tgt["measure"][(q,)].error for q in path], float)
    return nm, readout


def templates(twoq):
    theta = ParameterVector("t", Q)
    cm = CouplingMap([[i, i + 1] for i in range(Q - 1)] + [[i + 1, i] for i in range(Q - 1)])
    tmpl = {}
    for fmap in ("shallow", "entangle"):
        for basis in ("X", "Y"):
            qc = QuantumCircuit(Q)
            for q in range(Q):
                qc.h(q)
                qc.rz(2 * theta[q], q)
            if fmap == "entangle":
                for a, b in C._ring_edges(Q):
                    qc.rzz(2 * theta[a] * theta[b], a, b)
            for q in range(Q):
                if basis == "Y":
                    qc.sdg(q)
                qc.h(q)
            t = transpile(qc, basis_gates=["rz", "sx", "x", twoq], coupling_map=cm,
                          initial_layout=list(range(Q)), optimization_level=1, seed_transpiler=0)
            final = t.layout.final_index_layout() if t.layout is not None else list(range(Q))
            n2q = int(t.count_ops().get(twoq, 0))
            t.save_density_matrix()
            tmpl[(fmap, basis)] = (t, final, n2q)
    return tmpl


def measure(tmpl, fmap, thetas, sim, readout):
    """Per-window [<X_q>..., <Y_q>...] with readout scaling; exact density-matrix expectation values."""
    cols = []
    for basis in ("X", "Y"):
        t, final, _ = tmpl[(fmap, basis)]
        vals = np.empty((len(thetas), Q))
        for s in range(0, len(thetas), 400):
            chunk = [t.assign_parameters({p: float(r[p.index]) for p in t.parameters}) for r in thetas[s:s + 400]]
            res = sim.run(chunk).result()
            for i in range(len(chunk)):
                rho = res.data(i)["density_matrix"]
                for q in range(Q):
                    pr = rho.probabilities([final[q]])
                    vals[s + i, q] = (pr[0] - pr[1]) * (1.0 - 2.0 * readout[final[q]])
        cols.append(vals)
    return np.hstack(cols)


def pq_auroc(Mf, Mc, Mt, refs, psi_set, det, y_det):
    mu, sd = Mf.mean(0), Mf.std(0)
    sd[sd == 0] = 1.0
    Zf, Zc, Zt = (Mf - mu) / sd, (Mc - mu) / sd, (Mt - mu) / sd
    FF, CF, TF = (C._iso_neg_sqdist(A, Zf) for A in (Zf, Zc, Zt))
    acc_c, acc_t = np.zeros(len(Zc)), np.zeros(len(Zt))
    for psi in psi_set:
        cf = np.stack([C._iso_cells(FF, R) for R in refs[psi]])
        cc = np.stack([C._iso_cells(CF, R) for R in refs[psi]])
        ct = np.stack([C._iso_cells(TF, R) for R in refs[psi]])
        a_fit = C._iso_idk_anomaly(cf, cf, psi)
        m, s = float(a_fit.mean()), float(a_fit.std()) + 1e-9
        acc_c += (C._iso_idk_anomaly(cf, cc, psi) - m) / s
        acc_t += (C._iso_idk_anomaly(cf, ct, psi) - m) / s
    _, pi = C.conformal_pvalues(acc_c / len(psi_set), acc_t / len(psi_set))
    return C.ranking_metrics(pi[det], y_det)["auroc"]


def part_a(name, ctx, sim_clean):
    rng = np.random.default_rng(SEED + Q)
    lim = np.pi / 4
    th_fit = np.clip(rng.normal(0.00, 0.30, (N_FEAT, Q)), -lim, lim)
    th_test = np.clip(rng.normal(0.10, 0.35, (N_FEAT, Q)), -lim, lim)
    rows = []
    for fmap in ("shallow", "entangle"):
        edges = C._ring_edges(Q) if fmap == "entangle" else []
        cf_fit, cf_test = C.iqp_bloch_closed_form(th_fit, edges), C.iqp_bloch_closed_form(th_test, edges)
        chk = float(np.abs(measure(ctx["tmpl"], fmap, th_fit[:20], sim_clean, np.zeros(Q)) - cf_fit[:20]).max())
        if chk > 1e-8:
            raise SystemExit(f"[stop] {name} {fmap}: transpiled circuit differs from the closed form by {chk:.2e}")
        nf = measure(ctx["tmpl"], fmap, th_fit, ctx["sim"], ctx["readout"])
        nt = measure(ctx["tmpl"], fmap, th_test, ctx["sim"], ctx["readout"])
        z = lambda F, T: (T - F.mean(0)) / F.std(0)
        d = float(np.abs(z(nf, nt) - z(cf_fit, cf_test)).max())
        verdict = "INVARIANT" if d < TOL_INV else ("BREAKS" if d > TOL_BREAK else "UNCLEAR")
        out(f"   {name:16s} {fmap:8s} closed-form check {chk:.1e} | max |dz| = {d:.3e} -> {verdict}")
        rows.append(dict(backend=name, map=fmap, closed_form_check=chk, max_abs_dz=d, verdict=verdict))
    return rows


def part_b(ctxs):
    cfg = C.Config(dataset="wesad", modality="resp", seed=SEED).finalize()
    X, feats, y, subj = C.load_dataset(cfg)
    rows = []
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
        if len(enc.branches) != Q:
            raise SystemExit(f"[stop] expected {Q} super-nodes, found {len(enc.branches)}")
        r2 = np.random.default_rng([SEED, zlib.crc32(str(s).encode()), 7])
        f_idx = C._cap(fit_idx, cfg.noisy_fit_cap, r2)
        c_idx = C._cap(cal_idx, cfg.noisy_fit_cap, r2)
        t_idx = test_idx[np.sort(C._cap(np.arange(len(test_idx)), 220, r2))]
        th = {k: enc.transform_angles(X[i]) for k, i in (("f", f_idx), ("c", c_idx), ("t", t_idx))}
        st = y[t_idx]
        det = np.isin(st, ["BASE", "STRESS"])
        y_det = (st[det] == "STRESS").astype(int)
        if len(np.unique(y_det)) < 2:
            continue
        n_fit = len(f_idx)
        psi_set = tuple(sorted({max(2, min(int(p), n_fit)) for p in cfg.iso_psi_set}))
        refs = {p: [r2.choice(n_fit, size=p, replace=False) for _ in range(cfg.iso_t)] for p in psi_set}
        for fmap in ("shallow", "entangle"):
            edges = C._ring_edges(Q) if fmap == "entangle" else []
            clean = {k: C.iqp_bloch_closed_form(v, edges) for k, v in th.items()}
            a0 = pq_auroc(clean["f"], clean["c"], clean["t"], refs, psi_set, det, y_det)
            for name, ctx in ctxs.items():
                dev = {k: measure(ctx["tmpl"], fmap, v, ctx["sim"], ctx["readout"]) for k, v in th.items()}
                a1 = pq_auroc(dev["f"], dev["c"], dev["t"], refs, psi_set, det, y_det)
                rows.append(dict(subject=s, backend=name, map=fmap, auroc_clean=a0, auroc_device=a1, delta=a1 - a0))
        out(f"   fold {s} done")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", nargs="+", default=["FakeSherbrooke", "FakeTorino"])
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(sorted(n for n in dir(fp) if n.startswith("Fake"))))
        return
    os.makedirs(OUT, exist_ok=True)
    sim_clean = AerSimulator(method="density_matrix")
    ctxs, fa, circ = {}, [], []
    for name in a.backends:
        if not hasattr(fp, name):
            raise SystemExit(f"[stop] {name} is not in qiskit_ibm_runtime.fake_provider; run with --list")
        backend = getattr(fp, name)()
        twoq = two_qubit_gate(backend)
        path, err = choose_path(backend, twoq)
        nm, ro = noise_model(backend, path, twoq)
        tmpl = templates(twoq)
        n2q = tmpl[("entangle", "X")][2]
        out(f"{name}: two-qubit gate {twoq}; path {path}; mean {twoq} error {err:.4f}; "
            f"readout errors {np.round(ro, 4).tolist()}; entangling circuit after routing: {n2q} {twoq} gates")
        circ.append(dict(backend=name, twoq=twoq, path=" ".join(map(str, path)), mean_twoq_error=err,
                         twoq_count=n2q, mean_readout_error=float(ro.mean())))
        ctxs[name] = dict(tmpl=tmpl, sim=AerSimulator(method="density_matrix", noise_model=nm), readout=ro)
    out("\nPart A: feature level (prediction: shallow INVARIANT, entangling BREAKS, on every device)")
    for name, ctx in ctxs.items():
        fa += part_a(name, ctx, sim_clean)
    fa = pd.DataFrame(fa)
    out("\nPart B: pipeline, WESAD RESP, seed 42 (prediction: shallow |change| < 1e-9 for every subject; "
        "entangling nonzero for at least one subject, on every device)")
    pb = part_b(ctxs)
    circ = pd.DataFrame(circ)
    fa.to_csv(os.path.join(OUT, "features.csv"), index=False)
    pb.to_csv(os.path.join(OUT, "pipeline.csv"), index=False)
    circ.to_csv(os.path.join(OUT, "circuits.csv"), index=False)

    ok_a = all((r.verdict == "INVARIANT") == (r.map == "shallow") and r.verdict != "UNCLEAR" for r in fa.itertuples())
    by = pb.groupby(["backend", "map"])["delta"]
    summ = pd.DataFrame({"mean": by.mean(), "max_abs": by.apply(lambda v: float(np.abs(v).max())), "n": by.size()})
    out("\n" + summ.to_string(float_format=lambda v: f"{v:+.4f}"))
    ok_b = all((summ.loc[(b, "shallow"), "max_abs"] < TOL_PIPE) and (summ.loc[(b, "entangle"), "max_abs"] > 0)
               for b in ctxs)
    out(f"\nPart A predictions {'all confirmed' if ok_a else 'NOT all confirmed'}; "
        f"Part B predictions {'all confirmed' if ok_b else 'NOT all confirmed'}")

    ent = summ.xs("entangle", level="map")
    items = [("shallow-max-dz", fa[fa["map"] == "shallow"].max_abs_dz.max()),
             ("entangle-min-dz", fa[fa["map"] == "entangle"].max_abs_dz.min()),
             ("entangle-max-dz", fa[fa["map"] == "entangle"].max_abs_dz.max()),
             ("pipe-shallow-max-abs", summ.xs("shallow", level="map")["max_abs"].max()),
             ("pipe-entangle-max-abs", ent["max_abs"].max()),
             ("pipe-entangle-mean-lo", ent["mean"].min()),
             ("pipe-entangle-mean-hi", ent["mean"].max())]
    items += [(f"ent-twoq-{r.backend.lower()}", r.twoq_count) for r in circ.itertuples()]
    pd.DataFrame(items, columns=["item", "value"]).to_csv(os.path.join(OUT, "device_summary.csv"), index=False)
    with open(os.path.join(OUT, "device_noise.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"written {OUT}")


if __name__ == "__main__":
    main() 