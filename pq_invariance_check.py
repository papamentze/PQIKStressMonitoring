#!/usr/bin/env python
"""pq_invariance_check.py - feature-level test of the PQ-IK noise-invariance proposition.

Tests the predictions of Proposition 2 (Section III of the paper) at the feature level. Independent of qad_core.py.

Circuit per angle vector theta (Q qubits):
    shallow:     H -> RZ(2*theta_q)
    entangling:  H -> RZ(2*theta_q) -> IsingZZ(phi_ab) on ring edges, phi_ab = 2*theta_a*theta_b
Features: <X_q>, <Y_q> for every qubit (2Q features, 2 measurement settings).
Standardisation: mean and SD of the fit features, computed under the same noise as the fit set.
Statistic: max over test vectors and features of |z_noisy - z_clean|.
Verdict: INVARIANT if < 1e-8, BREAKS if > 1e-4, UNCLEAR otherwise (counts as failed).

Run:   python pq_invariance_check.py                (full run, Q = 4 and 6, about 20 minutes)
       python pq_invariance_check.py --plot-only    (figures and summary from the saved CSV, seconds)
Out:   Output/invariance_check/{invariance_check.csv, invariance_table.csv,
                                invariance_Q<Q>.png/.pdf, env.txt}
Exit code 1 if any prediction fails.
"""
import argparse
import os
import platform
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore", message="Casting complex values to real")

TOL_INV, TOL_BREAK = 1e-8, 1e-4
INV, BRK = "INVARIANT", "BREAKS"
OUT = os.path.join("Output", "invariance_check")
HAS_PAULI_ERROR = hasattr(qml, "PauliError")

CHANNELS = {
    "depol": qml.DepolarizingChannel,
    "amp": qml.AmplitudeDamping,
    "phase": qml.PhaseDamping,
    "bitflip": qml.BitFlip,
}


def phi(ta, tb):
    """Entangler angle for ring edge (a, b). The proposition does not depend on this form."""
    return 2.0 * ta * tb


def ring(Q):
    return [(q, (q + 1) % Q) for q in range(Q)]


def apply_noise(items, wires):
    """items: list of (kind, p). p is a scalar or a per-qubit array; for 'pauli2', (pauli_string, prob)."""
    for kind, p in items:
        if kind == "pauli2":
            ops, prob = p
            qml.PauliError(ops, prob, wires=list(wires))
            continue
        for w in wires:
            pw = float(np.asarray(p)[w]) if np.ndim(p) else float(p)
            if pw > 0:
                CHANNELS[kind](pw, wires=w)


def make_qnode(Q, entangling, spec):
    dev = qml.device("default.mixed", wires=Q)
    edges = ring(Q) if entangling else []
    rz_delta = spec.get("rz_delta", 0.0)
    zz_eps = spec.get("zz_eps", 0.0)
    frame = spec.get("frame_end", 0.0)

    @qml.qnode(dev, diff_method=None)
    def circuit(theta):
        for q in range(Q):
            qml.Hadamard(wires=q)
        apply_noise(spec.get("after_H", []), range(Q))
        for q in range(Q):
            qml.RZ(2.0 * theta[q] + rz_delta, wires=q)
        apply_noise(spec.get("after_RZ", []), range(Q))
        for a, b in edges:
            qml.IsingZZ(phi(theta[a], theta[b]) + zz_eps, wires=[a, b])
            apply_noise(spec.get("after_ZZ", []), (a, b))
        if frame:
            for q in range(Q):
                qml.RZ(frame, wires=q)
        apply_noise(spec.get("end", []), range(Q))
        return ([qml.expval(qml.PauliX(q)) for q in range(Q)]
                + [qml.expval(qml.PauliY(q)) for q in range(Q)])

    return circuit


def features(Q, entangling, spec, thetas):
    circuit = make_qnode(Q, entangling, spec)
    F = np.array([np.real(np.asarray(circuit(t))).astype(float) for t in thetas])
    if spec.get("readout") is not None:
        p01, p10 = (np.broadcast_to(np.asarray(x, dtype=float), (Q,)) for x in spec["readout"])
        slope = np.tile(1.0 - p01 - p10, 2)    # same physical readout for the X and Y settings
        offset = np.tile(p10 - p01, 2)
        F = slope * F + offset
    return F


def closed_form(Q, entangling, thetas):
    """Noiseless features: <X_a> = cos(2θ_a)·Π cos φ_ab, <Y_a> = sin(2θ_a)·Π cos φ_ab."""
    F = np.empty((len(thetas), 2 * Q))
    edges = ring(Q) if entangling else []
    for i, t in enumerate(thetas):
        c = np.ones(Q)
        for a, b in edges:
            k = np.cos(phi(t[a], t[b]))
            c[a] *= k
            c[b] *= k
        F[i, :Q] = np.cos(2 * t) * c
        F[i, Q:] = np.sin(2 * t) * c
    return F


def closed_form_error(F, Q, entangling, thetas):
    """Largest deviation from the closed form, allowing either sign convention for <Y>."""
    cf = closed_form(Q, entangling, thetas)
    cf_flip = cf.copy()
    cf_flip[:, Q:] *= -1
    return min(np.abs(F - cf).max(), np.abs(F - cf_flip).max())


def standardise(F_fit, F_test):
    return (F_test - F_fit.mean(axis=0)) / F_fit.std(axis=0)


def make_cases(Q, rng):
    het = rng.uniform(0.002, 0.03, Q)
    p01, p10 = rng.uniform(0.01, 0.03, Q), rng.uniform(0.03, 0.06, Q)
    both_inv = {"shallow": INV, "entangling": INV}
    ent_brk = {"shallow": INV, "entangling": BRK}
    both_brk = {"shallow": BRK, "entangling": BRK}
    corr = [("pauli2", ("XX", 0.01))] if HAS_PAULI_ERROR else []
    C = [
        ("I1", "depolarizing after last gate, p=0.01", {"end": [("depol", 0.01)]}, None, both_inv),
        ("I2", "depolarizing after last gate, per-qubit p", {"end": [("depol", het)]}, None, both_inv),
        ("I3", "amplitude damping after last gate, g=0.05", {"end": [("amp", 0.05)]}, None, both_inv),
        ("I4", "phase damping after last gate, l=0.05", {"end": [("phase", 0.05)]}, None, both_inv),
        ("I5", "symmetric readout error, p=0.03", {"readout": (0.03, 0.03)}, None, both_inv),
        ("I6", "asymmetric per-qubit readout error", {"readout": (p01, p10)}, None, both_inv),
        ("I7", "depolarizing between H and RZ, p=0.02", {"after_H": [("depol", 0.02)]}, None, both_inv),
        ("I8", "depolarizing between RZ and ZZ, p=0.02", {"after_RZ": [("depol", 0.02)]}, None, both_inv),
        ("I9", "bit flip between RZ and ZZ, p=0.05", {"after_RZ": [("bitflip", 0.05)]}, None, both_inv),
        ("I10", "depolarizing after every ZZ gate, p=0.02", {"after_ZZ": [("depol", 0.02)]}, None, both_inv),
        ("I11", "correlated XY Pauli error after every ZZ, p=0.03",
         {"after_ZZ": [("pauli2", ("XY", 0.03))]}, None, both_inv),
        ("I12", "combined Pauli noise + end damping + readout",
         {"after_RZ": [("depol", 0.01)],
          "after_ZZ": [("depol", 0.02)] + corr,
          "end": [("depol", 0.005), ("amp", 0.05), ("phase", 0.03)],
          "readout": (p01, p10)}, None, both_inv),
        ("B1", "amplitude damping between RZ and ZZ, g=0.05", {"after_RZ": [("amp", 0.05)]}, None, ent_brk),
        ("B2", "amplitude damping between RZ and ZZ, g=0.10", {"after_RZ": [("amp", 0.10)]}, None, ent_brk),
        ("B3", "amplitude damping between RZ and ZZ, g=0.15", {"after_RZ": [("amp", 0.15)]}, None, ent_brk),
        ("B4", "ZZ over-rotation, eps=0.02 rad", {"zz_eps": 0.02}, None, ent_brk),
        ("B5", "ZZ over-rotation, eps=0.05 rad", {"zz_eps": 0.05}, None, ent_brk),
        ("B6", "ZZ over-rotation, eps=0.10 rad", {"zz_eps": 0.10}, None, ent_brk),
        ("B7", "amplitude damping between H and RZ, g=0.05", {"after_H": [("amp", 0.05)]}, None, ent_brk),
        ("B8", "amplitude damping after every ZZ gate, g=0.02", {"after_ZZ": [("amp", 0.02)]}, None, ent_brk),
        ("B9", "coherent RZ over-rotation, d=0.02 rad", {"rz_delta": 0.02}, None, both_brk),
        ("B10", "coherent phase-frame error after last gate, d=0.02", {"frame_end": 0.02}, None, both_brk),
        ("B11", "drift: depolarizing 0.01 at fit, 0.02 at test",
         {"end": [("depol", 0.01)]}, {"end": [("depol", 0.02)]}, both_brk),
    ]
    if not HAS_PAULI_ERROR:
        C = [c for c in C if c[0] != "I11"]
    return C


def plot(df, Q, path):
    plt.rcParams.update({"font.size": 8})
    sub = df[df["Q"] == Q]
    ids = list(dict.fromkeys(sub["case"]))
    desc = sub[sub["map"] == "shallow"].set_index("case").loc[ids, "description"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.3 * len(ids) + 1.8), sharey=True)
    y = np.arange(len(ids))
    for ax, mname in zip(axes, ["shallow", "entangling"]):
        s = sub[sub["map"] == mname].set_index("case").loc[ids]
        val = np.log10(np.maximum(s["max_abs_dz"].values, 1e-17))
        colors = ["#4C72B0" if p == INV else "#DD8452" for p in s["predicted"]]
        ax.barh(y, val + 17, left=-17, color=colors)
        ax.axvline(np.log10(TOL_INV), color="k", ls="--", lw=0.8)
        ax.axvline(np.log10(TOL_BREAK), color="k", ls=":", lw=0.8)
        for yi, ok in zip(y, s["confirmed"].astype(bool)):
            if not ok:
                ax.text(-1.5, yi, "FAILED", va="center", color="red", fontsize=8, fontweight="bold")
        ax.set_xlim(-17, 1)
        ax.set_title(f"{mname} map, Q = {Q}", loc="left")
        ax.set_xlabel("log10 max |Δz| (test vectors × features)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{c}  {d}" for c, d in zip(ids, desc)], fontsize=7)
    axes[0].invert_yaxis()
    axes[1].legend(handles=[Patch(color="#4C72B0", label="predicted invariant"),
                            Patch(color="#DD8452", label="predicted to break"),
                            Line2D([], [], color="k", ls="--", lw=0.8, label="1e-8 (invariant below)"),
                            Line2D([], [], color="k", ls=":", lw=0.8, label="1e-4 (breaks above)")],
                   fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=200)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def finish(df, args, plot_only=False):
    for Q in sorted(df["Q"].unique()):
        plot(df, Q, os.path.join(OUT, f"invariance_Q{Q}"))
    if not plot_only:
        with open(os.path.join(OUT, "env.txt"), "w", encoding="utf-8") as f:
            f.write(f"run: {datetime.now().isoformat(timespec='seconds')}\n"
                    f"python {platform.python_version()}, pennylane {qml.__version__}, numpy {np.__version__}\n"
                    f"args: {vars(args)}\nPauliError available: {HAS_PAULI_ERROR}\n")

    table = df.pivot_table(index="case", columns=["Q", "map"], values="max_abs_dz", sort=False)
    table.to_csv(os.path.join(OUT, "invariance_table.csv"))
    print("\nmax |dz| per case (rows) by Q and map (columns):")
    print(table.to_string(float_format=lambda x: f"{x:.1e}"))

    conf = df["confirmed"].astype(bool)
    print("\nconfirmed / total per Q and map:")
    print(df.assign(confirmed=conf).groupby(["Q", "map"])["confirmed"].agg(["sum", "count"]).to_string())
    n_ok, n = int(conf.sum()), len(df)
    print(f"\n{n_ok}/{n} predictions confirmed.")
    if not HAS_PAULI_ERROR:
        print("note: qml.PauliError not available; I11 and the correlated term of I12 were skipped.")
    failed = df[~conf]
    if len(failed):
        print(failed[["Q", "map", "case", "predicted", "verdict", "max_abs_dz"]].to_string(index=False))
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", type=int, nargs="+", default=[4, 6])
    ap.add_argument("--n-fit", type=int, default=150)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot-only", action="store_true",
                    help="rebuild figures, table and summary from invariance_check.csv")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.plot_only:
        path = os.path.join(OUT, "invariance_check.csv")
        if not os.path.exists(path):
            sys.exit(f"[stop] {path} not found")
        finish(pd.read_csv(path), args, plot_only=True)
        return

    if min(args.qubits) < 3:
        sys.exit("[stop] the ring needs Q >= 3")
    print(f"pennylane {qml.__version__}; PauliError available: {HAS_PAULI_ERROR}", flush=True)

    rows, t0 = [], time.time()
    for Q in args.qubits:
        rng = np.random.default_rng(args.seed + Q)
        lim = np.pi / 4
        th_fit = np.clip(rng.normal(0.00, 0.30, (args.n_fit, Q)), -lim, lim)
        th_test = np.clip(rng.normal(0.10, 0.35, (args.n_test, Q)), -lim, lim)
        cases = make_cases(Q, np.random.default_rng(args.seed + 100 + Q))
        for entangling, mname in [(False, "shallow"), (True, "entangling")]:
            F_fit0 = features(Q, entangling, {}, th_fit)
            F_te0 = features(Q, entangling, {}, th_test)
            cf = max(closed_form_error(F_fit0, Q, entangling, th_fit),
                     closed_form_error(F_te0, Q, entangling, th_test))
            if cf > 1e-9:
                sys.exit(f"[stop] Q={Q} {mname}: simulator differs from closed form by {cf:.2e}")
            print(f"Q={Q} {mname}: closed-form check passed (max deviation {cf:.1e})", flush=True)
            Z0 = standardise(F_fit0, F_te0)
            for cid, label, spec_fit, spec_test, pred in cases:
                spec_test = spec_fit if spec_test is None else spec_test
                Z = standardise(features(Q, entangling, spec_fit, th_fit),
                                features(Q, entangling, spec_test, th_test))
                d = float(np.abs(Z - Z0).max())
                verdict = INV if d < TOL_INV else (BRK if d > TOL_BREAK else "UNCLEAR")
                ok = verdict == pred[mname]
                rows.append(dict(Q=Q, map=mname, case=cid, description=label,
                                 predicted=pred[mname], max_abs_dz=d, verdict=verdict, confirmed=ok))
                print(f"Q={Q} {mname:<10} {cid:<4} {label:<50} max|dz|={d:9.2e} "
                      f"{verdict:<9} {'ok' if ok else 'FAILED'}  [{time.time() - t0:5.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "invariance_check.csv"), index=False)
    finish(df, args)


if __name__ == "__main__":
    main() 