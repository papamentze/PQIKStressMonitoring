"""
 qad_core.py -- quantum isolation kernels for label-free, subject-independent stress monitoring.

 Every label-free detector is fitted to resting (baseline) physiology only and returns a continuous departure
 score; stress labels are used only for evaluation and by the supervised ceilings.

 Main components:
   * SuperNodeEncoder        -- fold-local encoding into at most six physiological super-nodes (one per qubit):
                                per-branch first principal component of the standardised features (sign-coherent),
                                then the parameter-free copula angle map (default, |theta| <= pi/4) or the legacy
                                pi*tanh(gamma*g) map.
   * QuantumKernel           -- fidelity kernel for the shallow and entangling maps; under noise the Hilbert-Schmidt
                                overlap Tr[rho rho'] as a SWAP test estimates it (readout error on the ancilla,
                                optional finite shots). readout_model="state" reproduces the legacy state-level readout model.
   * ProjectedReadout        -- per-qubit <X>, <Y> of the depth-1 IQP encoding: exact closed form when clean,
                                density-matrix simulation when noisy; readout error and shots act on the outcomes.
   * isolation_kernel_scores -- fidelity Q-IK, projected PQ-IK (baseline-standardised, self-calibrating) and the
                                Euclidean twin, all on the same sampled references.
   * QKME / QOCSVM           -- quantum baselines, each with an RBF matched twin.
   * conformal_pvalues       -- split-conformal calibration on baseline windows; debounced alarm rule.
   * run_fold / evaluate     -- leave-one-subject-out evaluation; optional mode P (onboarding centring).
   * tost_paired             -- paired TOST equivalence on per-subject differences.

 No quantum computational advantage is claimed: at Q <= 6 qubits every circuit here is classically simulable.

 Usage:
   python qad_core.py --dataset wesad --modality resp --seeds 42,7,123,2,11 --tag ms_wesad_resp --jobs 3
   python qad_core.py --dataset wesad --modality resp --noisy --no-supervised --no-deep-baselines
   python qad_core.py --quick --synthetic
"""

import argparse
import dataclasses
import hashlib
import os
import sys
import time
import warnings
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
import pennylane as qml
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVC, OneClassSVM

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from copula_encoding import CopulaAngleEncoder

warnings.filterwarnings("ignore")


#  CONFIG
@dataclass
class Config:
    # data
    data_dir: str = "Dataset"
    dataset: str = "wesad"
    modality: str = "hrv"
    out_root: str = "Output"

    # encoding / circuit
    n_qubits: int = 6
    layers: int = 1
    entangle_topology: str = "ring"
    maps: tuple = ("shallow", "entangle")
    supernode_mode: str = "pc1"          # "pc1" (sign-coherent, default) | "mean" (legacy branch mean)
    angle_mode: str = "copula"           # "copula" (parameter-free, |theta| <= pi/4) | "tanh" (legacy)
    copula_tail: float = 0.2             # share of the angle range reserved for out-of-baseline windows (a priori)
    gamma: float = 1.0                   # legacy tanh bandwidth (unused in copula mode)
    gamma_select: bool = True
    gamma_grid: tuple = (0.10, 0.20, 0.35, 0.55, 0.80, 1.10, 1.60, 2.40, 3.60)
    gamma_search_cap: int = 110
    pin_arm: str = None

    # LOSO / subsampling
    fit_cap: int = 350
    cal_cap: int = 250
    noisy_fit_cap: int = 200
    cal_frac: float = 0.35

    # mode P (secondary analysis): centre each subject's features on its own first N minutes of rest
    onboard_minutes: float = 0.0
    hop_sec: float = 5.0

    # Q-OCSVM
    nu_grid: tuple = (0.02, 0.05, 0.10, 0.20)
    nu_target: float = 0.10

    # isolation kernels
    iso_psi: int = 8
    iso_psi_set: tuple = (2, 4, 8, 16, 32)
    iso_t: int = 100
    iso_robust: bool = False
    iso_t_robust: int = 200
    iso_soft_target: float = 0.90
    pq_ik: bool = True                   # emit the projected quantum isolation kernel (PQ-IK)
    pq_mid_amp: float = 0.0              # negative control: amplitude damping before the ZZ layer
    pq_zz_eps: float = 0.0               # negative control: coherent ZZ over-rotation (rad)

    # conformal / alarm
    alpha: float = 0.10 
    debounce_m: int = 3

    # NISQ noise (realistic defaults; the legacy levels are set explicitly in diag_readout.py)
    depol_1q: float = 0.005
    depol_2q: float = 0.01
    amp_damp: float = 0.01
    phase_damp: float = 0.01
    readout_err: float = 0.02
    readout_model: str = "swap"          # "swap": error on measured outcomes | "state": legacy BitFlip on states
    kernel_shots: int = 0                # 0 = analytic

    # evaluation / stats
    n_boot: int = 2000
    ci_level: float = 0.95
    tost_margins: tuple = (0.01, 0.02, 0.03, 0.05)

    # run control
    deep_baselines: bool = True
    seed: int = 42
    jobs: int = 1
    noisy: bool = False
    supervised: bool = True
    quick: bool = False
    synthetic: bool = False
    tag: str = None

    branch_order: tuple = ("vagal", "sympathovagal", "interval", "nonlinear", "relativeRR", "other")

    def finalize(self):
        if str(self.modality).lower() == "eda" and tuple(self.branch_order) == HRV_ORDER:
            self.branch_order = EDA_ORDER
        elif str(self.modality).lower() == "resp" and tuple(self.branch_order) == HRV_ORDER:
            self.branch_order = RESP_ORDER
        if self.quick:
            self.fit_cap, self.cal_cap, self.noisy_fit_cap = 90, 70, 60
            self.n_boot = 300
        if self.tag is None:
            self.tag = f"qad_{self.dataset}_{self.modality}_L{self.layers}" + ("_noisy" if self.noisy else "")
        return self


# Condition string -> {BASE, AMUSE, STRESS}
#   WESAD : baseline / amusement / stress (TSST)             -> BASE / AMUSE / STRESS
#   SWELL : no-stress (N) / time-pressure (T) / interruption -> BASE / STRESS / STRESS
COND_MAP = {
    "baseline": "BASE", "rest": "BASE", "neutral": "BASE", "0": "BASE",
    "amusement": "AMUSE", "amused": "AMUSE", "fun": "AMUSE", "1": "AMUSE",
    "stress": "STRESS", "stressed": "STRESS", "tsst": "STRESS", "2": "STRESS",
    "nostress": "BASE", "no stress": "BASE", "n": "BASE", "rest hc": "BASE",
    "timepressure": "STRESS", "time pressure": "STRESS", "t": "STRESS",
    "interruption": "STRESS", "interruptions": "STRESS", "i": "STRESS",
}

LABEL_CANDS = ["condition", "Condition", "label", "Label", "state", "y", "Stress",
               "stress_condition", "blok", "Blok"]
SUBJ_CANDS = ["subject id", "subject_id", "subjectId", "subject", "Subject", "participant",
              "Participant", "PP", "pp", "pid", "ID", "id"]

BASE_HRV = [
    "MEAN_RR", "MEDIAN_RR", "SDRR", "RMSSD", "SDSD", "SDRR_RMSSD", "HR", "pNN25", "pNN50", "SD1", "SD2",
    "KURT", "SKEW", "MEAN_REL_RR", "MEDIAN_REL_RR", "SDRR_REL_RR", "RMSSD_REL_RR", "SDSD_REL_RR",
    "SDRR_RMSSD_REL_RR", "KURT_REL_RR", "SKEW_REL_RR", "VLF", "VLF_PCT", "LF", "LF_PCT", "LF_NU",
    "HF", "HF_PCT", "HF_NU", "TP", "LF_HF", "HF_LF", "sampen", "higuci",
]

# Features excluded from every encoding (decided label-free, before any stress label was examined)
EXCLUDE_FEATS = {
    "VLF", "VLF_PCT", "TP", "LF_PCT", "HF_PCT",      # VLF needs >= 5-min windows; these all contain it
    "SCR_RISETIME_MEAN", "SCR_HALF_RECOVERY",        # defined only when SCRs occur
    "PHASIC_AUC",                                    # undefined in the original tables when no SCR occurs
}

META_EXACT = {"subject", "participant", "pid", "id", "idx", "pp", "label", "condition", "state",
              "class", "target", "blok", "y", "n"}
META_PREFIX = ("unnamed", "time", "timestamp", "datetime", "date", "epoch", "window", "segment")
LABEL_TOKENS = {"label", "class", "condition", "state", "target", "stress", "sssq", "nasatlx",
                "blok", "annotation", "score"}


#  DATA LOADING
def _detect(cols, cands):
    low = {c.lower(): c for c in cols}
    for cand in cands:
        if cand in cols:
            return cand
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def load_dataset(cfg: Config):
    """
    Return (X, feat_cols, y_state, subjects). Rows keep file order, which is chronological within each subject.
    Imputation and scaling are fitted per fold on N_fit only.
    """
    path = os.path.join(cfg.data_dir, f"{cfg.dataset}_{cfg.modality}.csv")
    if not os.path.exists(path):
        if cfg.synthetic:
            print(f"   [synthetic] {path} not found -> generating synthetic cohort.")
            return _synthetic_cohort(cfg)
        raise FileNotFoundError(f"{path} not found. Build the feature tables with qad_build_features.py, "
                                f"or pass --synthetic to run on a synthetic cohort.")
    df = pd.read_csv(path)
    lab = _detect(df.columns, LABEL_CANDS)
    subj = _detect(df.columns, SUBJ_CANDS)
    if lab is None or subj is None:
        raise ValueError(f"{path}: need a condition column ({LABEL_CANDS}) and a subject column "
                         f"({SUBJ_CANDS}); found {lab}, {subj}.")

    def _norm(v):
        return str(v).strip().lower().replace("_", " ").replace("-", " ")

    state = np.array([COND_MAP.get(_norm(v), COND_MAP.get(_norm(v).replace(" ", ""), None))
                      for v in df[lab].values])
    keep = np.array([s is not None for s in state])
    if not keep.any():
        raise ValueError(f"{path}: no rows matched COND_MAP from column '{lab}'. "
                         f"Unique values seen: {sorted(map(str, pd.unique(df[lab])))[:12]}")

    mod = str(cfg.modality).lower()
    meta = {lab, subj}

    def _is_meta(c):
        cl = c.strip().lower().replace("-", " ").replace("_", " ")
        toks = set(cl.split())
        return (c in meta or cl in META_EXACT or cl.replace(" ", "") in META_EXACT
                or cl.startswith(META_PREFIX) or bool(toks & LABEL_TOKENS))

    if mod == "hrv":
        feats = [c for c in BASE_HRV if c in df.columns]
        if len(feats) < cfg.n_qubits:
            feats = [c for c in df.columns if not _is_meta(c) and pd.api.types.is_numeric_dtype(df[c])]
    else:
        feats = [c for c in df.columns if not _is_meta(c) and pd.api.types.is_numeric_dtype(df[c])]
    feats = [c for c in feats if c not in EXCLUDE_FEATS]
    if not feats:
        raise ValueError(f"{path}: no usable {cfg.modality} feature columns after removing meta columns.")

    X = (df.loc[keep, feats].apply(pd.to_numeric, errors="coerce")
         .replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64))
    y_state = state[keep]
    subjects = np.array([f"S{v}" for v in df.loc[keep, subj].values])
    nbr = len({branch_of(c, mod) for c in feats})
    print(f"   {cfg.dataset}/{cfg.modality}: {len(X)} windows | {len(feats)} {cfg.modality} feats -> {nbr} "
          f"branches | {len(np.unique(subjects))} subjects | states "
          f"{ {s: int((y_state == s).sum()) for s in ['BASE', 'AMUSE', 'STRESS']} }")
    return X, feats, y_state, subjects


def _synthetic_cohort(cfg: Config, n_subj=12, per_state=60):
    """Schema-faithful synthetic WESAD-like cohort for smoke tests only."""
    rng = np.random.default_rng(cfg.seed)
    feats = [c for c in BASE_HRV if c not in EXCLUDE_FEATS]
    D = len(feats)
    rows, states, subjects = [], [], []

    def grp(name):
        return np.array([_hrv_branch(c) == name for c in feats], float)

    symp = grp("sympathovagal") + grp("interval")
    vagal = grp("vagal")
    for s in range(n_subj):
        base_mu = rng.normal(0, 1, D) + rng.normal(0, 0.8, D)
        scale = rng.uniform(0.7, 1.4, D)
        for st, shift in [("BASE", 0.0), ("AMUSE", 0.6), ("STRESS", 1.5)]:
            mu = base_mu + shift * (symp - 0.5 * vagal)
            rows.append(rng.normal(mu, scale, (per_state, D)))
            states += [st] * per_state
            subjects += [f"S{s:02d}"] * per_state
    X = np.vstack(rows)
    X[rng.random(X.shape) < 0.01] = np.nan
    print(f"   [synthetic] {len(X)} windows | {D} feats | {n_subj} subjects.")
    return X, feats, np.array(states), np.array(subjects)


#  SUPER-NODE ENCODING
def _hrv_branch(col):
    u = col.upper()
    if "REL_RR" in u:
        return "relativeRR"
    if any(k in u for k in ["SAMPEN", "HIGUC", "KURT", "SKEW", "SD1"]):
        return "nonlinear"
    if any(k in u for k in ["RMSSD", "SDSD", "PNN", "HF"]):
        return "vagal"
    if any(k in u for k in ["LF", "VLF", "LF_HF", "HF_LF"]):
        return "sympathovagal"
    if any(k in u for k in ["RR", "SD2", "HR", "TP", "SDRR"]):
        return "interval"
    return "other"


def _eda_branch(col):
    """Electrodermal super-nodes: tonic, phasic, responserate, shape, variability, nonlinear."""
    u = col.upper()
    if u in ("EDA_MIN", "EDA_MAX"):
        return "tonic"                                   # skin-conductance levels, not dispersion
    if any(k in u for k in ["KURT", "SKEW", "SAMPEN", "ENTROP", "HIGUC", "HJORTH"]):
        return "nonlinear"
    if any(k in u for k in ["RISE", "RECOV", "HALF", "DECAY", "WIDTH", "ONSET"]):
        return "shape"
    if any(k in u for k in ["NSCR", "N_SCR", "SCR_N", "NUMSCR", "PEAK", "RATE", "FREQ", "COUNT", "NUM"]):
        return "responserate"
    if any(k in u for k in ["SCR", "PHASIC", "AMP"]):
        return "phasic"
    if any(k in u for k in ["SCL", "TONIC", "LEVEL"]):
        return "tonic"
    if any(k in u for k in ["STD", "_SD", "SD_", "RANGE", "MIN", "MAX", "SLOPE", "IQR", "VAR"]):
        return "variability"
    if any(k in u for k in ["MEAN", "MEDIAN", "EDA", "GSR"]):
        return "tonic"
    return "other"


def _resp_branch(col):
    """Respiration super-nodes: rate, interval, variability, amplitude, shape, nonlinear."""
    u = col.upper()
    if any(k in u for k in ["KURT", "SKEW", "SAMPEN", "ENTROP", "HIGUC"]):
        return "nonlinear"
    if any(k in u for k in ["IE_RATIO", "INHALE", "EXHALE", "INSP", "EXP", "RISE", "DUTY"]):
        return "shape"
    if any(k in u for k in ["AMP", "DEPTH", "EXCURSION"]):
        return "amplitude"
    if any(k in u for k in ["STD", "_SD", "SD_", "VAR", "RMSSD", "RANGE", "IQR", "RRV", "_CV"]):
        return "variability"
    if any(k in u for k in ["BBI", "INTERVAL", "PERIOD", "_BB"]):
        return "interval"
    if any(k in u for k in ["RATE", "FREQ", "BREATH", "DOM_"]):
        return "rate"
    return "other"


def branch_of(col, modality):
    m = str(modality).lower()
    if m == "eda":
        return _eda_branch(col)
    if m == "resp":
        return _resp_branch(col)
    return _hrv_branch(col)


HRV_ORDER = ("vagal", "sympathovagal", "interval", "nonlinear", "relativeRR", "other")
EDA_ORDER = ("tonic", "phasic", "responserate", "shape", "variability", "nonlinear", "other")
RESP_ORDER = ("rate", "interval", "variability", "amplitude", "shape", "nonlinear", "other")


class SuperNodeEncoder:
    """
    Fit-on-N_fit-only encoder: median impute -> standardise -> per-branch PC1 (sign-coherent) or branch mean ->
    standardise super-node signals -> copula angles (default) or pi*tanh(gamma*g) (legacy).
    Every statistic is estimated on the fit set and applied unchanged to calibration/test windows.
    """

    def __init__(self, feat_cols, cfg: Config):
        self.feat_cols = list(feat_cols)
        self.cfg = cfg
        assign = {c: branch_of(c, cfg.modality) for c in self.feat_cols}
        present = [b for b in cfg.branch_order if b in set(assign.values())]
        self.branches = present[: cfg.n_qubits]
        keep = set(self.branches)
        for c, b in assign.items():
            if b not in keep:
                assign[c] = self.branches[-1]
        self.assign = assign
        self.branch_idx = {b: [i for i, c in enumerate(self.feat_cols) if assign[c] == b] for b in self.branches}
        self.w_ = {}

    def fit(self, X):
        self.median_ = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isfinite(self.median_), self.median_, 0.0)
        Xi = self._impute(X)
        self.f_mu_, self.f_sd_ = Xi.mean(0), Xi.std(0)
        self.f_sd_[self.f_sd_ == 0] = 1.0
        Z = (Xi - self.f_mu_) / self.f_sd_
        self.w_ = {}
        if getattr(self.cfg, "supernode_mode", "pc1") == "pc1":
            for b, idx in self.branch_idx.items():
                if len(idx) > 1:
                    Zb = Z[:, idx] - Z[:, idx].mean(0)
                    _, _, Vt = np.linalg.svd(Zb, full_matrices=False)
                    v = Vt[0]
                    self.w_[b] = v * np.sign(v[np.argmax(np.abs(v))])
        G = self._to_branches(Z)
        self.g_mu_, self.g_sd_ = G.mean(0), G.std(0)
        self.g_sd_[self.g_sd_ == 0] = 1.0
        if getattr(self.cfg, "angle_mode", "copula") == "copula":
            self.copula_ = CopulaAngleEncoder(np.pi / 4, self.cfg.copula_tail).fit((G - self.g_mu_) / self.g_sd_)
        return self

    def _impute(self, X):
        Xi = X.copy()
        bad = ~np.isfinite(Xi)
        if bad.any():
            Xi[bad] = np.take(self.median_, np.where(bad)[1])
        return Xi

    def _to_branches(self, Xstd):
        G = np.zeros((Xstd.shape[0], len(self.branches)), np.float64)
        for j, b in enumerate(self.branches):
            idx = self.branch_idx[b]
            if not idx:
                continue
            w = self.w_.get(b)
            G[:, j] = Xstd[:, idx] @ w if w is not None else Xstd[:, idx].mean(1)
        return G

    def supernode_signals(self, X):
        """Standardised super-node signals (before the angle map)."""
        G = self._to_branches((self._impute(X) - self.f_mu_) / self.f_sd_)
        return (G - self.g_mu_) / self.g_sd_

    def transform_angles(self, X, gamma=None):
        G = self.supernode_signals(X)
        if getattr(self.cfg, "angle_mode", "copula") == "copula":
            return self.copula_.transform(G)               # no bandwidth: gamma is ignored
        g = self.cfg.gamma if gamma is None else float(gamma)
        return np.pi * np.tanh(g * G)


#  QUANTUM FEATURE MAPS + FIDELITY KERNEL
def _ring_edges(Q):
    if Q < 2:
        return []
    return [(i, (i + 1) % Q) for i in range(Q)] if Q > 2 else [(0, 1)]


def _full_edges(Q):
    return [(i, j) for i in range(Q) for j in range(i + 1, Q)]


def _coupling_edges(Q, topology):
    return _full_edges(Q) if topology == "full" else _ring_edges(Q)


class QuantumKernel:
    """
    Fidelity kernel k(x,x') = |<phi(x')|phi(x)>|^2.
    Noise-free: statevectors prepared once, Gram matrix read off as squared overlaps.
    Noisy: density matrices rho(x) on default.mixed; the kernel is Tr[rho rho'] as a SWAP test estimates it,
    with readout error on the ancilla (an exact rescaling by 1 - 2p) and optional binomial shot noise.
    readout_model="state" reproduces the legacy model (BitFlip applied to the data states).
    """

    def __init__(self, cfg: Config, feature_map="entangle", noisy=False, n_qubits=None):
        self.cfg = cfg
        self.Q = int(n_qubits) if n_qubits is not None else cfg.n_qubits
        self.L = cfg.layers
        self.map = feature_map
        self.noisy = noisy
        self.edges = _coupling_edges(self.Q, getattr(cfg, "entangle_topology", "ring"))
        self.rng_ = np.random.default_rng(int(getattr(cfg, "seed", 0)) + 7919)
        self._build_qnodes()
        self.ref_emb_ = None

    def _encode(self, theta):
        for _ in range(self.L):
            for q in range(self.Q):
                qml.Hadamard(q)
            for q in range(self.Q):
                qml.RZ(2.0 * theta[..., q], wires=q)
            if self.map == "entangle":
                for a, b in self.edges:
                    qml.IsingZZ(2.0 * theta[..., a] * theta[..., b], wires=[a, b])

    def _encode_noisy(self, theta):
        for _ in range(self.L):
            for q in range(self.Q):
                qml.Hadamard(q)
            for q in range(self.Q):
                qml.RZ(2.0 * theta[q], wires=q)
            if self.map == "entangle":
                for a, b in self.edges:
                    qml.IsingZZ(2.0 * theta[a] * theta[b], wires=[a, b])
            for q in range(self.Q):
                qml.DepolarizingChannel(self.cfg.depol_1q, wires=q)
                qml.AmplitudeDamping(self.cfg.amp_damp, wires=q)
                qml.PhaseDamping(self.cfg.phase_damp, wires=q)
            if self.map == "entangle":
                for a, b in self.edges:
                    qml.DepolarizingChannel(self.cfg.depol_2q, wires=a)
                    qml.DepolarizingChannel(self.cfg.depol_2q, wires=b)
        if getattr(self.cfg, "readout_model", "swap") == "state" and self.cfg.readout_err > 0:
            for q in range(self.Q):
                qml.BitFlip(self.cfg.readout_err, wires=q)

    def _build_qnodes(self):
        if not self.noisy:
            dev = qml.device("default.qubit", wires=self.Q)

            @qml.qnode(dev, interface="numpy")
            def _state(theta):
                self._encode(theta)
                return qml.state()

            self._state = _state
        else:
            dev = qml.device("default.mixed", wires=self.Q)

            @qml.qnode(dev, interface="numpy")
            def _rho(theta):
                self._encode_noisy(theta)
                return qml.density_matrix(wires=range(self.Q))

            self._rho = _rho

    def _embed(self, theta):
        theta = np.asarray(theta, np.float64)
        if not self.noisy:
            try:
                psi = np.asarray(self._state(theta))
                if psi.ndim == 1:
                    psi = psi[None, :]
                return psi
            except Exception:
                return np.array([np.asarray(self._state(t)) for t in theta])
        rhos = np.array([np.asarray(self._rho(t)) for t in theta])
        return rhos.reshape(len(theta), -1)

    def _overlap(self, A, B):
        if not self.noisy:
            return np.abs(A.conj() @ B.T) ** 2
        return np.real(A.conj() @ B.T)

    def _estimate(self, T):
        """Kernel estimate from the exact overlaps T."""
        if not self.noisy:
            return T
        if getattr(self.cfg, "readout_model", "swap") == "state":
            return self._finite_shot(T)
        p, S = float(self.cfg.readout_err), int(self.cfg.kernel_shots)
        P0 = np.clip(p + (1.0 - 2.0 * p) * (1.0 + T) / 2.0, 0.0, 1.0)
        if S > 0:
            P0 = self.rng_.binomial(S, P0) / S
        return 2.0 * P0 - 1.0

    def fit_reference(self, theta_fit):
        self.ref_emb_ = self._embed(theta_fit)
        return psd_repair(self._estimate(self._overlap(self.ref_emb_, self.ref_emb_)))

    def kernel_to_ref(self, theta):
        return self._estimate(self._overlap(self._embed(theta), self.ref_emb_))

    def _finite_shot(self, K):
        """Legacy Gaussian shot-noise model (readout_model='state' only)."""
        s = self.cfg.kernel_shots
        if not self.noisy or s <= 0:
            return K
        p = np.clip(K, 0, 1)
        K = K + self.rng_.normal(0, np.sqrt(np.maximum(p * (1 - p), 1e-9) / s), K.shape)
        return np.clip(K, 0, None)


def psd_repair(K):
    K = 0.5 * (K + K.T)
    w, V = np.linalg.eigh(K)
    w = np.clip(w, 0.0, None)
    return (V * w) @ V.T


#  LABEL-FREE BANDWIDTH SELECTION (legacy tanh encoding only)
def gram_offdiag_var(K):
    n = K.shape[0]
    if n < 3:
        return 0.0
    off = K[np.triu_indices(n, k=1)]
    off = off[np.isfinite(off)]
    return float(np.var(off)) if off.size else 0.0


def _oneclass_kernel_objective(K_fit, K_val):
    """Baseline-only bandwidth objective: coherence x tightness x collapse guard."""
    n = K_fit.shape[0]
    if n < 4 or K_val.size == 0:
        return -np.inf
    a_val = 1.0 - K_val.mean(axis=1)
    mu = float(np.mean(a_val))
    sd = float(np.std(a_val))
    coherence = float(np.clip(K_val.mean(), 0.0, 1.0))
    cv = sd / (abs(mu) + 1e-6)
    offdiag = float(K_fit[np.triu_indices(n, 1)].mean()) if n > 1 else 1.0
    collapse = float(np.clip(1.0 - offdiag, 0.0, 1.0))
    return coherence * (1.0 / (1.0 + cv)) * collapse


def select_gamma_labelfree(encoder, X_fit, cfg, feature_map, n_qubits, rng):
    """Pick the legacy angle bandwidth on baseline fit windows only. Copula mode has no bandwidth."""
    if getattr(cfg, "angle_mode", "copula") == "copula":
        return np.nan, {"gamma_grid": (), "gamma_score": (), "gamma_sel": np.nan}
    if not cfg.gamma_select:
        return cfg.gamma, {"gamma_grid": (), "gamma_score": ()}
    m = min(len(X_fit), cfg.gamma_search_cap)
    sub = X_fit if len(X_fit) <= m else X_fit[rng.choice(len(X_fit), m, replace=False)]
    n = len(sub)
    perm = rng.permutation(n)
    cut = max(4, int(0.7 * n))
    fi, vi = perm[:cut], perm[cut:]
    if len(vi) < 3:
        fi = vi = perm
    qk = QuantumKernel(cfg, feature_map=feature_map, noisy=False, n_qubits=n_qubits)
    best_g, best_s, scores = cfg.gamma_grid[0], -np.inf, []
    for g in cfg.gamma_grid:
        try:
            th_f = encoder.transform_angles(sub[fi], gamma=g)
            th_v = encoder.transform_angles(sub[vi], gamma=g)
            qk.fit_reference(th_f)
            K_val = qk.kernel_to_ref(th_v)
            K_fit_g = qk._overlap(qk.ref_emb_, qk.ref_emb_)
            s = _oneclass_kernel_objective(np.abs(K_fit_g), K_val)
        except Exception:
            scores.append(np.nan)
            continue
        scores.append(s)
        if np.isfinite(s) and s > best_s + 1e-12:
            best_s, best_g = s, g
    return float(best_g), {"gamma_grid": tuple(cfg.gamma_grid), "gamma_score": tuple(scores),
                           "gamma_sel": float(best_g)}


def _select_gamma_rbf_labelfree(th_fit, cfg, rng):
    """Label-free RBF bandwidth for the matched twin, same objective as the quantum arm."""
    n = len(th_fit)
    if n < 6:
        return 1.0 / max(1, th_fit.shape[1])
    perm = rng.permutation(n)
    cut = max(4, int(0.7 * n))
    fi, vi = perm[:cut], perm[cut:]
    if len(vi) < 3:
        fi = vi = perm
    base = 1.0 / max(1, th_fit.shape[1])
    grid = [base * f for f in (0.1, 0.2, 0.35, 0.55, 0.8, 1.1, 1.6, 2.4, 3.6)]
    best_g, best_s = grid[0], -np.inf
    for g in grid:
        Kf = rbf_kernel(th_fit[fi], th_fit[fi], gamma=g)
        Kv = rbf_kernel(th_fit[vi], th_fit[fi], gamma=g)
        s = _oneclass_kernel_objective(Kf, Kv)
        if np.isfinite(s) and s > best_s + 1e-12:
            best_s, best_g = s, g
    return float(best_g)


def select_nu(K_fit, cfg: Config, rng):
    """Select nu on N_fit only: flagged fraction on held-out normals closest to nu_target."""
    n = K_fit.shape[0]
    idx = rng.permutation(n)
    cut = max(10, int(0.7 * n))
    tr, va = idx[:cut], idx[cut:]
    best, best_gap = cfg.nu_grid[0], np.inf
    for nu in cfg.nu_grid:
        try:
            oc = OneClassSVM(kernel="precomputed", nu=nu).fit(K_fit[np.ix_(tr, tr)])
            flag = float((oc.predict(K_fit[np.ix_(va, tr)]) == -1).mean())
            gap = abs(flag - cfg.nu_target)
            if gap < best_gap:
                best, best_gap = nu, gap
        except Exception:
            continue
    return best


def select_C_qsvm(K, y, rng, Cs=(0.1, 1.0, 10.0), folds=3):
    """Supervised ceiling only: inner stratified-CV AUROC choice of C."""
    try:
        n = len(y)
        if len(np.unique(y)) < 2 or n < 2 * folds:
            return 1.0
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(rng.integers(1 << 31)))
        best_C, best_auc = 1.0, -np.inf
        for C in Cs:
            aucs = []
            for tr, va in skf.split(np.zeros(n), y):
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                    continue
                m = SVC(kernel="precomputed", C=C).fit(K[np.ix_(tr, tr)], y[tr])
                aucs.append(roc_auc_score(y[va], m.decision_function(K[np.ix_(va, tr)])))
            if aucs and np.mean(aucs) > best_auc:
                best_auc, best_C = float(np.mean(aucs)), C
        return best_C
    except Exception:
        return 1.0


class DeepOneClass:
    """Autoencoder ('ae') and the legacy 'deepsvdd' score (distance to the mean autoencoder code, without the Deep SVDD objective), fitted on baseline fit windows only. The legacy score is not reported; the paper's Deep SVDD row comes from check_deepsvdd.py."""

    def __init__(self, kind, cfg: Config):
        self.kind = kind
        self.cfg = cfg

    def fit(self, Xfit):
        d = Xfit.shape[1]
        hidden = max(2, d // 2)
        self.mu_ = Xfit.mean(0)
        self.sd_ = Xfit.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = (Xfit - self.mu_) / self.sd_
        self.ae_ = MLPRegressor(hidden_layer_sizes=(max(d, 8), hidden, max(d, 8)), activation="tanh",
                                solver="adam", alpha=1e-4, learning_rate_init=1e-3, max_iter=4000,
                                early_stopping=True, n_iter_no_change=25, validation_fraction=0.15,
                                tol=1e-5, random_state=self.cfg.seed)
        self.ae_.fit(Z, Z)
        if self.kind == "deepsvdd":
            self.center_ = self._latent(Z).mean(axis=0)
        return self

    def _latent(self, Z):
        A = Z
        coefs, inter = self.ae_.coefs_, self.ae_.intercepts_
        for i in range(len(coefs) // 2):
            A = np.tanh(A @ coefs[i] + inter[i])
        return A

    def score(self, X):
        Z = (X - self.mu_) / self.sd_
        if self.kind == "ae":
            return ((Z - self.ae_.predict(Z)) ** 2).mean(axis=1)
        return ((self._latent(Z) - self.center_) ** 2).sum(axis=1)


class QOCSVM:
    def __init__(self, nu):
        self.model = OneClassSVM(kernel="precomputed", nu=nu)

    def fit(self, K_fit):
        self.model.fit(K_fit)
        return self

    def score(self, K_to_fit):
        return -self.model.decision_function(K_to_fit)


class QKME:
    def fit(self, K_fit):
        return self

    def score(self, K_to_fit):
        return 1.0 - K_to_fit.mean(axis=1)


#  PROJECTED READOUT (PQ-IK)
def iqp_bloch_closed_form(theta, edges):
    """Exact <X_k>, <Y_k> of H -> RZ(2 theta_k) -> IsingZZ(2 theta_a theta_b) on |0>^Q. Shape (n, 2Q)."""
    shrink = np.ones_like(theta)
    for a, b in edges:
        c = np.cos(2.0 * theta[:, a] * theta[:, b])
        shrink[:, a] *= c
        shrink[:, b] *= c
    return np.hstack([shrink * np.cos(2.0 * theta), shrink * np.sin(2.0 * theta)])


class ProjectedReadout:
    """
    Per-window X/Y expectations of the depth-1 IQP encoding: exact closed form when clean, density-matrix
    simulation when noisy. Readout error acts on the measured +-1 outcomes; shots are exact binomial draws.
    """

    def __init__(self, cfg, feature_map, noisy, n_qubits):
        self.cfg, self.Q, self.noisy = cfg, int(n_qubits), noisy
        self.edges = _coupling_edges(self.Q, cfg.entangle_topology) if feature_map == "entangle" else []
        if noisy:
            Q, edges = self.Q, self.edges
            mid_amp = float(getattr(cfg, "pq_mid_amp", 0.0))
            zz_eps = float(getattr(cfg, "pq_zz_eps", 0.0))

            @qml.qnode(qml.device("default.mixed", wires=Q), interface="numpy")
            def _xy(th):
                for q in range(Q):
                    qml.Hadamard(q)
                    qml.RZ(2.0 * th[q], wires=q)
                    if mid_amp > 0:
                        qml.AmplitudeDamping(mid_amp, wires=q)
                for a, b in edges:
                    qml.IsingZZ(2.0 * th[a] * th[b] + zz_eps, wires=[a, b])
                for q in range(Q):
                    qml.DepolarizingChannel(cfg.depol_1q, wires=q)
                    qml.AmplitudeDamping(cfg.amp_damp, wires=q)
                    qml.PhaseDamping(cfg.phase_damp, wires=q)
                for a, b in edges:
                    qml.DepolarizingChannel(cfg.depol_2q, wires=a)
                    qml.DepolarizingChannel(cfg.depol_2q, wires=b)
                return [qml.expval(qml.PauliX(q)) for q in range(Q)] + [qml.expval(qml.PauliY(q)) for q in range(Q)]

            self._xy = _xy

    def measure(self, theta, rng):
        if not self.noisy:
            return iqp_bloch_closed_form(np.asarray(theta, np.float64), self.edges)
        M = np.array([np.asarray(self._xy(t), dtype=float) for t in theta])
        M = (1.0 - 2.0 * float(self.cfg.readout_err)) * M
        S = int(self.cfg.kernel_shots)
        if S > 0:
            M = 2.0 * rng.binomial(S, np.clip((1.0 + M) / 2.0, 0.0, 1.0)) / S - 1.0
        return M


#  QUANTUM ISOLATION KERNELS
ISO_QUANTUM_ARM = "UQ:entangle:clean:IK"
ISO_CLASSICAL_ARM = "UC:IK-matched"


def _iso_neg_sqdist(A, B):
    aa = np.einsum("ij,ij->i", A, A)[:, None]
    bb = np.einsum("ij,ij->i", B, B)[None, :]
    return -(aa + bb - 2.0 * (A @ B.T))


def _iso_cells(sim_to_refs, ref_cols):
    return np.argmax(sim_to_refs[:, ref_cols], axis=1)


def _iso_soft_membership(sim_to_refs, ref_cols, beta):
    s = beta * sim_to_refs[:, ref_cols]
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / (e.sum(axis=1, keepdims=True) + 1e-12)


def _iso_idk_anomaly(cells_fit, cells_query, psi):
    t, n_fit = cells_fit.shape
    sim = np.zeros(cells_query.shape[1], dtype=np.float64)
    for m in range(t):
        frac = np.bincount(cells_fit[m], minlength=psi).astype(np.float64) / n_fit
        sim += frac[cells_query[m]]
    sim /= t
    return 1.0 - sim


def _iso_idk_soft(M_fit_list, M_query_list):
    t = len(M_fit_list)
    sim = np.zeros(M_query_list[0].shape[0], dtype=np.float64)
    for m in range(t):
        sim += M_query_list[m] @ M_fit_list[m].mean(axis=0)
    sim /= t
    return 1.0 - sim


def _iso_twin_name(feature_map, robust=False):
    suff = "IKr" if robust else "IK"
    if feature_map == "entangle" and not robust:
        return ISO_CLASSICAL_ARM
    return f"UC:{feature_map}-{suff}-matched"


def isolation_kernel_scores(enc, X, fit_idx, cal_idx, test_idx, cfg, Qn, rng, gamma,
                            feature_map="entangle", noisy=False):
    """
    Multi-psi IDK anomaly scores for three partitions that share the same sampled references:
      UQ:<map>:<tag>:IK    fidelity-nearest reference (fidelity Q-IK)
      UQ:<map>:<tag>:PQIK  nearest reference in baseline-standardised projected X/Y features (PQ-IK)
      UC twin              Euclidean-nearest reference in angle space
    Optional soft-assignment variant (IKr) when cfg.iso_robust is True.
    """
    psi_set = tuple(getattr(cfg, "iso_psi_set", (2, 4, 8, 16, 32)))
    t = int(getattr(cfg, "iso_t", 100))
    th_fit = enc.transform_angles(X[fit_idx], gamma=gamma)
    th_cal = enc.transform_angles(X[cal_idx], gamma=gamma)
    th_test = enc.transform_angles(X[test_idx], gamma=gamma)
    n_fit = len(th_fit)
    if n_fit < 4:
        return {}
    psi_set = tuple(sorted({max(2, min(int(p), n_fit)) for p in psi_set}))

    qk = QuantumKernel(cfg, feature_map=feature_map, noisy=noisy, n_qubits=Qn)
    qk.fit_reference(th_fit)
    Kq_ff = np.abs(qk.kernel_to_ref(th_fit))
    Kq_cf = np.abs(qk.kernel_to_ref(th_cal))
    Kq_tf = np.abs(qk.kernel_to_ref(th_test))
    Dc_ff = _iso_neg_sqdist(th_fit, th_fit)
    Dc_cf = _iso_neg_sqdist(th_cal, th_fit)
    Dc_tf = _iso_neg_sqdist(th_test, th_fit)

    def _std_over_psi(FF, CF, TF):
        acc_cal = np.zeros(len(th_cal))
        acc_test = np.zeros(len(th_test))
        for psi in psi_set:
            cf = np.empty((t, n_fit), np.int64)
            cc = np.empty((t, len(th_cal)), np.int64)
            ct = np.empty((t, len(th_test)), np.int64)
            for m in range(t):
                R = _psi_refs[psi][m]
                cf[m] = _iso_cells(FF, R)
                cc[m] = _iso_cells(CF, R)
                ct[m] = _iso_cells(TF, R)
            a_fit = _iso_idk_anomaly(cf, cf, psi)
            mu = float(a_fit.mean())
            sd = float(a_fit.std()) + 1e-9
            acc_cal += (_iso_idk_anomaly(cf, cc, psi) - mu) / sd
            acc_test += (_iso_idk_anomaly(cf, ct, psi) - mu) / sd
        n = len(psi_set)
        return acc_cal / n, acc_test / n

    def _std_over_psi_soft(FF, CF, TF, beta):
        acc_cal = np.zeros(len(th_cal))
        acc_test = np.zeros(len(th_test))
        for psi in psi_set:
            Mf, Mc, Mt = [], [], []
            for m in range(t_r):
                R = _psi_refs_soft[psi][m]
                Mf.append(_iso_soft_membership(FF, R, beta))
                Mc.append(_iso_soft_membership(CF, R, beta))
                Mt.append(_iso_soft_membership(TF, R, beta))
            a_fit = _iso_idk_soft(Mf, Mf)
            mu = float(a_fit.mean())
            sd = float(a_fit.std()) + 1e-9
            acc_cal += (_iso_idk_soft(Mf, Mc) - mu) / sd
            acc_test += (_iso_idk_soft(Mf, Mt) - mu) / sd
        n = len(psi_set)
        return acc_cal / n, acc_test / n

    _psi_refs = {psi: [rng.choice(n_fit, size=psi, replace=False) for _ in range(t)] for psi in psi_set}
    tag = "noisy" if noisy else "clean"
    out = {}

    aq_cal, aq_test = _std_over_psi(Kq_ff, Kq_cf, Kq_tf)
    ac_cal, ac_test = _std_over_psi(Dc_ff, Dc_cf, Dc_tf)
    out[f"UQ:{feature_map}:{tag}:IK"] = (aq_cal, aq_test)
    out[_iso_twin_name(feature_map)] = (ac_cal, ac_test)

    if getattr(cfg, "pq_ik", True):
        pr = ProjectedReadout(cfg, feature_map, noisy, Qn)
        Mf, Mc, Mt = pr.measure(th_fit, rng), pr.measure(th_cal, rng), pr.measure(th_test, rng)
        mu, sd = Mf.mean(0), Mf.std(0)
        sd[sd == 0] = 1.0
        Zf, Zc, Zt = (Mf - mu) / sd, (Mc - mu) / sd, (Mt - mu) / sd     # baseline standardisation
        out[f"UQ:{feature_map}:{tag}:PQIK"] = _std_over_psi(
            _iso_neg_sqdist(Zf, Zf), _iso_neg_sqdist(Zc, Zf), _iso_neg_sqdist(Zt, Zf))

    if bool(getattr(cfg, "iso_robust", False)):
        t_r = int(getattr(cfg, "iso_t_robust", 200))
        target = float(getattr(cfg, "iso_soft_target", 0.90))
        _psi_refs_soft = {psi: [rng.choice(n_fit, size=psi, replace=False) for _ in range(t_r)]
                          for psi in psi_set}

        def _select_beta(FF):
            R = _psi_refs_soft[psi_set[-1]][0]
            lo, hi = 1e-2, 1e4
            for _ in range(22):
                mid = np.sqrt(lo * hi)
                conc = float(_iso_soft_membership(FF, R, mid).max(axis=1).mean())
                if conc < target:
                    lo = mid
                else:
                    hi = mid
            return np.sqrt(lo * hi)

        rq_cal, rq_test = _std_over_psi_soft(Kq_ff, Kq_cf, Kq_tf, _select_beta(Kq_ff))
        rc_cal, rc_test = _std_over_psi_soft(Dc_ff, Dc_cf, Dc_tf, _select_beta(Dc_ff))
        out[f"UQ:{feature_map}:{tag}:IKr"] = (rq_cal, rq_test)
        out[_iso_twin_name(feature_map, robust=True)] = (rc_cal, rc_test)
    return out


#  CONFORMAL CALIBRATION + ALARM RULE
def conformal_pvalues(a_cal, a_test):
    """Split-conformal p(x) = (1 + #{a_cal >= a(x)}) / (c + 1); returns (p, 1 - p)."""
    c = len(a_cal)
    counts = (a_cal[None, :] >= a_test[:, None]).sum(axis=1)
    p = (1.0 + counts) / (c + 1.0)
    return p, 1.0 - p


def alarm_metrics(p_seq, is_stress_seq, alpha, m):
    """Alarm at i iff p <= alpha for m consecutive windows ending at i (time-ordered session)."""
    below = (p_seq <= alpha).astype(int)
    sustained = np.zeros_like(below)
    run = 0
    for i, b in enumerate(below):
        run = run + 1 if b else 0
        sustained[i] = 1 if run >= m else 0
    onset = np.argmax(is_stress_seq) if is_stress_seq.any() else None
    base_mask = ~is_stress_seq
    far = float(sustained[base_mask].mean()) if base_mask.any() else np.nan
    latency = None
    if onset is not None:
        post = np.where(sustained[onset:] == 1)[0]
        latency = int(post[0]) if len(post) else None
    return latency, far


#  EVALUATION METRICS
def calibration_metrics(pi, y, n_bins=15):
    pi = np.clip(pi, 1e-7, 1 - 1e-7)
    nll = float(-(y * np.log(pi) + (1 - y) * np.log(1 - pi)).mean())
    brier = float(brier_score_loss(y, pi)) if len(np.unique(y)) > 1 else float(((pi - y) ** 2).mean())
    order = np.argsort(pi)
    ece, n = 0.0, len(pi)
    for b in np.array_split(order, min(n_bins, max(1, n))):
        if len(b) == 0:
            continue
        ece += (len(b) / n) * abs(pi[b].mean() - y[b].mean())
    return float(ece), nll, brier


def ranking_metrics(pi, y):
    """AUROC, AUPRC, balanced accuracy at pi >= 0.5 (legacy), prevalence and prevalence-normalised AUPRC."""
    if len(np.unique(y)) < 2:
        return dict(auprc=np.nan, auroc=np.nan, bacc=np.nan,
                    prevalence=float(np.mean(y)) if len(y) else np.nan, auprc_norm=np.nan)
    prev = float(np.mean(y))
    ap = float(average_precision_score(y, pi))
    apn = (ap - prev) / (1.0 - prev) if prev < 1.0 else np.nan
    return dict(auprc=ap, auroc=float(roc_auc_score(y, pi)),
                bacc=float(balanced_accuracy_score(y, (pi >= 0.5).astype(int))),
                prevalence=prev, auprc_norm=float(apn))


def operating_point_metrics(p_det, y_det, alpha):
    """Sensitivity, specificity and balanced accuracy at the deployed threshold p <= alpha."""
    flag = p_det <= alpha
    sens = float(flag[y_det == 1].mean()) if (y_det == 1).any() else np.nan
    spec = float(1.0 - flag[y_det == 0].mean()) if (y_det == 0).any() else np.nan
    return dict(sens_alpha=sens, spec_alpha=spec, bacc_alpha=0.5 * (sens + spec))


#  LOSO ENGINE
def _subject_split(subjects, cal_frac, rng):
    uniq = np.unique(subjects)
    rng.shuffle(uniq)
    n_cal = max(1, int(round(cal_frac * len(uniq))))
    return set(uniq[:n_cal])


def _cap(idx, cap, rng):
    if cap and len(idx) > cap:
        return rng.choice(idx, size=cap, replace=False)
    return idx

def personalise(X, y_state, subjects, cfg):
    """
    Mode P (secondary): centre every feature on the subject's own first N minutes of rest.
    Pre-specified for WESAD HRV and RESP only: additive centring removes their person-level offsets
    (heart rate, breathing rate). EDA differs between people multiplicatively and its amplitude features are
    zero-inflated, so additive centring is not applied to it (label-free diagnostic, test_copula.py).
    The held-out subject's onboarding windows are returned in `onboard` and excluded from evaluation.
    """
    if str(cfg.dataset).lower() != "wesad":
        raise ValueError("Mode P is pre-specified for WESAD only (baseline-first, chronological rows).")
    if str(cfg.modality).lower() not in ("hrv", "resp"):
        raise ValueError("Mode P is pre-specified for WESAD HRV and RESP only.")
    n_on = int(round(cfg.onboard_minutes * 60.0 / cfg.hop_sec))
    Xp = X.copy()
    onboard = np.zeros(len(X), bool)
    for s in np.unique(subjects):
        first = np.where((subjects == s) & (y_state == "BASE"))[0][:n_on]
        if len(first) < 2:
            continue
        med = np.nanmedian(X[first], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        rows = subjects == s
        Xp[rows] = X[rows] - med
        onboard[first] = True
    return Xp, onboard 


def run_fold(s_test, X, feats, y_state, subjects, cfg: Config, exclude=None):
    """One LOSO fold. Returns (list-of-arm-rows, trajectory-payload)."""
    rng = np.random.default_rng(cfg.seed + int(hashlib.md5(str(s_test).encode()).hexdigest()[:8], 16) % 10000)
    is_test = subjects == s_test
    train_mask = (~is_test) & (y_state == "BASE")
    cal_subj = _subject_split(subjects[train_mask], cfg.cal_frac, rng)
    fit_idx = np.where(train_mask & ~np.isin(subjects, list(cal_subj)))[0]
    cal_idx = np.where(train_mask & np.isin(subjects, list(cal_subj)))[0]
    test_idx = np.where(is_test if exclude is None else (is_test & ~exclude))[0]    # chronological
    if len(fit_idx) < 10 or len(cal_idx) < 10 or len(test_idx) < 5:
        return [], None
    fit_idx = _cap(fit_idx, cfg.fit_cap, rng)
    cal_idx = _cap(cal_idx, cfg.cal_cap, rng)

    enc = SuperNodeEncoder(feats, cfg).fit(X[fit_idx])
    Qn = len(enc.branches)
    th_fit = enc.transform_angles(X[fit_idx])
    th_cal = enc.transform_angles(X[cal_idx])
    th_test = enc.transform_angles(X[test_idx])
    st_test = y_state[test_idx]
    det = np.isin(st_test, ["BASE", "STRESS"])
    y_det = (st_test[det] == "STRESS").astype(int)
    amuse = st_test == "AMUSE"
    is_stress_seq = st_test == "STRESS"

    rows, traj_payload = [], []
    g_twin = cfg.gamma

    def finalize(arm, a_cal, a_test, store_traj=False, gamma_sel=np.nan):
        p_all, pi = conformal_pvalues(a_cal, a_test)
        rm = ranking_metrics(pi[det], y_det)
        op = operating_point_metrics(p_all[det], y_det, cfg.alpha)
        ece, nll, brier = calibration_metrics(pi[det], y_det)
        amuse_far = float((p_all[amuse] <= cfg.alpha).mean()) if amuse.any() else np.nan
        lat, far = alarm_metrics(p_all, is_stress_seq, cfg.alpha, cfg.debounce_m)
        rows.append(dict(subject=s_test, arm=arm, n_fit=len(fit_idx), n_cal=len(cal_idx), n_test=int(det.sum()),
                         **rm, **op, ece=ece, nll=nll, brier=brier, amuse_far=amuse_far,
                         latency=lat if lat is not None else np.nan, far=far, gamma_sel=gamma_sel))
        if store_traj:
            return dict(arm=arm, subject=s_test, pi=pi, is_stress=is_stress_seq.astype(int),
                        onset=int(np.argmax(is_stress_seq)) if is_stress_seq.any() else -1, alpha=cfg.alpha)
        return None

    # ARM 1: unsupervised quantum
    for noisy in [False] + ([True] if cfg.noisy else []):
        f_idx = _cap(fit_idx, cfg.noisy_fit_cap, rng) if noisy else fit_idx
        c_idx = _cap(cal_idx, cfg.noisy_fit_cap, rng) if noisy else cal_idx
        t_raw = X[test_idx]
        keep = None
        if noisy:
            keep = np.sort(_cap(np.arange(len(test_idx)), 220, rng))
            t_raw = X[test_idx][keep]
        for fmap in cfg.maps:
            g_sel, _ = select_gamma_labelfree(enc, X[f_idx], cfg, fmap, Qn, rng)
            if not noisy and fmap == "shallow":
                g_twin = g_sel
            tf_g = enc.transform_angles(X[f_idx], gamma=g_sel)
            tc_g = enc.transform_angles(X[c_idx], gamma=g_sel)
            tt_g = enc.transform_angles(t_raw, gamma=g_sel)
            tag = f"UQ:{fmap}:{'noisy' if noisy else 'clean'}"

            if noisy:
                if not os.environ.get("QAD_NOISY_IK_ONLY"):
                    qk = QuantumKernel(cfg, feature_map=fmap, noisy=True, n_qubits=Qn)
                    K_fit = qk.fit_reference(tf_g)
                    _run_capped(rows, cfg, tag, K_fit, qk.kernel_to_ref(tc_g), qk.kernel_to_ref(tt_g),
                                st_test, keep, rng, s_test, gamma_sel=g_sel)
                if not os.environ.get("QAD_NO_NOISY_IK"):
                    seed_iso = int(rng.integers(1 << 31))
                    st_cap = st_test[keep]
                    for iso_noisy, lab in ((True, None), (False, ":cleancap:")):
                        try:
                            iso = isolation_kernel_scores(enc, X, f_idx, c_idx, test_idx[keep], cfg, Qn,
                                                          np.random.default_rng(seed_iso), g_sel,
                                                          feature_map=fmap, noisy=iso_noisy)
                        except Exception as ex:
                            print(f"   [noisy isolation-kernel arm skipped ({fmap}, noisy={iso_noisy}): {ex}]")
                            continue
                        for arm, (ac, at) in iso.items():
                            if arm.startswith("UQ:"):
                                name = arm if lab is None else arm.replace(":clean:", lab)
                                _finalize_capped_scores(rows, cfg, st_cap, s_test, g_sel, name, ac, at, len(f_idx))
                continue

            qk = QuantumKernel(cfg, feature_map=fmap, noisy=False, n_qubits=Qn)
            K_fit = qk.fit_reference(tf_g)
            K_cal = qk.kernel_to_ref(tc_g)
            K_test = qk.kernel_to_ref(tt_g)
            nu = select_nu(K_fit, cfg, rng)
            if (cfg.pin_arm is None) or (cfg.pin_arm == f"{fmap}:OCSVM"):
                oc = QOCSVM(nu).fit(K_fit)
                tp = finalize(f"{tag}:OCSVM", oc.score(K_cal), oc.score(K_test), store_traj=True, gamma_sel=g_sel)
                if tp is not None:
                    traj_payload.append(tp)
            if (cfg.pin_arm is None) or (cfg.pin_arm == f"{fmap}:KME"):
                km = QKME().fit(K_fit)
                tp = finalize(f"{tag}:KME", km.score(K_cal), km.score(K_test), store_traj=True, gamma_sel=g_sel)
                if tp is not None:
                    traj_payload.append(tp)
            try:
                for arm, (ac, at) in isolation_kernel_scores(enc, X, fit_idx, cal_idx, test_idx, cfg, Qn, rng,
                                                             g_sel, feature_map=fmap).items():
                    tp = finalize(arm, ac, at, store_traj=arm.startswith("UQ:"), gamma_sel=g_sel)
                    if tp is not None:
                        traj_payload.append(tp)
            except Exception as ex:
                print(f"   [isolation-kernel arm skipped ({fmap}): {ex}]")

    # ARM 2: unsupervised classical
    rbf = OneClassSVM(kernel="rbf", gamma="scale", nu=cfg.nu_target).fit(th_fit)
    finalize("UC:RBF-OCSVM", -rbf.decision_function(th_cal), -rbf.decision_function(th_test))
    iso_f = IsolationForest(n_estimators=200, random_state=cfg.seed, n_jobs=1).fit(th_fit)
    finalize("UC:IForest", -iso_f.score_samples(th_cal), -iso_f.score_samples(th_test))

    # matched classical-kernel twins (same angles, same label-free selection machinery)
    try:
        tf_t = enc.transform_angles(X[fit_idx], gamma=g_twin)
        tc_t = enc.transform_angles(X[cal_idx], gamma=g_twin)
        tt_t = enc.transform_angles(X[test_idx], gamma=g_twin)
        g_rbf = _select_gamma_rbf_labelfree(tf_t, cfg, rng)
        Kf = psd_repair(rbf_kernel(tf_t, tf_t, gamma=g_rbf))
        ocm = OneClassSVM(kernel="precomputed", nu=select_nu(Kf, cfg, rng)).fit(Kf)
        finalize("UC:RBF-OCSVM-matched",
                 -ocm.decision_function(rbf_kernel(tc_t, tf_t, gamma=g_rbf)),
                 -ocm.decision_function(rbf_kernel(tt_t, tf_t, gamma=g_rbf)))
        finalize("UC:RBF-KME-matched",
                 1.0 - rbf_kernel(tc_t, tf_t, gamma=g_rbf).mean(axis=1),
                 1.0 - rbf_kernel(tt_t, tf_t, gamma=g_rbf).mean(axis=1))
    except Exception as ex:
        print(f"   [matched classical-kernel twin skipped: {ex}]")

    if cfg.deep_baselines:
        try:
            ae = DeepOneClass("ae", cfg).fit(th_fit)
            finalize("UC:AE", ae.score(th_cal), ae.score(th_test))
            dsvdd = DeepOneClass("deepsvdd", cfg).fit(th_fit)
            finalize("UC:DeepSVDD", dsvdd.score(th_cal), dsvdd.score(th_test))
        except Exception as ex:
            print(f"   [deep baselines skipped: {ex}]")

    # ARM 3: supervised ceilings, trained on fit subjects only (calibrated on unseen subjects)
    if cfg.supervised:
        sup_mask = (~is_test) & np.isin(y_state, ["BASE", "STRESS"]) & ~np.isin(subjects, list(cal_subj))
        sup_idx = _cap(np.where(sup_mask)[0], cfg.fit_cap, rng)
        y_sup = (y_state[sup_idx] == "STRESS").astype(int)
        if len(np.unique(y_sup)) == 2:
            g_sup, _ = select_gamma_labelfree(enc, X[sup_idx], cfg, "entangle", Qn, rng)
            th_sup = enc.transform_angles(X[sup_idx], gamma=g_sup)
            th_cal_q = enc.transform_angles(X[cal_idx], gamma=g_sup)
            th_test_q = enc.transform_angles(X[test_idx], gamma=g_sup)
            qk = QuantumKernel(cfg, feature_map="entangle", noisy=False, n_qubits=Qn)
            Ksup = qk.fit_reference(th_sup)
            svc = SVC(kernel="precomputed", C=select_C_qsvm(Ksup, y_sup, rng)).fit(Ksup, y_sup)
            finalize("S:QSVM", svc.decision_function(qk.kernel_to_ref(th_cal_q)),
                     svc.decision_function(qk.kernel_to_ref(th_test_q)), gamma_sel=g_sup)
            rf = RandomForestClassifier(n_estimators=300, random_state=cfg.seed, n_jobs=1)
            rf.fit(enc.transform_angles(X[sup_idx]), y_sup)
            finalize("S:RF", rf.predict_proba(th_cal)[:, 1], rf.predict_proba(th_test)[:, 1])
    return rows, traj_payload


def _finalize_capped_scores(rows, cfg, st, s_test, gamma_sel, arm, a_cal, a_test, n_fit):
    """Finalize one arm on the NISQ-capped, chronologically ordered test slice `st`."""
    det = np.isin(st, ["BASE", "STRESS"])
    y_det = (st[det] == "STRESS").astype(int)
    amuse = st == "AMUSE"
    p_all, pi = conformal_pvalues(a_cal, a_test)
    rm = ranking_metrics(pi[det], y_det)
    op = operating_point_metrics(p_all[det], y_det, cfg.alpha)
    ece, nll, brier = calibration_metrics(pi[det], y_det)
    amf = float((p_all[amuse] <= cfg.alpha).mean()) if amuse.any() else np.nan
    lat, far = alarm_metrics(p_all, st == "STRESS", cfg.alpha, cfg.debounce_m)
    rows.append(dict(subject=s_test, arm=arm, n_fit=n_fit, n_cal=len(a_cal), n_test=int(det.sum()),
                     **rm, **op, ece=ece, nll=nll, brier=brier, amuse_far=amf,
                     latency=lat if lat is not None else np.nan, far=far, gamma_sel=gamma_sel))


def _run_capped(rows, cfg, tag, K_fit, K_cal, K_test, st_test, keep, rng, s_test, gamma_sel=np.nan):
    """Noisy Q-OCSVM and Q-KME on the capped test slice."""
    st = st_test[keep]
    nu = select_nu(K_fit, cfg, rng)
    fmap = tag.split(":")[1]
    if (cfg.pin_arm is None) or (cfg.pin_arm == f"{fmap}:OCSVM"):
        oc = QOCSVM(nu).fit(K_fit)
        _finalize_capped_scores(rows, cfg, st, s_test, gamma_sel, f"{tag}:OCSVM",
                                oc.score(K_cal), oc.score(K_test), K_fit.shape[0])
    if (cfg.pin_arm is None) or (cfg.pin_arm == f"{fmap}:KME"):
        km = QKME().fit(K_fit)
        _finalize_capped_scores(rows, cfg, st, s_test, gamma_sel, f"{tag}:KME",
                                km.score(K_cal), km.score(K_test), K_fit.shape[0])


#  STATISTICS
def bootstrap_ci(values, n_boot, level, rng):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return float(np.quantile(means, lo)), float(np.quantile(means, hi))


def paired_wilcoxon_holm(perfold, metric, contrasts):
    rows = []
    for a, b in contrasts:
        pa = perfold[perfold.arm == a][["subject", metric]].dropna()
        pb = perfold[perfold.arm == b][["subject", metric]].dropna()
        m = pd.merge(pa, pb, on="subject", suffixes=("_a", "_b"))
        if len(m) < 5:
            rows.append(dict(contrast=f"{a} vs {b}", n=len(m), median_diff=np.nan, p_raw=np.nan))
            continue
        d = m[f"{metric}_a"].values - m[f"{metric}_b"].values
        try:
            _, p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        except Exception:
            p = np.nan
        rows.append(dict(contrast=f"{a} vs {b}", n=len(m), median_diff=float(np.median(d)), p_raw=float(p)))
    out = pd.DataFrame(rows)
    valid = out["p_raw"].notna()
    if valid.any():
        ps = out.loc[valid, "p_raw"].values
        order = np.argsort(ps)
        k = len(ps)
        adj = np.empty(k)
        run = 0.0
        for rank, oi in enumerate(order):
            run = max(run, (k - rank) * ps[oi])
            adj[oi] = min(run, 1.0)
        out.loc[valid, "p_holm"] = adj
    return out


def tost_paired(perfold, metric, contrasts, margins):
    """
    Paired two one-sided tests on per-subject differences d_i = metric_a - metric_b. Subjects are the
    independent units under LOSO, so the standard error is the ordinary paired standard error over subjects.
    """
    rows = []
    for a, b in contrasts:
        pa = perfold[perfold.arm == a][["subject", metric]].dropna()
        pb = perfold[perfold.arm == b][["subject", metric]].dropna()
        m = pd.merge(pa, pb, on="subject", suffixes=("_a", "_b"))
        if len(m) < 5:
            continue
        d = m[f"{metric}_a"].values - m[f"{metric}_b"].values
        nfold = len(d)
        mean = float(d.mean())
        dfree = nfold - 1
        se = float(d.std(ddof=1) / np.sqrt(nfold)) if nfold > 1 else np.nan
        half = float(stats.t.ppf(0.95, dfree) * se) if np.isfinite(se) else np.nan
        for delta in margins:
            if not np.isfinite(se) or se == 0:
                p_tost, equiv = np.nan, False
            else:
                p_lo = stats.t.sf((mean + delta) / se, dfree)
                p_hi = stats.t.cdf((mean - delta) / se, dfree)
                p_tost = max(p_lo, p_hi)
                equiv = bool(p_tost < 0.05)
            rows.append(dict(contrast=f"{a} vs {b}", margin_pp=delta * 100, n=nfold, mean_diff=mean, se=se,
                             ci90_lo=mean - half, ci90_hi=mean + half,
                             p_tost=float(p_tost) if np.isfinite(p_tost) else np.nan, equivalent=equiv))
    return pd.DataFrame(rows)


#  ORCHESTRATION
def evaluate(cfg: Config):
    X, feats, y_state, subjects = load_dataset(cfg)
    exclude = None
    if getattr(cfg, "onboard_minutes", 0.0) > 0:
        X, exclude = personalise(X, y_state, subjects, cfg)
        print(f"   mode P: features centred on each subject's first {cfg.onboard_minutes:g} min of rest; "
              f"{int(exclude.sum())} onboarding windows excluded from evaluation")
    uniq = np.unique(subjects)
    print(f"\n LOSO over {len(uniq)} subjects | maps={cfg.maps} | angles={cfg.angle_mode} | "
          f"noisy={'on' if cfg.noisy else 'off'} | supervised={'on' if cfg.supervised else 'off'} | jobs={cfg.jobs}")
    t0 = time.time()

    def _one(s):
        try:
            return run_fold(s, X, feats, y_state, subjects, cfg, exclude)
        except Exception as ex:
            print(f"   [fold {s}] error: {ex}")
            return [], None

    if cfg.jobs > 1:
        results = Parallel(n_jobs=cfg.jobs, backend="loky", verbose=5)(delayed(_one)(s) for s in uniq)
    else:
        results = []
        for i, s in enumerate(uniq):
            r = _one(s)
            print(f"   fold {i + 1}/{len(uniq)} ({s}): {len(r[0])} arm-rows [{time.time() - t0:.0f}s]")
            results.append(r)

    rows, trajs = [], []
    for r, tps in results:
        rows.extend(r)
        if tps:
            trajs.extend(tps)
    perfold = pd.DataFrame(rows)
    print(f" done: {len(perfold)} arm-rows in {time.time() - t0:.0f}s.")
    return perfold, trajs, (X, feats, y_state, subjects)


#  SUMMARY, FIGURES, TABLES
METRICS = ["auprc", "auprc_norm", "prevalence", "auroc", "bacc", "sens_alpha", "spec_alpha", "bacc_alpha",
           "ece", "nll", "brier", "amuse_far", "latency", "far"]
HIGHER_BETTER = {"auprc", "auroc", "bacc", "sens_alpha", "spec_alpha", "bacc_alpha"}


def summarize(perfold, cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for arm, g in perfold.groupby("arm"):
        rec = dict(arm=arm, n_folds=g["subject"].nunique())
        for met in METRICS:
            v = g[met].astype(float).values
            rec[met] = np.nanmean(v) if np.isfinite(v).any() else np.nan
            rec[f"{met}_lo"], rec[f"{met}_hi"] = bootstrap_ci(v, cfg.n_boot, cfg.ci_level, rng)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("auprc", ascending=False).reset_index(drop=True)


def fig_trajectory(trajs, fig_dir, best_arm=None):
    if not trajs:
        return
    pool = [t for t in trajs if t["arm"] == best_arm] if best_arm else trajs
    if not pool:
        pool = trajs
    tp = max(pool, key=lambda t: len(t["pi"]))
    pi, onset = tp["pi"], tp["onset"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(pi))
    ax.plot(x, pi, lw=1.6, color="#2c3e50", label=r"$\hat\pi(x)=1-p(x)$")
    ax.fill_between(x, 0, pi, where=tp["is_stress"].astype(bool), color="#e74c3c", alpha=0.12, label="true stress")
    if onset >= 0:
        ax.axvline(onset, color="#e74c3c", ls="--", lw=1.2, label="stress onset")
    ax.axhline(1 - tp["alpha"], color="#7f8c8d", ls=":", lw=1.0, label=rf"alarm level $1-\alpha={1 - tp['alpha']:.2f}$")
    ax.set_xlabel("window index (chronological session)")
    ax.set_ylabel(r"anomaly probability $\hat\pi$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Continuous monitoring trajectory ({tp['arm']}, subj {tp['subject']})")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.grid(alpha=0.25)
    _save(fig, fig_dir, "fig1_trajectory")


def fig_perfold_box(perfold, fig_dir, metric="auprc"):
    arms = perfold.groupby("arm")[metric].mean().sort_values(ascending=False).index.tolist()
    data = [perfold[perfold.arm == a][metric].dropna().values for a in arms]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bp = ax.boxplot(data, vert=True, patch_artist=True, showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#aed6f1")
        patch.set_alpha(0.8)
    ax.set_xticks(range(1, len(arms) + 1))
    ax.set_xticklabels(arms, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Per-subject {metric.upper()} across arms (LOSO)")
    _chance_line(ax, perfold, metric, axis="h")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    _save(fig, fig_dir, f"fig2_perfold_{metric}")


def _chance_line(ax, perfold, metric, axis="h"):
    if metric == "auprc":
        val = float(np.nanmean(perfold["prevalence"])) if "prevalence" in perfold else None
        lab = f"chance = prevalence ({val:.2f})" if val is not None else None
    elif metric in ("auroc", "bacc", "bacc_alpha"):
        val, lab = 0.5, "chance (0.50)"
    elif metric == "auprc_norm":
        val, lab = 0.0, "chance (0.00)"
    else:
        val, lab = None, None
    if val is None:
        return
    if axis == "h":
        ax.axhline(val, color="#7f8c8d", ls="--", lw=1, label=lab)
    else:
        ax.axvline(val, color="#7f8c8d", ls="--", lw=1, label=lab)


def fig_summary_bars(summary, fig_dir, metric="auprc", perfold=None):
    s = summary.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    y = np.arange(len(s))
    err = np.vstack([s[metric] - s[f"{metric}_lo"], s[f"{metric}_hi"] - s[metric]])
    colors = ["#2c3e50" if a.startswith("UQ") else "#e67e22" if a.startswith("UC") else "#27ae60" for a in s["arm"]]
    ax.barh(y, s[metric], xerr=err, color=colors, alpha=0.85, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(s["arm"], fontsize=7)
    ax.set_xlabel(f"{metric.upper()} (mean +/- 95% CI)")
    ax.set_title(f"{metric.upper()} by arm  (blue=quantum, orange=classical, green=supervised)")
    if perfold is not None:
        _chance_line(ax, perfold, metric, axis="v")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(alpha=0.25, axis="x")
    plt.tight_layout()
    _save(fig, fig_dir, f"fig3_summary_{metric}")


def fig_reliability(trajs, fig_dir, n_bins=10, best_arm=None):
    if not trajs:
        return
    pool = [t for t in trajs if t["arm"] == best_arm] if best_arm else trajs
    if not pool:
        pool = trajs
    pi = np.concatenate([t["pi"] for t in pool])
    y = np.concatenate([t["is_stress"] for t in pool]).astype(float)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="perfect")
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pi >= lo) & (pi < hi) if hi < 1 else (pi >= lo) & (pi <= hi)
        if m.sum() >= 5:
            xs.append(pi[m].mean())
            ys.append(y[m].mean())
    ax.plot(xs, ys, "o-", color="#2c3e50", lw=1.6, label=f"{pool[0]['arm']}")
    ax.set_xlabel("predicted anomaly probability")
    ax.set_ylabel("empirical stress frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Calibration of the monitoring output")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    _save(fig, fig_dir, "fig4_reliability")


def fig_noise_compare(summary, fig_dir, metric="auprc"):
    q = summary[summary.arm.str.startswith("UQ")].copy()
    if not q["arm"].str.contains(":noisy:").any():
        return
    q["base"] = q["arm"].str.replace(":clean:", ":", regex=False).str.replace(":noisy:", ":", regex=False)
    clean = q[q.arm.str.contains(":clean:")].set_index("base")[metric]
    noisy = q[q.arm.str.contains(":noisy:")].set_index("base")[metric]
    common = clean.index.intersection(noisy.index)
    if len(common) == 0:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    xx = np.arange(len(common))
    w = 0.38
    ax.bar(xx - w / 2, clean[common].values, w, label="noise-free", color="#2c3e50")
    ax.bar(xx + w / 2, noisy[common].values, w, label="NISQ", color="#c0392b", alpha=0.85)
    ax.set_xticks(xx)
    ax.set_xticklabels([c.replace("UQ:", "") for c in common], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel(metric.upper())
    ax.set_title("Noise robustness (quantum arms)")
    ax.legend(frameon=False)
    plt.tight_layout()
    _save(fig, fig_dir, f"fig5_noise_{metric}")


def _arm_subject_ci(perfold, arm, metric, n_boot=2000, level=0.95, seed=0):
    v = perfold[perfold.arm == arm].groupby("subject")[metric].mean().values
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    mu = float(v.mean())
    if len(v) < 2:
        return mu, mu, mu
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return mu, float(np.quantile(bs, lo)), float(np.quantile(bs, hi))


def fig_quantum_ranking(perfold, fig_dir, metric="auroc"):
    arms = [a for a in perfold.arm.unique() if a.startswith("UQ:")]
    if len(arms) < 2:
        return
    st = [(a, *_arm_subject_ci(perfold, a, metric)) for a in arms]
    st = [s for s in st if np.isfinite(s[1])]
    st.sort(key=lambda r: r[1])
    names = [s[0].replace("UQ:", "") for s in st]
    mu = np.array([s[1] for s in st])
    lo = np.array([s[2] for s in st])
    hi = np.array([s[3] for s in st])
    err = np.vstack([mu - lo, hi - mu])
    best = len(st) - 1
    colors = ["#16a085" if i == best else "#2c3e50" for i in range(len(st))]
    fig, ax = plt.subplots(figsize=(8.2, 0.55 * len(st) + 1.7))
    ax.barh(np.arange(len(st)), mu, xerr=err, color=colors, alpha=0.88, capsize=3, error_kw=dict(lw=1))
    for i, (m_, h_) in enumerate(zip(mu, hi)):
        ax.text(h_ + 0.006, i, f"{m_:.3f}", va="center", fontsize=9, fontweight="bold" if i == best else "normal")
    ax.set_yticks(np.arange(len(st)))
    ax.set_yticklabels(names, fontsize=8)
    _chance_line(ax, perfold, metric, axis="v")
    ax.set_xlabel(f"{metric.upper()} (mean +/- 95% CI, subject bootstrap)")
    ax.set_title("Quantum anomaly detectors ranked  (green = best quantum arm)")
    ax.grid(alpha=0.25, axis="x")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    plt.tight_layout()
    _save(fig, fig_dir, f"fig6_quantum_ranking_{metric}")


def _save(fig, fig_dir, name):
    fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"   figure -> {name}.png/.pdf")


def write_tables(summary, contrasts_df, tost_df, tab_dir):
    cols = [("auprc", "AUPRC"), ("auroc", "AUROC"), ("bacc_alpha", "bACC@a"), ("sens_alpha", "Sens@a"),
            ("spec_alpha", "Spec@a"), ("ece", "ECE"), ("amuse_far", "AMUSE-FAR"), ("far", "FAR")]
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\hline",
             "Arm & " + " & ".join(h for _, h in cols) + r" \\", r"\hline"]
    for _, r in summary.iterrows():
        cells = ["--" if not np.isfinite(r[key]) else f"{r[key]:.3f}" for key, _ in cols]
        lines.append(r["arm"].replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(tab_dir, "table_summary.tex"), "w") as f:
        f.write("\n".join(lines))
    contrasts_df.to_csv(os.path.join(tab_dir, "stats_contrasts.csv"), index=False)
    tost_df.to_csv(os.path.join(tab_dir, "equivalence_tost.csv"), index=False)
    print("   tables -> table_summary.tex, stats_contrasts.csv, equivalence_tost.csv")


#  MAIN
def best_quantum_arm(perfold, metric="auprc"):
    """Descriptive only (headline figures); confirmatory inference uses the pre-specified arm."""
    uq = [a for a in perfold.arm.unique() if a.startswith("UQ:") and ":clean:" in a]
    if not uq:
        uq = [a for a in perfold.arm.unique() if a.startswith("UQ:")]
    if not uq:
        return None
    return perfold[perfold.arm.isin(uq)].groupby("arm")[metric].mean().idxmax()


def _pick_arm(perfold, prefix, prefer=("entangle", "KME")):
    arms = [a for a in perfold.arm.unique() if a.startswith(prefix)]
    if not arms:
        return None
    for p in prefer:
        cand = [a for a in arms if p in a]
        if cand:
            arms = cand
    return sorted(arms)[0]


def build_contrasts(perfold):
    uq = best_quantum_arm(perfold) or _pick_arm(perfold, "UQ", prefer=("clean", "KME"))
    uc = _pick_arm(perfold, "UC", prefer=("IForest",))
    sup = _pick_arm(perfold, "S:", prefer=("QSVM",))
    contrasts = []
    if uq and uc:
        contrasts.append((uq, uc))
    if uq and sup:
        contrasts.append((uq, sup))
    sh = _pick_arm(perfold, "UQ:shallow", prefer=("clean", "KME"))
    en = _pick_arm(perfold, "UQ:entangle", prefer=("clean", "KME"))
    if sh and en and sh != en:
        contrasts.append((en, sh))
    present = set(perfold.arm.unique())
    for qa, tw in ((ISO_QUANTUM_ARM, ISO_CLASSICAL_ARM),
                   ("UQ:shallow:clean:IK", "UC:shallow-IK-matched"),
                   ("UQ:entangle:clean:PQIK", ISO_CLASSICAL_ARM),
                   ("UQ:shallow:clean:PQIK", "UC:shallow-IK-matched")):
        if qa in present and tw in present:
            contrasts.append((qa, tw))
    return contrasts


def main(cfg: Config):
    cfg.finalize()
    if cfg.jobs > 1:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(v, "1")
    out_dir = os.path.join(cfg.out_root, cfg.tag)
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)
    print("=" * 78)
    print(f" QAD-STRESS  |  run='{cfg.tag}'  ->  {out_dir}/")
    print("=" * 78)

    perfold, trajs, _ = evaluate(cfg)
    if perfold.empty:
        print(" no results produced; aborting.")
        return None
    perfold.to_csv(os.path.join(out_dir, "perfold.csv"), index=False)
    summary = summarize(perfold, cfg)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    contrasts = build_contrasts(perfold)
    contrasts_df = paired_wilcoxon_holm(perfold, "auroc", contrasts) if contrasts else pd.DataFrame()
    tost_df = (pd.concat([tost_paired(perfold, mt, contrasts, cfg.tost_margins).assign(metric=mt)
                          for mt in ("auroc", "auprc", "bacc_alpha")], ignore_index=True)
               if contrasts else pd.DataFrame())

    feat = best_quantum_arm(perfold)
    if feat:
        print(f" featured quantum arm (descriptive): {feat}")
    fig_trajectory(trajs, fig_dir, best_arm=feat)
    fig_perfold_box(perfold, fig_dir, "auroc")
    fig_summary_bars(summary, fig_dir, "auroc", perfold=perfold)
    fig_summary_bars(summary, fig_dir, "auprc_norm", perfold=perfold)
    fig_reliability(trajs, fig_dir, best_arm=feat)
    fig_noise_compare(summary, fig_dir, "auroc")
    fig_quantum_ranking(perfold, fig_dir, "auroc")
    fig_quantum_ranking(perfold, fig_dir, "auprc")
    write_tables(summary, contrasts_df, tost_df, tab_dir)

    print("\n" + "=" * 78 + "\n SUMMARY (mean over LOSO folds)\n" + "=" * 78)
    show = summary[["arm", "auroc", "auprc", "auprc_norm", "bacc_alpha", "sens_alpha", "spec_alpha",
                    "far", "amuse_far"]].copy()
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if not contrasts_df.empty:
        print("\n PAIRED WILCOXON (AUROC) + Holm:")
        print(contrasts_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if not tost_df.empty:
        print("\n TOST EQUIVALENCE (per-subject paired SE):")
        print(tost_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n all artifacts -> {out_dir}/")
    return summary


#  MULTI-SEED VALIDATION
_MS_FAMILIES = {"parity": ["bacc_alpha", "auroc"], "specificity": ["far", "amuse_far"],
                "calibration": ["ece", "brier"]}
_MS_COMPARATORS = ["UC:IForest", "UC:RBF-OCSVM", "UC:AE", "UC:DeepSVDD", "S:RF"]
_MS_HIGHER_BETTER = {"bacc", "bacc_alpha", "auroc", "auprc"}


def _holm_adjust(pvals):
    p = np.array([x if np.isfinite(x) else 1.0 for x in pvals], float)
    order = np.argsort(p)
    k = len(p)
    adj = np.empty(k)
    run = 0.0
    for rank, oi in enumerate(order):
        run = max(run, (k - rank) * p[oi])
        adj[oi] = min(run, 1.0)
    return adj


def _ms_best_quantum(pf, metric="auroc"):
    uq = ([a for a in pf.arm.unique() if a.startswith("UQ:") and ":clean:" in a]
          or [a for a in pf.arm.unique() if a.startswith("UQ:")])
    return pf[pf.arm.isin(uq)].groupby("arm")[metric].mean().idxmax() if uq else None


def _paired_effect(pf, a, b, metric):
    x = pf[pf.arm == a][["subject", metric]].dropna()
    y = pf[pf.arm == b][["subject", metric]].dropna()
    m = pd.merge(x, y, on="subject", suffixes=("_a", "_b"))
    if len(m) < 5:
        return dict(diff=np.nan, p=np.nan, rbc=np.nan, n=len(m))
    d = m[f"{metric}_a"].values - m[f"{metric}_b"].values
    if metric not in _MS_HIGHER_BETTER:
        d = -d
    try:
        _, p = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    except ValueError:
        p = 1.0
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return dict(diff=float(np.median(d)), p=float(p), rbc=float((pos - neg) / max(1, pos + neg)), n=len(m))


def multiseed_validate(base_cfg, seeds):
    """Run the full pipeline once per seed; write Output/<base_tag>_multiseed/ stability and persistence reports."""
    base = base_cfg
    base.finalize()
    base_tag = base.tag
    out_dir = os.path.join(base.out_root, f"{base_tag}_multiseed")
    os.makedirs(out_dir, exist_ok=True)

    seed_pf = {}
    for s in seeds:
        cfg_s = dataclasses.replace(base, seed=s, tag=f"{base_tag}_s{s}")
        print("\n" + "#" * 78 + f"\n#  SEED {s}\n" + "#" * 78)
        main(cfg_s)
        pth = os.path.join(cfg_s.out_root, cfg_s.tag, "perfold.csv")
        if os.path.isfile(pth):
            seed_pf[s] = pd.read_csv(pth)
    seeds = sorted(seed_pf)
    if not seeds:
        raise SystemExit("multiseed: no per-seed perfold.csv produced.")

    metrics_all = ["bacc_alpha", "auroc", "auprc", "far", "amuse_far", "ece", "brier"]
    arms = sorted(set().union(*[set(pf.arm.unique()) for pf in seed_pf.values()]))
    srows = []
    for arm in arms:
        rec = {"arm": arm, "n_seeds": len(seeds)}
        for mt in metrics_all:
            per = np.array([float(np.nanmean(seed_pf[s][seed_pf[s].arm == arm][mt]))
                            if mt in seed_pf[s] and (seed_pf[s].arm == arm).any()
                            and seed_pf[s][seed_pf[s].arm == arm][mt].notna().any() else np.nan
                            for s in seeds], float)
            rec[f"{mt}_mean"] = float(np.nanmean(per)) if np.isfinite(per).any() else np.nan
            rec[f"{mt}_sd"] = float(np.nanstd(per, ddof=1)) if np.isfinite(per).sum() > 1 else 0.0
        srows.append(rec)
    stab = pd.DataFrame(srows)
    stab.to_csv(os.path.join(out_dir, "stability.csv"), index=False)

    qs = [_ms_best_quantum(seed_pf[s]) for s in seeds]
    q_modal = max(set(qs), key=qs.count)
    comps = [c for c in _MS_COMPARATORS if all(c in seed_pf[s].arm.values for s in seeds)]
    L = [f"# Multi-seed validation -- {base.dataset}/{base.modality}",
         f"Seeds: {seeds}.  Quantum arm (modal, descriptive): **{q_modal}**",
         "Each contrast Holm-corrected within its metric family per seed.\n"]
    prows = []
    for fam, mets in _MS_FAMILIES.items():
        L.append(f"## {fam.capitalize()}")
        for mt in mets:
            per_seed = {}
            for s in seeds:
                qa = _ms_best_quantum(seed_pf[s])
                recs = [_paired_effect(seed_pf[s], qa, c, mt) for c in comps]
                ph = _holm_adjust([r["p"] for r in recs])
                per_seed[s] = {c: {**r, "p": pp} for c, pp, r in zip(comps, ph, recs)}
            for c in comps:
                diffs = np.array([per_seed[s][c]["diff"] for s in seeds], float)
                ps = np.array([per_seed[s][c]["p"] for s in seeds], float)
                rbcs = np.array([per_seed[s][c]["rbc"] for s in seeds], float)
                if not np.isfinite(diffs).any():
                    continue
                nsig = int(np.nansum(ps < 0.05))
                same = bool(np.all(np.sign(diffs[np.isfinite(diffs)]) == np.sign(np.nanmedian(diffs))))
                verdict = "ROBUST" if nsig == len(seeds) and same else "PARTIAL" if nsig >= 1 else "not significant"
                sd = float(np.nanstd(diffs, ddof=1)) if np.isfinite(diffs).sum() > 1 else 0.0
                L.append(f"- {mt.upper()} vs {c}: diff = {np.nanmean(diffs):+.3f} +/- {sd:.3f}, "
                         f"rbc = {np.nanmean(rbcs):+.2f}, significant in {nsig}/{len(seeds)} seeds -> **{verdict}**")
                prows.append(dict(family=fam, metric=mt, comparator=c, diff_mean=float(np.nanmean(diffs)),
                                  diff_sd=sd, rbc_mean=float(np.nanmean(rbcs)), n_sig=nsig, n_seeds=len(seeds),
                                  verdict=verdict))
        L.append("")
    with open(os.path.join(out_dir, "validation_report.md"), "w") as f:
        f.write("\n".join(L))
    pd.DataFrame(prows).to_csv(os.path.join(out_dir, "persistence.csv"), index=False)
    print("\n" + "=" * 78 + f"\n MULTI-SEED VALIDATION (seeds={seeds})\n" + "=" * 78)
    print(pd.DataFrame(prows).to_string(index=False, float_format=lambda v: f"{v:.3f}")
          if prows else "(no comparators present)")
    print(f"\n artifacts -> {out_dir}/")
    return out_dir


def parse_args():
    ap = argparse.ArgumentParser(description="Label-free quantum anomaly detection for subject-independent stress monitoring.")
    ap.add_argument("--data-dir", default="Dataset")
    ap.add_argument("--dataset", default="wesad")
    ap.add_argument("--modality", default="hrv")
    ap.add_argument("--qubits", type=int, default=6)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--entangle-topology", default="ring", choices=["ring", "full"])
    ap.add_argument("--angle-mode", default="copula", choices=["copula", "tanh"])
    ap.add_argument("--copula-tail", type=float, default=0.2)
    ap.add_argument("--supernode-mode", default="pc1", choices=["pc1", "mean"])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--no-gamma-select", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--debounce", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--noisy", action="store_true")
    ap.add_argument("--depol-1q", type=float, default=0.005)
    ap.add_argument("--depol-2q", type=float, default=0.01)
    ap.add_argument("--amp-damp", type=float, default=0.01)
    ap.add_argument("--phase-damp", type=float, default=0.01)
    ap.add_argument("--readout-err", type=float, default=0.02)
    ap.add_argument("--readout-model", default="swap", choices=["swap", "state"])
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--no-pq", action="store_true", help="skip the PQ-IK arm")
    ap.add_argument("--pq-mid-amp", type=float, default=0.0)
    ap.add_argument("--pq-zz-eps", type=float, default=0.0)
    ap.add_argument("--onboard-minutes", type=float, default=0.0, help="mode P (WESAD only); 0 = off")
    ap.add_argument("--no-supervised", action="store_true")
    ap.add_argument("--no-deep-baselines", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default=None, help="comma-separated seeds, e.g. 42,7,123,2,11")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--pin-arm", default=None)
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    cfg = Config(
        data_dir=a.data_dir, dataset=a.dataset, modality=a.modality, n_qubits=a.qubits, layers=a.layers,
        entangle_topology=a.entangle_topology, angle_mode=a.angle_mode, copula_tail=a.copula_tail,
        supernode_mode=a.supernode_mode, gamma=a.gamma, gamma_select=not a.no_gamma_select,
        alpha=a.alpha, debounce_m=a.debounce, jobs=a.jobs, noisy=a.noisy,
        depol_1q=a.depol_1q, depol_2q=a.depol_2q, amp_damp=a.amp_damp, phase_damp=a.phase_damp,
        readout_err=a.readout_err, readout_model=a.readout_model, kernel_shots=a.shots,
        pq_ik=not a.no_pq, pq_mid_amp=a.pq_mid_amp, pq_zz_eps=a.pq_zz_eps, onboard_minutes=a.onboard_minutes,
        supervised=not a.no_supervised, deep_baselines=not a.no_deep_baselines,
        quick=a.quick, synthetic=a.synthetic, seed=a.seed, tag=a.tag, pin_arm=a.pin_arm,
    )
    if a.seeds:
        multiseed_validate(cfg, [int(s) for s in a.seeds.split(",") if s.strip()])
    else:
        main(cfg)