"""
 qad_build_features.py -- raw signals  ->  qad_core.py feature CSVs
 Turns the RAW wearable physiology of WESAD and SWELL-KW into the five per-window feature tables consumed by qad_core.load_dataset():
     Dataset/wesad_hrv.csv   Dataset/wesad_eda.csv  Dataset/wesad_resp.csv   Dataset/swell_hrv.csv   Dataset/swell_eda.csv

 Each row = one analysis window. Columns:
     subject     integer subject id   (qad_core turns this into "S<id>")
     condition   baseline|stress|amusement  (WESAD)  &  no_stress|time_pressure|interruption  (SWELL)   -> COND_MAP
     <features>  HRV or EDA features whose NAMES match qad_core's branch routers (_hrv_branch / _eda_branch) so the autonomic / electrodermal super-node encoding lines up.

 DESIGN PRINCIPLES (so the downstream LOSO stays leakage-free):
   * NO scaling, NO imputation here. qad_core fits those per fold on the training subjects only. We emit raw feature values; non-finite -> NaN.
   * Windows NEVER straddle a condition boundary: we segment each recording into maximal runs of a single label, then slide windows inside each run.
   * ONE identical extractor for both datasets -> features are comparable across WESAD and SWELL (essential for cross-dataset generalization claims).

 SEGMENTATION:  window = 60 s, hop = 5 s  (continuous-monitoring stream; 60 s is shorter than the ~2 min recommended for LF-band HRV).

 LABEL FRAMING:  BASE = normal (train), STRESS = anomaly (eval), AMUSE = held-out specificity probe (WESAD only).

 DEPENDENCIES: numpy, scipy, pandas (required); neurokit2 (optional, used for R-peak + EDA decomposition if present -- a robust pure-scipy fallback is built in and is what runs when neurokit2 is absent).

 USAGE:
   python qad_build_features.py --wesad-root "Dataset/WESAD/WESAD" --out Dataset
   python qad_build_features.py --swell-feature-csv "Dataset/0_SWELL/3 - Feature dataset/per sensor/D - Physiology features (HR_HRV_SCL - final).csv" --out Dataset
   python qad_build_features.py --selftest        # synthetic smoke test, no data needed
   python qad_build_features.py --swell-raw-root "<folder with SWELL .S00 files>" --out Dataset
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
import re
import struct
import warnings

import numpy as np
import pandas as pd
from scipy import interpolate, signal

warnings.filterwarnings("ignore")

try:
    import neurokit2 as nk

    _HAS_NK = True
except Exception:
    _HAS_NK = False

# config
WIN_SEC = 60.0  # window length
HOP_SEC = 5.0  # window hop  -> 12 windows / minute
MIN_BEATS = 20  # min R-peaks in a window to compute HRV freq features
RR_MIN_MS, RR_MAX_MS = 300.0, 2000.0  # physiological RR gate (30-200 bpm)
EDA_FS = 32.0  # EDA processing rate (slow signal; downsample to this)
RESP_FS = 10.0  # respiration processing rate (very slow signal)

# WESAD label codes (from wesad_readme.pdf):
WESAD_LABELS = {1: "baseline", 2: "stress", 3: "amusement"}  # 0/4/5/6/7 dropped


#  Signal Utilities
def _butter(x, fs, lo=None, hi=None, order=4):
    nyq = 0.5 * fs
    if lo and hi:
        b, a = signal.butter(order, [lo / nyq, hi / nyq], btype="band")
    elif hi:
        b, a = signal.butter(order, hi / nyq, btype="low")
    elif lo:
        b, a = signal.butter(order, lo / nyq, btype="high")
    else:
        return x
    return signal.filtfilt(b, a, x, method="gust")


def _resample_to(x, fs_in, fs_out):
    if abs(fs_in - fs_out) < 1e-6:
        return np.asarray(x, float)
    n_out = int(round(len(x) * fs_out / fs_in))
    return signal.resample(np.asarray(x, float), max(n_out, 1))


# R-peak finding
def _pan_tompkins(ecg, fs):
    """
    Lightweight Pan-Tompkins-style detector (fallback when neurokit2 absent).
    """
    x = _butter(ecg, fs, lo=5, hi=15, order=2)
    d = np.ediff1d(x, to_begin=0)
    sq = d * d
    win = max(1, int(0.150 * fs))
    integ = np.convolve(sq, np.ones(win) / win, mode="same")
    thr = np.mean(integ) + 0.5 * np.std(integ)
    refractory = int(0.25 * fs)  # 200-250 ms blanking
    peaks, last = [], -refractory
    cand = np.where(integ > thr)[0]
    for i in cand:
        if i - last < refractory:
            continue
        a, b = max(0, i - win), min(len(ecg), i + win)
        r = a + int(np.argmax(ecg[a:b]))  # snap to local ECG max
        if not peaks or r - peaks[-1] >= refractory:
            peaks.append(r)
            last = r
    return np.asarray(peaks, int)


def detect_rpeaks(ecg, fs):
    ecg = np.asarray(ecg, float).ravel()
    if _HAS_NK:
        try:
            ecg_c = nk.ecg_clean(ecg, sampling_rate=fs)
            _, info = nk.ecg_peaks(ecg_c, sampling_rate=fs)
            return np.asarray(info["ECG_R_Peaks"], int)
        except Exception:
            pass
    return _pan_tompkins(ecg, fs)


def rr_from_ecg(ecg, fs):
    """
    ECG -> cleaned RR-interval series in milliseconds.
    """
    pk = detect_rpeaks(ecg, fs)
    if len(pk) < 3:
        return np.array([])
    rr = np.diff(pk) / fs * 1000.0
    rr = rr[(rr >= RR_MIN_MS) & (rr <= RR_MAX_MS)]  # physiological gate
    if len(rr) < 3:
        return rr
    med = np.median(rr)  # ectopic/jump removal
    rr = rr[np.abs(rr - med) <= 0.33 * med + 1e-9]
    return rr


#  HRV Features  (names chosen to match qad_core._hrv_branch routing)
def _sampen(x, m=2, r=0.2):
    x = np.asarray(x, float)
    N = len(x)
    if N < m + 2:
        return np.nan
    r *= np.std(x)
    if r <= 0:
        return np.nan

    def _phi(mm):
        tmpl = np.array([x[i : i + mm] for i in range(N - mm + 1)])
        C = 0
        for i in range(len(tmpl)):
            d = np.max(np.abs(tmpl - tmpl[i]), axis=1)
            C += np.sum(d <= r) - 1
        return C

    A, B = _phi(m + 1), _phi(m)
    return float(-np.log(A / B)) if A > 0 and B > 0 else np.nan


def _higuchi(x, kmax=10):
    x = np.asarray(x, float)
    N = len(x)
    if N < 2 * kmax:
        return np.nan
    Lk = []
    for k in range(1, kmax + 1):
        Lm = []
        for m in range(k):
            idx = np.arange(m, N, k)
            if len(idx) < 2:
                continue
            Lm.append(np.sum(np.abs(np.diff(x[idx]))) * (N - 1) / (len(idx) - 1) / k)
        if Lm:
            Lk.append(np.mean(Lm))
    if len(Lk) < 2:
        return np.nan
    lnk = np.log(1.0 / np.arange(1, len(Lk) + 1))
    return float(np.polyfit(lnk, np.log(Lk), 1)[0])


def _psd_bands(rr_ms):
    """
    Welch PSD on a 4 Hz cubic-interpolated RR tachogram -> band powers.
    """
    t = np.cumsum(rr_ms) / 1000.0
    if len(t) < 4 or t[-1] - t[0] < 20:
        return {k: np.nan for k in ("VLF", "LF", "HF", "TP")}
    fs_i = 4.0
    tt = np.arange(t[0], t[-1], 1 / fs_i)
    f = interpolate.interp1d(t, rr_ms, kind="cubic", fill_value="extrapolate")(tt)
    f = f - np.mean(f)
    fr, ps = signal.welch(f, fs=fs_i, nperseg=min(256, len(f)))
    band = lambda lo, hi: float(
        np.trapezoid(ps[(fr >= lo) & (fr < hi)], fr[(fr >= lo) & (fr < hi)])
    )
    vlf, lf, hf = band(0.0033, 0.04), band(0.04, 0.15), band(0.15, 0.40)
    return {"VLF": vlf, "LF": lf, "HF": hf, "TP": vlf + lf + hf}


def hrv_features(rr_ms):
    rr = np.asarray(rr_ms, float)
    out = {}
    if len(rr) < 3:
        return out
    d = np.diff(rr)
    out["MEAN_RR"] = float(np.mean(rr))
    out["MEDIAN_RR"] = float(np.median(rr))
    out["SDRR"] = float(np.std(rr, ddof=1))
    out["RMSSD"] = float(np.sqrt(np.mean(d**2)))
    out["SDSD"] = float(np.std(d, ddof=1)) if len(d) > 1 else np.nan
    out["SDRR_RMSSD"] = out["SDRR"] / out["RMSSD"] if out["RMSSD"] else np.nan
    out["HR"] = float(60000.0 / np.mean(rr))
    out["pNN25"] = float(np.mean(np.abs(d) > 25) * 100)
    out["pNN50"] = float(np.mean(np.abs(d) > 50) * 100)
    # Poincare
    out["SD1"] = float(np.sqrt(0.5) * np.std(d, ddof=1)) if len(d) > 1 else np.nan
    out["SD2"] = (
        float(np.sqrt(max(2 * out["SDRR"] ** 2 - 0.5 * np.std(d, ddof=1) ** 2, 0)))
        if len(d) > 1
        else np.nan
    )
    # distribution / nonlinear
    from scipy.stats import kurtosis, skew

    out["KURT"] = float(kurtosis(rr))
    out["SKEW"] = float(skew(rr))
    out["sampen"] = _sampen(rr)
    out["higuci"] = _higuchi(rr)
    # relative-RR branch (relativeRR)
    rel = 2.0 * d / (rr[:-1] + rr[1:] + 1e-9)
    if len(rel) > 1:
        out["MEAN_REL_RR"] = float(np.mean(rel))
        out["MEDIAN_REL_RR"] = float(np.median(rel))
        out["SDRR_REL_RR"] = float(np.std(rel, ddof=1))
        out["RMSSD_REL_RR"] = float(np.sqrt(np.mean(np.diff(rel) ** 2))) if len(rel) > 1 else np.nan
    # frequency domain (sympathovagal branch)
    if len(rr) >= MIN_BEATS:
        b = _psd_bands(rr)
        out.update(b)
        tp = b["TP"] or np.nan
        out["VLF_PCT"] = 100 * b["VLF"] / tp if tp else np.nan
        out["LF_PCT"] = 100 * b["LF"] / tp if tp else np.nan
        out["HF_PCT"] = 100 * b["HF"] / tp if tp else np.nan
        lfhf = b["LF"] + b["HF"]
        out["LF_NU"] = 100 * b["LF"] / lfhf if lfhf else np.nan
        out["HF_NU"] = 100 * b["HF"] / lfhf if lfhf else np.nan
        out["LF_HF"] = b["LF"] / b["HF"] if b["HF"] else np.nan
        out["HF_LF"] = b["HF"] / b["LF"] if b["LF"] else np.nan
    return out


#  EDA Features  (names chosen to match qad_core._eda_branch routing)
def _tonic_phasic(eda, fs):
    if _HAS_NK:
        try:
            d = nk.eda_phasic(nk.eda_clean(eda, sampling_rate=fs), sampling_rate=fs)
            return d["EDA_Tonic"].values, d["EDA_Phasic"].values
        except Exception:
            pass
    tonic = _butter(eda, fs, hi=0.05, order=2)  # slow drive
    phasic = eda - tonic
    return tonic, phasic


def eda_features(eda, fs):
    eda = np.asarray(eda, float).ravel()
    out = {}
    if len(eda) < int(2 * fs):
        return out
    tonic, phasic = _tonic_phasic(eda, fs)
    from scipy.stats import kurtosis, skew

    # tonic (SCL)
    out["SCL_MEAN"] = float(np.mean(tonic))
    out["SCL_MEDIAN"] = float(np.median(tonic))
    out["TONIC_SLOPE"] = float(np.polyfit(np.arange(len(tonic)), tonic, 1)[0])
    # level and dispersion
    out["EDA_STD"] = float(np.std(eda, ddof=1))
    out["EDA_RANGE"] = float(np.ptp(eda))
    out["EDA_MIN"] = float(np.min(eda))
    out["EDA_MAX"] = float(np.max(eda))
    out["EDA_IQR"] = float(np.subtract(*np.percentile(eda, [75, 25])))
    out["EDA_SLOPE"] = float(np.polyfit(np.arange(len(eda)), eda, 1)[0])
    # phasic responses
    ph = phasic - np.median(phasic)
    height = 0.01 + 0.5 * np.std(ph)
    pk, props = signal.find_peaks(ph, height=height, distance=int(1.0 * fs))
    dur_min = len(eda) / fs / 60.0
    out["NSCR"] = float(len(pk))
    out["SCR_RATE"] = float(len(pk) / dur_min) if dur_min > 0 else np.nan
    out["PHASIC_AUC"] = float(np.trapezoid(np.clip(ph, 0, None)) / fs)   # defined with or without SCR peaks
    if len(pk):
        amps = props["peak_heights"]
        out["SCR_AMP_MEAN"] = float(np.mean(amps))
        out["SCR_AMP_MAX"] = float(np.max(amps))
        rises = []
        for p in pk:
            a = max(0, p - int(5 * fs))
            tr = a + int(np.argmin(ph[a : p + 1])) if p > a else a
            rises.append((p - tr) / fs)
        out["SCR_RISETIME_MEAN"] = float(np.mean(rises)) if rises else np.nan
        out["SCR_HALF_RECOVERY"] = float(np.median(np.diff(pk)) / fs) if len(pk) > 1 else np.nan
    else:
        out["SCR_AMP_MEAN"] = out["SCR_AMP_MAX"] = 0.0                  # no SCR = zero amplitude
        out["SCR_RISETIME_MEAN"] = out["SCR_HALF_RECOVERY"] = np.nan    # undefined; excluded at load time
    # nonlinear
    out["EDA_KURT"] = float(kurtosis(eda))
    out["EDA_SKEW"] = float(skew(eda))
    out["EDA_SAMPEN"] = _sampen(_resample_to(eda, fs, 4.0))
    return out

#  RESP Features (WESAD-only modality; names match _resp_branch below)
def _resp_branch(col):
    """
    Group a respiration feature into a super-node (one per qubit).
    Mirror of qad_core._hrv_branch / _eda_branch; checks most-specific first.
    Branches: rate / interval / variability / amplitude / shape / nonlinear.
    """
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


def resp_features(resp, fs):
    """
    Respiration belt window -> breathing features.

    fs here is RESP_FS (window_signal resamples before calling). Extracts breathing rate, breath-to-breath interval + its variability (RRV, the
    breathing analogue of HRV), tidal amplitude, inhale/exhale timing (I:E), dominant respiratory frequency, and distribution/nonlinear shape terms.
    """
    resp = np.asarray(resp, float).ravel()
    out = {}
    if len(resp) < int(5 * fs):
        return out
    from scipy.stats import kurtosis, skew

    x = _butter(resp, fs, lo=0.1, hi=0.6, order=2)  # 6-36 breaths/min band
    x = x - np.mean(x)
    dist = int(1.2 * fs)  # >= ~1.2 s between breaths
    h = 0.3 * np.std(x)
    peaks, _ = signal.find_peaks(x, distance=dist, height=h)  # inhalation peaks
    troughs, _ = signal.find_peaks(-x, distance=dist, height=h)  # exhalation troughs
    dur_min = len(resp) / fs / 60.0
    out["RESP_RATE"] = float(len(peaks) / dur_min) if dur_min > 0 else np.nan

    if len(peaks) >= 3:  # interval + variability
        bbi = np.diff(peaks) / fs * 1000.0  # breath-to-breath, ms
        out["BBI_MEAN"] = float(np.mean(bbi))
        out["BBI_MEDIAN"] = float(np.median(bbi))
        out["BBI_STD"] = float(np.std(bbi, ddof=1))
        out["BBI_RMSSD"] = float(np.sqrt(np.mean(np.diff(bbi) ** 2))) if len(bbi) > 1 else np.nan
        out["RRV_CV"] = float(np.std(bbi, ddof=1) / np.mean(bbi)) if np.mean(bbi) else np.nan
    else:
        for k in ("BBI_MEAN", "BBI_MEDIAN", "BBI_STD", "BBI_RMSSD", "RRV_CV"):
            out[k] = np.nan

    amps = [x[p] - x[troughs[troughs < p][-1]] for p in peaks if (troughs < p).any()]
    out["AMP_MEAN"] = float(np.mean(amps)) if amps else np.nan
    out["AMP_MAX"] = float(np.max(amps)) if amps else np.nan

    inh = [(p - troughs[troughs < p][-1]) / fs for p in peaks if (troughs < p).any()]
    exh = [(troughs[troughs > p][0] - p) / fs for p in peaks if (troughs > p).any()]
    out["INHALE_DUR"] = float(np.mean(inh)) if inh else np.nan
    out["EXHALE_DUR"] = float(np.mean(exh)) if exh else np.nan
    out["IE_RATIO"] = float(np.mean(inh) / np.mean(exh)) if inh and exh and np.mean(exh) else np.nan

    fr, ps = signal.welch(x, fs=fs, nperseg=min(len(x), int(50 * fs)))
    band = (fr >= 0.1) & (fr <= 0.6)
    out["DOM_FREQ"] = (
        float(fr[band][np.argmax(ps[band])]) if band.any() and ps[band].sum() else np.nan
    )

    out["RESP_KURT"] = float(kurtosis(resp))
    out["RESP_SKEW"] = float(skew(resp))
    out["RESP_SAMPEN"] = _sampen(_resample_to(resp, fs, 4.0))
    return out


# Windowing
def _contiguous_runs(labels):
    """
    Yield (start, end, label) for maximal runs of a constant label.
    """
    labels = np.asarray(labels)
    if len(labels) == 0:
        return
    change = np.where(np.diff(labels) != 0)[0] + 1
    bounds = np.concatenate(([0], change, [len(labels)]))
    for a, b in zip(bounds[:-1], bounds[1:]):
        yield int(a), int(b), labels[a]


def window_signal(
    sig, fs, label_vec, keep_labels, feat_fn, fs_target=None, subject=None, label_names=None
):
    """
    Slide WIN_SEC/HOP_SEC windows within each constant-label run; one row each.
    """
    rows = []
    win = int(WIN_SEC * fs)
    hop = int(HOP_SEC * fs)
    for a, b, lab in _contiguous_runs(label_vec):
        if lab not in keep_labels or (b - a) < win:
            continue
        cond = label_names[lab] if label_names else str(lab)
        for s in range(a, b - win + 1, hop):
            seg = sig[s : s + win]
            x = _resample_to(seg, fs, fs_target) if fs_target else seg
            feat = feat_fn(x, fs_target or fs)
            if feat:
                rows.append({"subject": subject, "condition": cond, **feat})
    return rows


# WESAD
def load_wesad_pkl(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    sid = int(re.sub(r"\D", "", str(d["subject"])))
    lab = np.asarray(d["label"]).ravel().astype(int)
    ecg = np.asarray(d["signal"]["chest"]["ECG"]).ravel()  # 700 Hz
    eda = np.asarray(d["signal"]["chest"]["EDA"]).ravel()  # 700 Hz
    resp = np.asarray(d["signal"]["chest"]["Resp"]).ravel()  # 700 Hz
    return sid, lab, ecg, eda, resp


def build_wesad(root, out_dir):
    pkls = sorted(glob.glob(os.path.join(root, "S*", "S*.pkl")))
    if not pkls:
        print(f"[wesad] no pkl under {root}; skipping.")
        return
    fs = 700.0
    hrv_rows, eda_rows, resp_rows = [], [], []
    for p in pkls:
        sid, lab, ecg, eda, resp = load_wesad_pkl(p)

        def hrv_fn(seg, _fs):  # ECG window -> RR -> HRV
            return hrv_features(rr_from_ecg(seg, fs))

        hrv_rows += window_signal(
            ecg, fs, lab, set(WESAD_LABELS), hrv_fn, subject=sid, label_names=WESAD_LABELS
        )
        eda_rows += window_signal(
            eda,
            fs,
            lab,
            set(WESAD_LABELS),
            eda_features,
            fs_target=EDA_FS,
            subject=sid,
            label_names=WESAD_LABELS,
        )
        resp_rows += window_signal(
            resp,
            fs,
            lab,
            set(WESAD_LABELS),
            resp_features,
            fs_target=RESP_FS,
            subject=sid,
            label_names=WESAD_LABELS,
        )
        print(
            f"[wesad] S{sid}: {len(hrv_rows)} hrv / {len(eda_rows)} eda / {len(resp_rows)} resp rows (cum.)"
        )
    _write(hrv_rows, out_dir, "wesad_hrv.csv")
    _write(eda_rows, out_dir, "wesad_eda.csv")
    _write(resp_rows, out_dir, "wesad_resp.csv")


# SWELL
# COND map for SWELL condition codes c1/c2/c3 -> framing labels.
#  c1 = neutral/no-stress ; c2,c3 = the two stressors (time pressure interruption). The exact c2<->stressor assignment is per the dataset's overview sheet; both collapse to STRESS, so the ordering does not matter.
SWELL_COND = {"c1": "no_stress", "c2": "time_pressure", "c3": "interruption"}


def read_s00(path):
    """
    Read a TMSi .S00 (Portilab Poly5 / TMS32) file -> dict.

    Pure-Python port of the dataset's bundled tms_read.m. Returns:
        fs        sampling rate (Hz)
        channels  list of np.float64 arrays in physical units (one per 32-bit ch)
        desc      per-signal descriptor metadata (names, units, ADC range)
        version   203 or 204

    Layout (little-endian): header 217 B (v203) / 218 B (v204); then NumberOfSignals descriptors of 136 B; then NumberSampleBlocks data blocks,
    each = 86 B sub-header + SizeSignalDataBlock bytes of float32. Real channels = NumberOfSignals/2 (stored as 32-bit pairs); scaling uses the g*2 (1-based)
    descriptor, i.e. python index 2c+1. Channel grab (per myDoReadData.m): index 6 = skin conductance (EDA), index 7 = ECG.
    """
    with open(path, "rb") as f:
        raw = f.read()
    version = struct.unpack_from("<h", raw, 31)[0]  # detect exactly as tms_read.m
    if version == 203:
        off, base = 31, 217
    else:  # 204
        version, off, base = 204, 32, 218
    off += 2  # past VersionNumber int16
    off += 81  # MeasurementName
    FS = struct.unpack_from("<h", raw, off)[0]
    off += 2
    off += 2  # StorageRate
    off += 1  # StorageType
    NS = struct.unpack_from("<h", raw, off)[0]
    off += 2
    off += 4  # NumberOfSamplePeriods
    off += 4  # EMPTYBYTES
    off += 14  # StartMeasurement
    NB = struct.unpack_from("<i", raw, off)[0]
    off += 4  # NumberSampleBlocks
    off += 2  # SamplePeriodsPerBlock
    SD = struct.unpack_from("<H", raw, off)[0]
    off += 2  # SizeSignalDataBlock
    # DeltaCompressionFlag + TrailingZeros follow -- we jump to `base` next

    desc = []
    for g in range(NS):
        d0 = base + g * 136
        nlen = raw[d0]
        name = raw[d0 + 1 : d0 + 1 + nlen].decode("latin1", "ignore")
        ulen = raw[d0 + 45]
        unit = raw[d0 + 46 : d0 + 46 + ulen].decode("latin1", "ignore")
        ulo, uhi, alo, ahi = struct.unpack_from("<ffff", raw, d0 + 56)
        desc.append(dict(name=name, unit=unit, UnitLow=ulo, UnitHigh=uhi, ADCLow=alo, ADCHigh=ahi))

    NS32 = NS // 2
    ncols = SD // (4 * NS32) if NS32 else 0
    parts = [[] for _ in range(NS32)]
    for g in range(NB):
        pos = base + NS * 136 + g * (86 + SD) + 86  # +86: skip block sub-header
        blk = np.frombuffer(raw, dtype="<f4", count=SD // 4, offset=pos)
        if blk.size != ncols * NS32:  # last/short block guard
            ncols_g = blk.size // NS32
            blk = blk[: ncols_g * NS32]
        else:
            ncols_g = ncols
        M = blk.reshape(ncols_g, NS32)  # MATLAB col-major equiv
        for c in range(NS32):
            parts[c].append(M[:, c])

    channels = []
    for c in range(NS32):
        x = np.concatenate(parts[c]).astype(np.float64) if parts[c] else np.array([])
        d = desc[2 * c + 1]  # scaling uses g*2 (1-based)
        denom = d["ADCHigh"] - d["ADCLow"]
        if denom and len(x):
            x = (x - d["ADCLow"]) / denom * (d["UnitHigh"] - d["UnitLow"]) + d["UnitLow"]
        channels.append(x)
    return dict(fs=float(FS), channels=channels, desc=desc, version=version)


def _slide(sig, fs, feat_fn, fs_target, subject, cond):
    """
    Slide WIN_SEC/HOP_SEC windows over a single-condition recording.
    """
    rows = []
    win, hop = int(WIN_SEC * fs), int(HOP_SEC * fs)
    if len(sig) < win:
        return rows
    for s in range(0, len(sig) - win + 1, hop):
        seg = sig[s : s + win]
        x = _resample_to(seg, fs, fs_target) if fs_target else seg
        feat = feat_fn(x, fs_target or fs)
        if feat:
            rows.append({"subject": subject, "condition": cond, **feat})
    return rows


def _swell_meta(fname):
    """
    pp<N>...c<1|2|3>.S00 -> (subject_int, condition_str). c1=no_stress, c2/c3=stressor.
    """
    b = os.path.basename(fname).lower()
    ms, mc = re.search(r"pp(\d+)", b), re.search(r"[_-]c([123])", b)
    if not ms or not mc:
        return None
    return int(ms.group(1)), SWELL_COND["c" + mc.group(1)]


def build_swell_raw(root, out_dir):
    """
    Build swell_hrv.csv + swell_eda.csv from raw .S00 (channel 8 ECG, channel 7 EDA),
    using the SAME extractor + 60 s/5 s windowing as WESAD -> fully comparable cells.
    """
    files = sorted(glob.glob(os.path.join(root, "*.S00")))
    if not files:
        print(f"[swell] no .S00 under {root}; skipping.")
        return
    hrv_rows, eda_rows = [], []
    for fp in files:
        meta = _swell_meta(fp)
        if not meta:
            print(f"  [skip name] {os.path.basename(fp)}")
            continue
        sid, cond = meta
        try:
            rec = read_s00(fp)
        except Exception as e:
            print(f"  [read fail] {os.path.basename(fp)}: {e}")
            continue
        fs, ch = rec["fs"], rec["channels"]
        if len(ch) < 8 or not len(ch[7]) or not len(ch[6]):
            print(f"  [no ch7/8] {os.path.basename(fp)} (channels={len(ch)})")
            continue
        ecg, skin = ch[7], ch[6]
        hrv_rows += _slide(ecg, fs, lambda s, f: hrv_features(rr_from_ecg(s, f)), None, sid, cond)
        eda_rows += _slide(skin, fs, eda_features, EDA_FS, sid, cond)
        print(
            f"[swell] pp{sid} {cond}: fs={fs:.0f}Hz n={len(ecg)} -> {len(hrv_rows)}/{len(eda_rows)} rows (cum.)"
        )
    _write(hrv_rows, out_dir, "swell_hrv.csv")
    _write(eda_rows, out_dir, "swell_eda.csv")


# Fallback: normalize the authors' per-window/per-minute feature CSV
_SWELL_RENAME = {
    # map common SWELL/qiriro HRV column names -> BASE_HRV names
    "mean_rr": "MEAN_RR",
    "median_rr": "MEDIAN_RR",
    "sdnn": "SDRR",
    "sdrr": "SDRR",
    "rmssd": "RMSSD",
    "sdsd": "SDSD",
    "hr": "HR",
    "mean_hr": "HR",
    "pnn25": "pNN25",
    "pnn50": "pNN50",
    "sd1": "SD1",
    "sd2": "SD2",
    "lf": "LF",
    "hf": "HF",
    "vlf": "VLF",
    "lf_hf": "LF_HF",
    "lf/hf": "LF_HF",
    "lf_nu": "LF_NU",
    "hf_nu": "HF_NU",
    "lf_pct": "LF_PCT",
    "hf_pct": "HF_PCT",
    "tp": "TP",
    "total_power": "TP",
    "kurt": "KURT",
    "skew": "SKEW",
    "sampen": "sampen",
    "higuci": "higuci",
    # EDA / SCL
    "scl": "SCL_MEAN",
    "scl_mean": "SCL_MEAN",
    "mean_scl": "SCL_MEAN",
    "scr": "SCR_AMP_MEAN",
    "nscr": "NSCR",
    "scr_rate": "SCR_RATE",
}


def build_swell_from_features(csv_path, out_dir):
    """
    Normalize the authors' D-Physiology feature file into wesad-style CSVs.
    NOTE: features here are the dataset authors' (per their windowing), so they are NOT byte-identical to the WESAD windows above. Acceptable for cross-
    dataset anomaly-detection generalization (the field routinely mixes them), but the cleanest comparison uses read_s00() once tms_read.m is ported.
    """
    df = pd.read_csv(csv_path, sep=None, engine="python")
    low = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns={c: _SWELL_RENAME.get(low[c], c) for c in df.columns})

    # subject: a PP/participant column -> integer
    subj_col = next(
        (
            c
            for c in df.columns
            if low.get(c, "").replace(" ", "")
            in ("pp", "subject", "subjectid", "participant", "id", "pid")
        ),
        None,
    )
    # condition: an N/T/I or c1/c2/c3 or 1/2/3 column
    cond_col = next(
        (c for c in df.columns if low.get(c, "") in ("condition", "block", "blok", "c", "stress")),
        None,
    )
    if subj_col is None or cond_col is None:
        raise SystemExit(
            f"[swell] could not find subject/condition columns in {list(df.columns)[:15]}; edit build_swell_from_features()."
        )

    def _cond(v):
        s = str(v).strip().lower()
        return {
            "1": "no_stress",
            "n": "no_stress",
            "c1": "no_stress",
            "2": "time_pressure",
            "t": "time_pressure",
            "c2": "time_pressure",
            "3": "interruption",
            "i": "interruption",
            "c3": "interruption",
        }.get(s, s)

    df["condition"] = df[cond_col].map(_cond)
    df["subject"] = pd.to_numeric(
        df[subj_col].astype(str).str.replace(r"\D", "", regex=True), errors="coerce"
    )

    hrv_cols = [
        c
        for c in df.columns
        if c
        in (
            "MEAN_RR",
            "MEDIAN_RR",
            "SDRR",
            "RMSSD",
            "SDSD",
            "SDRR_RMSSD",
            "HR",
            "pNN25",
            "pNN50",
            "SD1",
            "SD2",
            "KURT",
            "SKEW",
            "VLF",
            "LF",
            "HF",
            "LF_PCT",
            "HF_PCT",
            "LF_NU",
            "HF_NU",
            "TP",
            "LF_HF",
            "HF_LF",
            "sampen",
            "higuci",
        )
    ]
    eda_cols = [c for c in df.columns if c.upper().startswith(("SCL", "SCR", "EDA", "NSCR"))]
    if hrv_cols:
        _write(df[["subject", "condition"] + hrv_cols].to_dict("records"), out_dir, "swell_hrv.csv")
    if eda_cols:
        _write(df[["subject", "condition"] + eda_cols].to_dict("records"), out_dir, "swell_eda.csv")
    if not hrv_cols and not eda_cols:
        print("[swell] no recognizable HRV/EDA columns; inspect the file header.")


def _write(rows, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    df = df.dropna(
        axis=0, how="all", subset=[c for c in df.columns if c not in ("subject", "condition")]
    )
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    by = df.groupby("condition").size().to_dict() if "condition" in df else {}
    print(
        f"  -> {path}: {len(df)} windows, "
        f"{df.shape[1] - 2} feats, {df['subject'].nunique()} subjects, states={by}"
    )


# SELF-TEST (synthetic; validates the DSP core without any dataset)
def selftest():
    rng = np.random.default_rng(0)
    fs = 700.0
    T = 180
    t = np.arange(0, T, 1 / fs)
    # synthetic ECG: QRS spikes at ~ a drifting heart rate + noise
    hr = 70 + 10 * np.sin(2 * np.pi * t / 120)
    phase = np.cumsum(hr / 60.0 / fs)
    ecg = signal.windows.gaussian(int(0.05 * fs), std=int(0.008 * fs))
    spikes = np.zeros_like(t)
    beat_idx = np.where(np.diff(np.floor(phase)) > 0)[0]
    for b in beat_idx:
        s = b - len(ecg) // 2
        if 0 <= s < len(spikes) - len(ecg):
            spikes[s : s + len(ecg)] += ecg
    ecg_sig = spikes + 0.02 * rng.standard_normal(len(t))
    # synthetic EDA: tonic drift + a few SCRs
    eda = 5 + 0.5 * np.sin(2 * np.pi * t / 300)
    for c in rng.integers(0, len(t), 8):
        k = np.exp(-np.arange(int(8 * fs)) / (2 * fs))
        if c + len(k) < len(eda):
            eda[c : c + len(k)] += rng.uniform(0.2, 1.0) * k

    # synthetic respiration: ~15 breaths/min sinusoid + harmonic + noise
    resp = (
        np.sin(2 * np.pi * 0.25 * t)
        + 0.3 * np.sin(2 * np.pi * 0.5 * t)
        + 0.05 * rng.standard_normal(len(t))
    )

    lab = np.zeros(len(t), int)
    lab[: len(t) // 3] = 1
    lab[len(t) // 3 : 2 * len(t) // 3] = 2
    lab[2 * len(t) // 3 :] = 3

    hrv_rows = window_signal(
        ecg_sig,
        fs,
        lab,
        set(WESAD_LABELS),
        lambda s, _f: hrv_features(rr_from_ecg(s, fs)),
        subject=99,
        label_names=WESAD_LABELS,
    )
    eda_rows = window_signal(
        eda,
        fs,
        lab,
        set(WESAD_LABELS),
        eda_features,
        fs_target=EDA_FS,
        subject=99,
        label_names=WESAD_LABELS,
    )
    resp_rows = window_signal(
        resp,
        fs,
        lab,
        set(WESAD_LABELS),
        resp_features,
        fs_target=RESP_FS,
        subject=99,
        label_names=WESAD_LABELS,
    )
    h = pd.DataFrame(hrv_rows)
    e = pd.DataFrame(eda_rows)
    r = pd.DataFrame(resp_rows)
    print(f"[selftest] HRV windows={len(h)} cols={[c for c in h.columns][:8]}...")
    print(
        f"[selftest] sample HR={h['HR'].median():.1f} bpm  RMSSD={h['RMSSD'].median():.1f} ms LF/HF={h['LF_HF'].median():.2f}"
    )
    print(
        f"[selftest] EDA windows={len(e)} NSCR_med={e['NSCR'].median()} SCL_MEAN_med={e['SCL_MEAN'].median():.2f}"
    )
    print(
        f"[selftest] RESP windows={len(r)} rate_med={r['RESP_RATE'].median():.1f}/min IE_RATIO_med={r['IE_RATIO'].median():.2f} DOM_FREQ_med={r['DOM_FREQ'].median():.3f}Hz"
    )
    assert {"MEAN_RR", "RMSSD", "LF_HF", "HR"} <= set(h.columns), "HRV schema broken"
    assert {"SCL_MEAN", "NSCR", "SCR_RATE", "EDA_KURT"} <= set(e.columns), "EDA schema broken"
    assert {"RESP_RATE", "BBI_MEAN", "AMP_MEAN", "IE_RATIO", "RESP_KURT"} <= set(r.columns), (
        "RESP schema broken"
    )
    assert h["HR"].between(40, 120).mean() > 0.8, "HR detection off"
    assert r["RESP_RATE"].between(8, 25).mean() > 0.8, "RESP rate detection off"
    rb = sorted({_resp_branch(c) for c in r.columns if c not in ("subject", "condition")})
    print(f"[selftest] RESP branches={rb}")
    assert len(rb) >= 6, "RESP branch coverage < 6"
    print("[selftest] OK -- schema + detection sane.  neurokit2:", _HAS_NK)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--wesad-root", default=None, help='e.g. "WESAD/WESAD"')
    ap.add_argument(
        "--swell-raw-root",
        default=None,
        help='folder of raw .S00 files, e.g. ".../Mobi signals (raw and filtered)" '
        "(builds swell_hrv.csv + swell_eda.csv from ECG ch8 / EDA ch7)",
    )
    ap.add_argument(
        "--swell-feature-csv",
        default=None,
        help="authors' D-Physiology HR_HRV_SCL feature file (fallback path)",
    )
    ap.add_argument("--out", default="Dataset")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not (a.wesad_root or a.swell_raw_root or a.swell_feature_csv):
        ap.error(
            "nothing to do: pass --wesad-root, --swell-raw-root, and/or --swell-feature-csv (or --selftest)"
        )
    if a.wesad_root:
        build_wesad(a.wesad_root, a.out)
    if a.swell_raw_root:
        build_swell_raw(a.swell_raw_root, a.out)
    if a.swell_feature_csv:
        build_swell_from_features(a.swell_feature_csv, a.out)


if __name__ == "__main__":
    main()
