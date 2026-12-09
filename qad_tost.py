"""
 qad_tost.py -- multi-seed paired TOST equivalence against matched classical twins.

 Each quantum arm (Q-IK, Q-KME, Q-OCSVM; shallow and entangling maps; clean and noisy) is tested against its own
 matched twin, which shares the super-node angles, bandwidth and fit set and differs only in the kernel or metric.
 Each subject's metric is averaged over seeds before the paired test, so n stays equal to the number of subjects.
 Margins: 1, 2, 3 and 5 percentage points; the smallest certifying margin is reported, and contrasts that do not
 certify are reported as such.

 USAGE
   # A) run LOSO across seeds, then TOST (add --noisy for the NISQ condition):
   python qad_tost.py --dataset wesad --modality resp --seeds 42 7 123 2 11 --out Output/tost --jobs 3
   # B) reuse existing per-seed perfold.csv files:
   python qad_tost.py --perfold <perfold_s42.csv> <perfold_s7.csv> ... --cell wesad/resp --out Output/tost_clean
""" 

from __future__ import annotations

import argparse
import os
import sys
import time

# keep BLAS single-threaded so joblib fold-workers (--jobs) don't oversubscribe cores
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qad_core as C
from qad_core import Config


# Pre-specified contrasts (matched twins first)
# ALL quantum arms x {shallow, entangle} x {clean, noisy}, each vs its OWN matched classical twin. Classical twins are noise-free (clean/noisy is a QUANTUM-only
# condition), so clean and noisy quantum arms share the same twin. resolve_contrasts keeps only the pairs whose both arms are present, so a clean run tests the clean
# subset and a --noisy run adds the noisy subset automatically.
def _ik_twin(m):
    return "UC:IK-matched" if m == "entangle" else f"UC:{m}-IK-matched"


def _ikr_twin(m):
    return f"UC:{m}-IKr-matched"


PRIMARY = []
for _m in ("shallow", "entangle"):
    for _c in ("clean", "noisy"):
        PRIMARY += [
            (f"UQ:{_m}:{_c}:KME", "UC:RBF-KME-matched"),
            (f"UQ:{_m}:{_c}:OCSVM", "UC:RBF-OCSVM-matched"),
            (f"UQ:{_m}:{_c}:IK", _ik_twin(_m)),
            (f"UQ:{_m}:{_c}:IKr", _ikr_twin(_m)),
            (f"UQ:{_m}:{_c}:PQIK", _ik_twin(_m)),
        ]
METRICS = ["auroc", "auprc", "bacc", "bacc_alpha"]


def gather_perfold_by_run(cfg: Config, seeds):
    """
    Run the LOSO once per seed; return a list of per-seed perfold DFs.
    """
    frames = []
    for sd in seeds:
        c = Config(**{**cfg.__dict__})
        c.seed = int(sd)
        c = c.finalize()
        t0 = time.time()
        perfold, _, _ = C.evaluate(c)
        perfold = perfold.copy()
        perfold["seed"] = int(sd)
        frames.append(perfold)
        print(f"   [seed {sd}] {len(perfold)} rows in {time.time() - t0:.0f}s")
    return frames


def load_perfold_files(paths):
    frames = []
    for i, p in enumerate(paths):
        df = pd.read_csv(p)
        if "seed" not in df.columns:
            df = df.copy()
            df["seed"] = i  # treat each file as a distinct run
        frames.append(df)
    return frames


def seed_average(frames):
    """
    Average each subject's per-fold metrics across seeds -> one row per (arm, subject). This is the variance-reduction step: a subject's metric is
    now a mean over seeds, so its sampling noise (and the paired SE) shrinks, while n = #subjects is unchanged (no fake independence)."""
    allf = pd.concat(frames, ignore_index=True)
    keep = [m for m in METRICS if m in allf.columns] + [
        c for c in ("far", "amuse_far", "ece", "nll") if c in allf.columns
    ]
    avg = allf.groupby(["arm", "subject"], as_index=False)[keep].mean()
    return avg, allf


def resolve_contrasts(perfold_avg):
    """
    Keep only the pre-specified matched-twin contrasts whose both arms are present. Each quantum arm is tested
    against its own matched twin (identical angles and label-free bandwidth; only the kernel differs), so the paired
    difference isolates the quantum contribution.
    """
    present = set(perfold_avg.arm.unique())
    contrasts = [(a, b) for (a, b) in PRIMARY if a in present and b in present]
    return contrasts


def run_tost(perfold_avg, contrasts, margins):
    rows = []
    for met in METRICS:
        if met not in perfold_avg.columns:
            continue
        t = C.tost_paired(perfold_avg, met, contrasts, margins)
        if len(t):
            t = t.copy()
            t.insert(0, "metric", met)
            rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def verdict_table(tost_df):
    """
    For each (metric, contrast): smallest margin (pp) at which equivalence holds, else 'none'. Compact, honest, suited to a pre-specified plan.
    """
    out = []
    for (met, con), g in tost_df.groupby(["metric", "contrast"]):
        eq = g[g.equivalent].sort_values("margin_pp")
        smallest = float(eq.margin_pp.iloc[0]) if len(eq) else np.nan
        md = float(g.mean_diff.iloc[0])
        lo = float(g.ci90_lo.iloc[0])
        hi = float(g.ci90_hi.iloc[0])
        out.append(
            dict(
                metric=met,
                contrast=con,
                mean_diff=md,
                ci90_lo=lo,
                ci90_hi=hi,
                equiv_at_margin_pp=smallest,
                equiv_at_3pp=bool(((g.margin_pp == 3.0) & g.equivalent).any()),
            )
        )
    return pd.DataFrame(out).sort_values(["contrast", "metric"]).reset_index(drop=True)


def process_cell(cell, frames, margins, out_dir):
    avg, allf = seed_average(frames)
    contrasts = resolve_contrasts(avg)
    if not contrasts:
        print(
            f"   [{cell}] no valid matched contrasts present; arms found: {sorted(avg.arm.unique())[:8]}..."
        )
        return None
    tost = run_tost(avg, contrasts, margins)
    verd = verdict_table(tost)
    os.makedirs(out_dir, exist_ok=True)
    tag = cell.replace("/", "_")
    tost.to_csv(os.path.join(out_dir, f"tost_full_{tag}.csv"), index=False)
    verd.to_csv(os.path.join(out_dir, f"tost_verdict_{tag}.csv"), index=False)
    n_sub = avg.subject.nunique()
    print("\n" + "=" * 84)
    print(
        f" TOST EQUIVALENCE  ::  {cell}   (seed-averaged, n={n_sub} subjects, {len(frames)} seeds)"
    )
    print("=" * 84)
    print(verd.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return dict(cell=cell, verdict=verd, tost=tost)


def merge_verdict_all(all_path, allv):
    """
    Accumulate the cross-cell verdict table across separate invocations.

    WESAD (hrv/eda/resp) and SWELL (hrv/eda) are different --dataset runs, so no single --all-modalities call can hold all five cells. The old code overwrote
    tost_verdict_ALL.csv every run, leaving only the last cell(s). We merge with any existing file at the same --out, replacing ONLY the rows for cells present
    in this run (so re-running a cell refreshes rather than duplicates). n stays honest; nothing is pooled across cells.
    """
    if os.path.exists(all_path):
        try:
            prev = pd.read_csv(all_path)
            if "cell" in prev.columns:
                prev = prev[~prev["cell"].isin(allv["cell"].unique())]
                allv = pd.concat([prev, allv], ignore_index=True)
        except Exception as e:
            print(f"   [warn] could not merge existing {all_path} ({e}); overwriting")
    # never allow duplicate (cell, metric, contrast) rows to accumulate across invocations --- keep the most recent.
    keys = [k for k in ("cell", "metric", "contrast") if k in allv.columns]
    if keys:
        allv = allv.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    allv.to_csv(all_path, index=False)
    return allv


def main():
    ap = argparse.ArgumentParser(description="Multi-seed paired TOST equivalence.")
    ap.add_argument("--dataset", default="wesad")
    ap.add_argument("--modality", default="hrv", choices=["hrv", "eda", "resp"])
    ap.add_argument("--all-modalities", action="store_true")
    ap.add_argument("--data-dir", default="Dataset")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 2, 11])
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--no-supervised", action="store_true")
    ap.add_argument("--noisy", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--margins",
        type=float,
        nargs="+",
        default=None,
        help="equivalence margins as fractions (default cfg.tost_margins)",
    )
    ap.add_argument(
        "--perfold",
        nargs="+",
        default=None,
        help="reuse existing per-seed perfold.csv files (skip LOSO)",
    )
    ap.add_argument("--cell", default=None, help="cell label when using --perfold")
    ap.add_argument("--out", default="Output/tost")
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="parallel LOSO-fold workers per seed (passed to qad_core; default 1)",
    )
    a = ap.parse_args()

    margins = tuple(a.margins) if a.margins else Config().tost_margins
    os.makedirs(a.out, exist_ok=True)

    # Mode B: reuse existing perfold files
    if a.perfold:
        cell = a.cell or f"{a.dataset}/{a.modality}"
        frames = load_perfold_files(a.perfold)
        process_cell(cell, frames, margins, a.out)
        print(f"\n out -> {a.out}")
        return

    # Mode A: run LOSO across seeds
    mods = ["hrv", "eda", "resp"] if a.all_modalities else [a.modality]
    summary = []
    for mod in mods:
        cfg = Config(
            dataset=a.dataset,
            modality=mod,
            data_dir=a.data_dir,
            layers=a.layers,
            supervised=not a.no_supervised,
            jobs=a.jobs,
            noisy=a.noisy,
            synthetic=a.synthetic,
            quick=a.quick,
        ).finalize()
        print(f"\n### running LOSO x {len(a.seeds)} seeds :: {a.dataset}/{mod} ###")
        frames = gather_perfold_by_run(cfg, a.seeds)
        res = process_cell(f"{a.dataset}/{mod}", frames, margins, a.out)
        if res:
            summary.append(res)

    if summary:
        allv = pd.concat([r["verdict"].assign(cell=r["cell"]) for r in summary], ignore_index=True)
        all_path = os.path.join(a.out, "tost_verdict_ALL.csv")
        allv = merge_verdict_all(all_path, allv)
        print("\n" + "#" * 84)
        print(" PRE-SPECIFIED EQUIVALENCE SUMMARY (margin = 3 pp; matched twins)")
        print("#" * 84)
        prim = allv[allv.contrast.str.contains("matched")]
        show = prim[
            ["cell", "contrast", "metric", "mean_diff", "equiv_at_3pp", "equiv_at_margin_pp"]
        ]
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"\n verdict -> {os.path.join(a.out, 'tost_verdict_ALL.csv')}")
        print(
            "\n Honest reporting rule: state 'equivalent at X pp' where it holds; where it does not,\n report the small real gap with its 90% CI. Do NOT widen the margin to force a pass."
        )


if __name__ == "__main__":
    main() 