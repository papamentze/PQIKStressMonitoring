"""
run_plan.py -- runs the analysis plan stage by stage.
Every stage logs to Output/logs/<stage>.log. qad_core runs whose per-seed perfold.csv files all exist are
skipped (use --force to rerun them).
 
  readout      legacy noise diagnosis (diag_readout.py)
  main         5 cells x 5 seeds, all arms (primary and secondary endpoints)
  tost         paired TOST vs matched twins for the main runs -> Output/tost_clean/tost_verdict_ALL.csv
  noise        main noise condition, WESAD RESP + EDA, 5 seeds, + noise/cap effects and TOST
  noisegrid    one-factor-at-a-time noise sweep, seed 42
  shots        finite-shot sweep, seed 42
  negctrl      negative controls of Proposition 2, WESAD RESP, seed 42
  modep        onboarding mode P, WESAD HRV + RESP, N in {2, 5}, 5 seeds, + TOST
  sensitivity  tail reserve, legacy pooling, non-overlapping windows, legacy tanh bandwidths, + TOST

  python run_plan.py --only noise
  python run_plan.py --only main --dry-run
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import pandas as pd

PY = sys.executable
SEEDS5 = "42,7,123,2,11"
SEEDS3 = "42,7,123"
CELLS = [("wesad", "resp"), ("wesad", "eda"), ("wesad", "hrv"), ("swell", "hrv"), ("swell", "eda")]
SIGNAL = [("wesad", "resp"), ("wesad", "eda")]
FAST = ["--no-supervised", "--no-deep-baselines"]
REQUIRED = ["qad_core.py", "copula_encoding.py", "qad_tost.py", "diag_readout.py", "noise_penalty.py"]


class Later:
    """A step built only when its turn comes (it needs files written by earlier steps)."""

    def __init__(self, desc, fn):
        self.desc, self.fn = desc, fn


def core(ds, mod, tag, *extra, seeds=SEEDS5, jobs=3, data_dir="Dataset"):
    return [PY, "qad_core.py", "--data-dir", data_dir, "--dataset", ds, "--modality", mod,
            "--seeds", seeds, "--tag", tag, "--jobs", str(jobs), *extra]


def tost_later(tag, cell, out=None):
    out = out or f"Output/tost_{tag}"

    def build():
        files = sorted(glob.glob(f"Output/{tag}_s*/perfold.csv"))
        if not files:
            print(f"[tost] no perfold files for {tag}; skipped")
            return None
        return [PY, "qad_tost.py", "--perfold", *files, "--cell", cell, "--out", out]

    return Later(f"python qad_tost.py --perfold Output/{tag}_s*/perfold.csv --cell {cell} --out {out}", build)


def penalty(tag, cell):
    return [PY, "noise_penalty.py", "--perfold", f"Output/{tag}_s*/perfold.csv", "--cell", cell,
            "--out", f"Output/noise_penalty/{tag}"]


def make_hop60(src="Dataset", dst="Dataset_hop60", every=12, names=("wesad_resp.csv",)):
    """Non-overlapping 60-s windows: keep every 12th window (5-s hop) of each subject x condition run."""
    os.makedirs(dst, exist_ok=True)
    for name in names:
        df = pd.read_csv(os.path.join(src, name))
        low = {c.lower(): c for c in df.columns}
        subj, cond = low.get("subject"), low.get("condition")
        if subj is None or cond is None:
            raise SystemExit(f"[hop60] {name}: need 'subject' and 'condition' columns")
        run = ((df[subj] != df[subj].shift()) | (df[cond] != df[cond].shift())).cumsum()
        keep = df.groupby(run).cumcount() % every == 0
        df[keep].to_csv(os.path.join(dst, name), index=False)
        print(f"[hop60] {name}: {len(df)} -> {int(keep.sum())} non-overlapping windows -> {dst}")
    return None


def stage_readout():
    return [[PY, "diag_readout.py"]]


def stage_main():
    return [core(ds, mod, f"ms_{ds}_{mod}") for ds, mod in CELLS]


def stage_tost():
    return [tost_later(f"ms_{ds}_{mod}", f"{ds}/{mod}", out="Output/tost_clean") for ds, mod in CELLS]


def stage_noise():
    items = []
    for ds, mod in SIGNAL:
        tag = f"noisy_{ds}_{mod}"
        items += [core(ds, mod, tag, "--noisy", *FAST), penalty(tag, f"{ds}/{mod}"), tost_later(tag, f"{ds}/{mod}")]
    return items


def stage_noisegrid():
    variants = [("d1q0.001", ["--depol-1q", "0.001"]), ("d1q0.01", ["--depol-1q", "0.01"]),
                ("d2q0.005", ["--depol-2q", "0.005"]), ("d2q0.02", ["--depol-2q", "0.02"]),
                ("ro0.01", ["--readout-err", "0.01"]), ("ro0.03", ["--readout-err", "0.03"]),
                ("amp0.05", ["--amp-damp", "0.05"])]
    items = []
    for ds, mod in SIGNAL:
        for name, args in variants:
            tag = f"grid_{name}_{ds}_{mod}"
            items += [core(ds, mod, tag, "--noisy", *args, *FAST, seeds="42"), penalty(tag, f"{ds}/{mod}")]
    return items


def stage_shots():
    items = []
    for ds, mod in SIGNAL:
        for s in (256, 1024, 4096, 8192):
            tag = f"shots{s}_{ds}_{mod}"
            items += [core(ds, mod, tag, "--noisy", "--shots", str(s), *FAST, seeds="42"), penalty(tag, f"{ds}/{mod}")]
    return items


def stage_negctrl():
    variants = ([(f"mid{v}", ["--pq-mid-amp", v]) for v in ("0.05", "0.10", "0.15")]
                + [(f"zz{v}", ["--pq-zz-eps", v]) for v in ("0.02", "0.05", "0.10")])
    items = []
    for name, args in variants:
        tag = f"neg_{name}_wesad_resp"
        items += [core("wesad", "resp", tag, "--noisy", *args, *FAST, seeds="42"), penalty(tag, "wesad/resp")]
    return items


def stage_modep():
    items = []
    for mod in ("hrv", "resp"):
        for n in (2, 5):
            tag = f"msP{n}_wesad_{mod}"
            items += [core("wesad", mod, tag, "--onboard-minutes", str(n), *FAST), tost_later(tag, f"wesad/{mod}")]
    return items


def stage_sensitivity():
    items = []
    for name, args in (("tail0", ["--copula-tail", "0.0"]), ("tail0.1", ["--copula-tail", "0.1"]),
                       ("meanpool", ["--supernode-mode", "mean"])):
        tag = f"sens_{name}_wesad_resp"
        items += [core("wesad", "resp", tag, *args, *FAST), tost_later(tag, "wesad/resp")]
    items.append(Later("create Dataset_hop60 (every 12th window of each condition run)", make_hop60))
    tag = "sens_hop60_wesad_resp"
    items += [core("wesad", "resp", tag, *FAST, data_dir="Dataset_hop60"), tost_later(tag, "wesad/resp")]
    for ds, mod in SIGNAL:
        for g in ("0.1", "0.3", "1.0", "3.0", "6.75"):
            tag = f"gamma{g}_{ds}_{mod}"
            items += [core(ds, mod, tag, "--angle-mode", "tanh", "--no-gamma-select", "--gamma", g, *FAST,
                           seeds=SEEDS3),
                      tost_later(tag, f"{ds}/{mod}")]
    return items


STAGES = {"readout": stage_readout, "main": stage_main, "tost": stage_tost, "noise": stage_noise,
          "noisegrid": stage_noisegrid, "shots": stage_shots, "negctrl": stage_negctrl, "modep": stage_modep,
          "sensitivity": stage_sensitivity}


def completed(cmd):
    """True when cmd is a qad_core run whose per-seed perfold.csv files all exist."""
    if len(cmd) < 2 or not cmd[1].endswith("qad_core.py"):
        return False
    tag = cmd[cmd.index("--tag") + 1]
    seeds = cmd[cmd.index("--seeds") + 1].split(",")
    return all(os.path.exists(os.path.join("Output", f"{tag}_s{s}", "perfold.csv")) for s in seeds)


def run(cmd, log_path):
    line = " ".join(["python"] + cmd[1:])
    print(f"\n--> {line}", flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n--> {line}\n")
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for out in p.stdout:
            sys.stdout.write(out)
            f.write(out)
        code = p.wait()
        f.write(f"<-- exit {code} after {time.time() - t0:.0f}s\n")
    if code != 0:
        raise SystemExit(f"\ncommand failed (exit {code}): {line}\nsee {log_path}")


def preflight():
    missing = [f for f in REQUIRED if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"missing files in {os.getcwd()}: {missing}")
    csvs = [f"Dataset/{ds}_{m}.csv" for ds, m in CELLS if not os.path.exists(f"Dataset/{ds}_{m}.csv")]
    if csvs:
        print(f"[warning] feature tables not found: {csvs}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the analysis plan.")
    ap.add_argument("--only", choices=list(STAGES), help="run a single stage")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--force", action="store_true", help="rerun qad_core runs even if their outputs exist")
    a = ap.parse_args()
    preflight()
    os.makedirs("Output/logs", exist_ok=True)
    for stage in ([a.only] if a.only else list(STAGES)):
        print(f"\n{'=' * 78}\n STAGE: {stage}\n{'=' * 78}")
        log = os.path.join("Output", "logs", f"{stage}.log")
        for item in STAGES[stage]():
            if isinstance(item, Later):
                if a.dry_run:
                    print(f"   (built at run time) {item.desc}")
                    continue
                cmd = item.fn()
                if cmd is None:
                    continue
            else:
                cmd = item
            if not a.force and completed(cmd):
                print(f"\n[skip] outputs exist: {' '.join(['python'] + cmd[1:])}")
                continue
            if a.dry_run:
                print("   " + " ".join(["python"] + cmd[1:]))
                continue
            run(cmd, log)
    print("\nAll requested stages finished.")