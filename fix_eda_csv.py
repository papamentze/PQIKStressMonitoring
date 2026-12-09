"""
fix_eda_csv.py -- post-hoc fix of existing EDA tables when the raw signals are not available.

Windows with no detected SCR (NSCR == 0) stored SCR_AMP_MEAN / SCR_AMP_MAX as NaN, which the encoder then
median-imputed ("no response" encoded as "typical"). They are set to 0 here, exactly what the corrected
extractor produces. PHASIC_AUC cannot be recomputed without the raw signal, so it is excluded at load time.
Originals are backed up once to <data-dir>/backup/; every run starts from the backup, so the script is idempotent.

  python fix_eda_csv.py --data-dir Dataset
"""
import argparse
import os
import shutil

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="Dataset")
a = ap.parse_args()

for name in ("wesad_eda.csv", "swell_eda.csv"):
    path = os.path.join(a.data_dir, name)
    if not os.path.exists(path):
        print(f"[skip] {path} not found")
        continue
    bdir = os.path.join(a.data_dir, "backup")
    os.makedirs(bdir, exist_ok=True)
    bak = os.path.join(bdir, name.replace(".csv", ".orig.csv"))
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    df = pd.read_csv(bak)
    if "NSCR" not in df.columns:
        print(f"[skip] {name}: no NSCR column")
        continue
    none = df["NSCR"] == 0
    print(f"\n{name}: {len(df)} windows, {int(none.sum())} with no SCR ({none.mean():.1%})")
    for col in ("SCR_AMP_MEAN", "SCR_AMP_MAX"):
        if col not in df.columns:
            continue
        print(f"   {col}: NaN where NSCR == 0: {int(df.loc[none, col].isna().sum())} | "
              f"NaN where NSCR > 0: {int(df.loc[~none, col].isna().sum())}  (expected 0)")
        df.loc[none, col] = 0.0
    df.to_csv(path, index=False)
    print(f"   written {path} (original kept at {bak})") 