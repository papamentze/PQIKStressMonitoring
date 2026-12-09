"""
diag_readout.py -- how much of the legacy Q-IK noise penalty came from the state-BitFlip readout model and from the
noisy-pass caps? Legacy encoding and legacy noise levels; WESAD/RESP; one seed.
  noise_penalty = AUROC(noisy) - AUROC(capped clean): same windows, same references
  cap_effect    = AUROC(capped clean) - AUROC(clean)
  legacy_reported  = AUROC(noisy) - AUROC(clean), noise and capping together, as measured with the legacy settings
"""
import os

os.environ["QAD_NOISY_IK_ONLY"] = "1"
import pandas as pd

import qad_core as C

LEGACY = dict(angle_mode="tanh", supernode_mode="mean", readout_model="state",
              depol_1q=0.01, depol_2q=0.10, amp_damp=0.05, phase_damp=0.02)

rows = []
for ro in (0.20, 0.0):
    cfg = C.Config(dataset="wesad", modality="resp", noisy=True, readout_err=ro, supervised=False,
                   deep_baselines=False, pq_ik=False, jobs=3, seed=42, tag=f"diag_ro{ro}", **LEGACY).finalize()
    pf, _, _ = C.evaluate(cfg)
    for fmap in ("shallow", "entangle"):
        a, b, c = (pf[pf.arm == f"UQ:{fmap}:{t}:IK"].set_index("subject").auroc
                   for t in ("noisy", "cleancap", "clean"))
        rows.append(dict(readout=ro, map=fmap, noise_penalty=(a - b).mean(), cap_effect=(b - c).mean(),
                         legacy_reported=(a - c).mean()))

out = pd.DataFrame(rows)
print(out.round(3).to_string(index=False))
os.makedirs("Output", exist_ok=True)
out.to_csv("Output/diag_readout.csv", index=False)
print("saved Output/diag_readout.csv")