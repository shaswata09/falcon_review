#!/usr/bin/env python3
"""Chain-validator rescue analysis: among samples where the chain had to iterate
(iterations > 1), how many single-shot FAILURES did the chain turn into PASSES?
Aligns single_shot vs chain_validator by CTI index (same order) per model/family/
thinking. Stores per-model + detailed CSVs so the notebook never re-reads pkls."""
import pickle, glob, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/home/shaswata/Desktop/falcon")
E2E = ROOT / "results/end-to-end_quantitative"
OUT = ROOT / "results/mode_model_evaluation"; OUT.mkdir(parents=True, exist_ok=True)

def passed(r):     return bool((r.get("final_validation") or {}).get("all_passed"))
def iters(r):      return int(r.get("iterations", 1) or 1)
def sem(r):
    s = (r.get("final_validation") or {}).get("semantic", {}).get("scores") or []
    return float(s[0]) if s else np.nan

rows = []
for fam in ("snort", "yara"):
    for d in sorted(glob.glob(str(E2E / fam / "*/"))):
        model = os.path.basename(d.rstrip("/"))
        if model.startswith("_"):
            continue
        # match single_shot <-> chain_validator on the same thinking suffix
        chains = {os.path.basename(p).replace("chain_validator__", ""): p
                  for p in glob.glob(os.path.join(d, "chain_validator__*.pkl"))}
        singles = {os.path.basename(p).replace("single_shot__", ""): p
                   for p in glob.glob(os.path.join(d, "single_shot__*.pkl"))}
        for suf in sorted(set(chains) & set(singles)):
            C = pickle.load(open(chains[suf], "rb"))
            S = pickle.load(open(singles[suf], "rb"))
            n = min(len(C), len(S))
            think = suf.replace(".pkl", "")
            for i in range(n):
                rows.append({
                    "family": fam, "nickname": model, "thinking_state": think,
                    "single_pass": passed(S[i]), "chain_pass": passed(C[i]),
                    "chain_iters": iters(C[i]),
                    "single_sem": sem(S[i]), "chain_sem": sem(C[i]),
                })

det = pd.DataFrame(rows)
det.to_parquet(OUT / "chain_rescue_samples.parquet")          # per-CTI, for any deeper view

# iteration-required subset = chain actually iterated
it = det[det.chain_iters > 1].copy()
def summarise(g):
    sf = g[~g.single_pass]                          # single-shot FAILED (rescue candidates)
    return pd.Series({
        "n_total":          len(g),
        "n_iter_required":  len(g),
        "n_single_fail":    len(sf),
        "n_rescued":        int(sf.chain_pass.sum()),               # fail -> pass
        "n_still_fail":     int((~sf.chain_pass).sum()),            # fail -> still fail
        "rescue_rate":      (sf.chain_pass.mean() if len(sf) else np.nan),
        "sem_single_fail":  float(sf.single_sem.mean()) if len(sf) else np.nan,
        "sem_chain_fail":   float(sf.chain_sem.mean()) if len(sf) else np.nan,
    })

per_model = it.groupby("nickname").apply(summarise).reset_index().sort_values("n_rescued", ascending=False)
per_model.to_csv(OUT / "chain_rescue_per_model.csv", index=False)
per_cfg = it.groupby(["nickname", "family", "thinking_state"]).apply(summarise).reset_index()
per_cfg.to_csv(OUT / "chain_rescue_per_config.csv", index=False)

print(f"samples total={len(det)}  iteration-required={len(it)}")
print("\nPer model (iteration-required samples):")
print(per_model[["nickname","n_iter_required","n_single_fail","n_rescued","n_still_fail","rescue_rate"]]
      .to_string(index=False))
print("\nwrote chain_rescue_per_model.csv, chain_rescue_per_config.csv, chain_rescue_samples.parquet")
