#!/usr/bin/env python3
"""Consolidated mode/model evaluation across the e2e generation runs.

For every (family, model, mode, thinking_state) and both perspectives
  - cti_rule  : score(CTI, generated_rule)
  - rule_gtrule: score(generated_rule, gt_rule)
computes generation coverage (n_rules/n_rows), validator pass-rates, mean
iterations, and three semantic metrics (FALCON CTI-Rule sigmoid+cosine, RAGAS
OpenAI-cosine, BERTScore-F1). Writes one master measures parquet+csv per
perspective so the analysis notebook never re-runs scoring.

Usage: batch_mode_model_eval.py [snort|yara|all]
"""
import os, sys, json, pickle, glob, re
from pathlib import Path
import numpy as np

ROOT = Path("/home/shaswata/Desktop/falcon")
E2E = ROOT / "results/end-to-end_quantitative"
OUT = ROOT / "results/mode_model_evaluation"; OUT.mkdir(parents=True, exist_ok=True)
FAMS = ["snort", "yara"] if len(sys.argv) < 2 or sys.argv[1] == "all" else [sys.argv[1]]
ONLY = os.environ.get("ONLY_MODEL")          # if set (comma-sep ok), score just these models and MERGE into master
ONLY_SET = set(ONLY.split(",")) if ONLY else None
DEVICE = "cuda"
BERT_MODEL = "roberta-large"

reg = {m["nickname"]: m for m in json.load(open(ROOT / "script/run_experiment/llm_registry.json"))["models"]}

def parse_artifact(path):
    base = os.path.basename(path)[:-4]            # strip .pkl
    mode, _, think = base.partition("__")
    return mode, think

def pass_rates(rows):
    n = len(rows) or 1
    def fv(r): return r.get("final_validation") or {}
    syn = sum(1 for r in rows if fv(r).get("syntax", {}).get("status")) / n
    sem = sum(1 for r in rows if fv(r).get("semantic", {}).get("status")) / n
    def ps(r):
        s = fv(r).get("performance", {}).get("score"); return 999 if s is None else s
    perf = sum(1 for r in rows if ps(r) <= 20) / n
    allp = sum(1 for r in rows if fv(r).get("all_passed")) / n
    return syn, sem, perf, allp


# ----------------------------- embedding caches ----------------------------- #
import torch
from transformers import AutoModel, AutoTokenizer
import bert_score
from openai import OpenAI
oai = OpenAI() if os.environ.get("OPENAI_API_KEY") else None

def falcon_embedder(family):
    repo = f"shaswatamitra/falcon-{family}-bi-all-mpnet-base-v2"
    tok = AutoTokenizer.from_pretrained(repo); model = AutoModel.from_pretrained(repo).to(DEVICE).eval()
    cache = {}
    @torch.no_grad()
    def embed(texts):
        todo = [t for t in dict.fromkeys(texts) if t not in cache]
        for i in range(0, len(todo), 64):
            b = todo[i:i+64]
            e = tok(b, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
            v = torch.nn.functional.normalize(model(**e).last_hidden_state[:, 0], p=2, dim=1).cpu().numpy()
            for t, x in zip(b, v): cache[t] = x
        return np.stack([cache[t] for t in texts])
    return embed

def openai_embedder(family):
    cp = E2E / family / "_scorer_comparison" / "openai_emb_cache.pkl"
    cache = pickle.load(open(cp, "rb")) if cp.is_file() else {}
    def embed(texts):
        todo = [t for t in dict.fromkeys(texts) if t not in cache]
        for i in range(0, len(todo), 256):
            b = [t[:8000] for t in todo[i:i+256]]
            for t, d in zip(todo[i:i+256], oai.embeddings.create(model="text-embedding-3-small", input=b).data):
                cache[t] = np.array(d.embedding, np.float32)
        if todo:
            cp.parent.mkdir(parents=True, exist_ok=True); pickle.dump(cache, open(cp, "wb"))
        out = []
        for t in texts:
            v = cache[t]; n = np.linalg.norm(v); out.append(v / n if n else v)
        return np.stack(out)
    return embed

def bert_f1(a_texts, b_texts, _cache={}):
    pairs = list(zip(a_texts, b_texts))
    todo = [p for p in dict.fromkeys(pairs) if p not in _cache]
    for i in range(0, len(todo), 4000):                       # chunk to bound memory
        chunk = todo[i:i+4000]
        refs = [p[0] for p in chunk]; cands = [p[1] for p in chunk]
        _, _, F = bert_score.score(cands, refs, model_type=BERT_MODEL, lang="en",
                                   rescale_with_baseline=True, device=DEVICE, batch_size=256, verbose=False)
        for p, f in zip(chunk, F.tolist()): _cache[p] = f
    return np.array([_cache[p] for p in pairs])


PERSPECTIVES = {"cti_rule": ("cti", "generated_rule"), "rule_gtrule": ("generated_rule", "gt_rule")}

for fam in FAMS:
    print(f"\n========== {fam} ==========", flush=True)
    arts = []
    for d in sorted(glob.glob(str(E2E / fam / "*/"))):
        model = os.path.basename(d.rstrip("/"))
        if model.startswith("_"): continue
        if ONLY_SET and model not in ONLY_SET: continue
        for p in sorted(glob.glob(os.path.join(d, "*.pkl"))):
            mode, think = parse_artifact(p)
            rows = pickle.load(open(p, "rb"))
            arts.append({"model": model, "mode": mode, "think": think, "rows": rows})
    print(f"  {len(arts)} artifacts from {len({a['model'] for a in arts})} models", flush=True)

    f_emb = falcon_embedder(fam)
    o_emb = openai_embedder(fam) if oai else None

    for persp, (ka, kb) in PERSPECTIVES.items():
        print(f"  -- perspective {persp} ({ka} vs {kb})", flush=True)
        records = []
        for a in arts:
            rows = a["rows"]
            kept = [r for r in rows if isinstance(r.get("generated_rule"), str) and r["generated_rule"].strip()
                    and isinstance(r.get(ka), str) and isinstance(r.get(kb), str) and r[ka].strip() and r[kb].strip()]
            n_rows, n_rules = len(rows), len(kept)
            syn, sem, perf, allp = pass_rates(rows)
            iters = [r.get("iterations", 1) for r in rows if isinstance(r.get("iterations"), (int, float))]
            rec = {"family": fam, "perspective": persp, "nickname": a["model"],
                   "mode": a["mode"], "thinking_state": a["think"],
                   "n_rows": n_rows, "n_rules": n_rules,
                   "gen_rate": n_rules / n_rows if n_rows else 0.0,
                   "mean_iterations": float(np.mean(iters)) if iters else 1.0,
                   "pass_syntactic": syn, "pass_semantic": sem,
                   "pass_performance": perf, "pass_all_three": allp}
            m = reg.get(a["model"], {})
            rec.update({"vendor": m.get("vendor"), "bucket": m.get("bucket"),
                        "param_count_b": m.get("param_count_b"), "cybersec_ft": m.get("cybersec_ft"),
                        "thinking_toggle": m.get("thinking_toggle"), "tool_calling": m.get("tool_calling")})
            if kept:
                A = [r[ka] for r in kept]; B = [r[kb] for r in kept]
                ea, eb = f_emb(A), f_emb(B)
                cos = np.sum(ea * eb, axis=1)
                rec["falcon_cos_mean"] = float(cos.mean())
                rec["falcon_sigmoid_mean"] = float((1 / (1 + np.exp(-cos))).mean())
                rec["falcon_cos_scores"] = cos.round(4).tolist()
                bf = bert_f1(A, B)
                rec["bert_f1_mean"] = float(bf.mean()); rec["bert_f1_scores"] = bf.round(4).tolist()
                if o_emb:
                    oa, ob = o_emb(A), o_emb(B)
                    rc = np.sum(oa * ob, axis=1)
                    rec["ragas_cos_mean"] = float(rc.mean()); rec["ragas_cos_scores"] = rc.round(4).tolist()
                else:
                    rec["ragas_cos_mean"] = None; rec["ragas_cos_scores"] = []
            else:
                for k in ("falcon_cos_mean", "falcon_sigmoid_mean", "bert_f1_mean", "ragas_cos_mean"):
                    rec[k] = None
                for k in ("falcon_cos_scores", "bert_f1_scores", "ragas_cos_scores"): rec[k] = []
            records.append(rec)
            print(f"     {a['model']:<26} {a['mode']:<16}{a['think']:<13} "
                  f"n={n_rules}/{n_rows} falcon={rec.get('falcon_sigmoid_mean')} ", flush=True)

        import pandas as pd
        df = pd.DataFrame(records)
        out_pq = OUT / f"measures_{persp}_{fam}.parquet"
        if ONLY_SET and out_pq.is_file():        # merge: replace only these models' rows, keep the rest
            old = pd.read_parquet(out_pq)
            df = pd.concat([old[~old.nickname.isin(ONLY_SET)], df], ignore_index=True)
        df.to_parquet(out_pq)
        df.drop(columns=[c for c in df.columns if c.endswith("_scores")]).to_csv(
            OUT / f"measures_{persp}_{fam}.csv", index=False)
        print(f"  wrote {out_pq}  ({df.shape})", flush=True)

print("\nDONE", flush=True)
