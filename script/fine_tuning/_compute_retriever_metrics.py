#!/usr/bin/env python3
"""Compute Recall@10 / MAP / Semantic Recall (recall@1) / Threshold for each scorer
on the validation set, ranking each CTI against the gold-rule candidate pool.
Caches similarity matrices (.npy) and metrics (.json) so it never re-runs.

Usage: compute_retriever_metrics.py <family> <scorer1,scorer2,...|all>
"""
import os, sys, json, pickle, glob, re, hashlib
from pathlib import Path
import numpy as np

ROOT = Path("/home/shaswata/Desktop/falcon")
FAMILY = sys.argv[1]
WHICH = sys.argv[2] if len(sys.argv) > 2 else "all"
CACHE = ROOT / "results" / "end-to-end_quantitative" / FAMILY / "_scorer_comparison"
CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "" else "cpu"

# ---- load eval CTIs + the consolidated candidate pool (FALCON retriever recipe) ----
# cti_eval_data: {CTI: [relevant rules...]}. Pool = all relevant rules concatenated
# (with dups), exactly as results/cti-rule_retriever/*/FALCON.ipynb builds it.
eval_data = pickle.load(open(ROOT / "data/evaluation/cti-rule" / FAMILY / f"cti_{FAMILY}_eval_data.pkl", "rb"))
ctis = [c for c in eval_data.keys() if eval_data.get(c)]   # drop CTIs with no relevant rules
pool = [r for c in ctis for r in eval_data[c]]
first_idx = {}
for j, r in enumerate(pool):
    first_idx.setdefault(r, j)
gt_idx = [[first_idx[r] for r in eval_data[c]] for c in ctis]   # relevants per CTI
# matched (cti, its first relevant) for the diagonal/threshold view
diag = np.array([gt_idx[i][0] for i in range(len(ctis))])
n, m = len(ctis), len(pool)
print(f"[{FAMILY}] CTIs={n}  consolidated candidate pool={m}", flush=True)


# ----------------------------- metric helpers ------------------------------- #
def average_precision(gt, ranked):
    gts = set(gt); hits = 0; score = 0.0
    for rank, idx in enumerate(ranked, start=1):
        if idx in gts:
            hits += 1; score += hits / rank
    return score / len(gts) if gts else 0.0

def metrics_from_matrix(M):
    order = np.argsort(-M, axis=1)                 # ranked candidate indices per CTI
    rec10, ap, r1 = [], [], []
    for i in range(n):
        gset = set(gt_idx[i]); top = order[i]
        top10 = top[:10]
        rec10.append(len(gset & set(top10.tolist())) / len(gset) * 100)   # fractional recall@10
        ap.append(average_precision(gt_idx[i], top.tolist()))
        r1.append(1.0 if int(top[0]) in gset else 0.0)                    # recall@1
    # F1-optimal threshold: matched (cti, its relevant) vs unmatched, min-max normalised
    lo, hi = float(M.min()), float(M.max()); rng = (hi - lo) or 1.0
    Mn = (M - lo) / rng
    matched = Mn[np.arange(n), diag]
    mask = np.ones((n, m), dtype=bool)
    for i in range(n):
        mask[i, gt_idx[i]] = False
    unmatched = Mn[mask]
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0, 1, 201):
        tp = float(np.sum(matched >= t)); fp = float(np.sum(unmatched >= t))
        if tp == 0: continue
        prec, rec = tp / (tp + fp), tp / n
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best_f1: best_f1, best_t = f1, float(t)
    return {"recall@10": round(float(np.mean(rec10)), 2), "MAP": round(float(np.mean(ap) * 100), 2),
            "sem_recall": round(float(np.mean(r1)), 4), "threshold": round(best_t, 4)}


def _tok(s): return re.findall(r"\w+", s.lower())


# ----------------------------- scorer matrices ------------------------------ #
def matrix_cti_rule():
    import torch
    from transformers import AutoModel, AutoTokenizer
    repo = f"shaswatamitra/falcon-{FAMILY}-bi-all-mpnet-base-v2"
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(DEVICE).eval()
    @torch.no_grad()
    def emb(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            e = tok(texts[i:i+bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
            v = model(**e).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy())
        return np.concatenate(out)
    return emb(ctis) @ emb(pool).T

def matrix_ragas():
    cache_path = CACHE / "openai_emb_cache.pkl"
    cache = pickle.load(open(cache_path, "rb")) if cache_path.is_file() else {}
    need = [t for t in set(ctis) | set(pool) if t not in cache]
    if need:
        from openai import OpenAI
        cli = OpenAI()
        for i in range(0, len(need), 256):
            batch = [t[:8000] for t in need[i:i+256]]
            r = cli.embeddings.create(model="text-embedding-3-small", input=batch)
            for t, d in zip(need[i:i+256], r.data):
                cache[t] = np.array(d.embedding, dtype=np.float32)
        pickle.dump(cache, open(cache_path, "wb"))
        print(f"  embedded {len(need)} new texts via OpenAI", flush=True)
    def stack(texts):
        A = np.stack([cache[t] for t in texts]).astype(np.float32)
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    return stack(ctis) @ stack(pool).T

def matrix_tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer().fit(ctis + pool)
    A = vec.transform(ctis); B = vec.transform(pool)
    A = A.multiply(1.0 / (np.sqrt(A.multiply(A).sum(1)) + 1e-9))
    B = B.multiply(1.0 / (np.sqrt(B.multiply(B).sum(1)) + 1e-9))
    return np.asarray((A @ B.T).todense())

def matrix_bm25():
    from rank_bm25 import BM25Okapi
    bm = BM25Okapi([_tok(r) for r in pool])
    M = np.zeros((n, m), dtype=np.float32)
    for i, c in enumerate(ctis):
        M[i] = bm.get_scores(_tok(c))
    return M

def matrix_bert():
    import bert_score, torch
    M = np.zeros((n, m), dtype=np.float32)
    CH = 40  # CTIs per chunk -> CH*m pairs per bert_score call
    for s in range(0, n, CH):
        cs = ctis[s:s+CH]
        cands, refs = [], []
        for c in cs:
            for r in pool:
                refs.append(c); cands.append(r)
        _, _, F = bert_score.score(cands, refs, model_type="roberta-large", lang="en",
                                   rescale_with_baseline=True, device=DEVICE,
                                   batch_size=256, verbose=False)
        M[s:s+len(cs)] = F.numpy().reshape(len(cs), m)
        print(f"  bert rows {s+len(cs)}/{n}", flush=True)
    return M

SCORERS = {"CTI-Rule (ours)": ("cti_rule", matrix_cti_rule),
           "RAGAS": ("ragas", matrix_ragas),
           "BM25": ("bm25", matrix_bm25),
           "TF-IDF + Cosine": ("tfidf", matrix_tfidf),
           "BERT-F1": ("bert", matrix_bert)}

want = list(SCORERS) if WHICH == "all" else [k for k in SCORERS if SCORERS[k][0] in WHICH.split(",")]
out_path = CACHE / f"retriever_semantic_{FAMILY}.json"
results = json.load(open(out_path)) if out_path.is_file() else {}

for name in want:
    slug, fn = SCORERS[name]
    npy = CACHE / f"simmat_{FAMILY}_{slug}.npy"
    if npy.is_file():
        M = np.load(npy)
        print(f"[{name}] loaded cached matrix {M.shape}", flush=True)
    else:
        print(f"[{name}] computing matrix ...", flush=True)
        M = fn().astype(np.float32)
        np.save(npy, M)
    results[name] = metrics_from_matrix(M)
    print(f"[{name}] {results[name]}", flush=True)
    json.dump(results, open(out_path, "w"), indent=2)

print(f"[{FAMILY}] wrote {out_path}", flush=True)
