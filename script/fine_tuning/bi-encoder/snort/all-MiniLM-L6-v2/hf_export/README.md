---
license: cc-by-nc-nd-4.0
tags:
- cybersecurity
- cti
- snort
- contrastive-learning
- sentence-similarity
- bi-encoder
library_name: transformers
base_model: sentence-transformers/all-MiniLM-L6-v2
---

# FALCON bi-encoder — SNORT / `all-MiniLM-L6-v2`

Contrastive encoder fine-tuned to map CTI text and SNORT rules into a shared embedding space.
Backbone: `sentence-transformers/all-MiniLM-L6-v2`.

## Test-set metrics

| split | recall@1 | F1 | threshold | diag mean | off-diag mean |
|---|---:|---:|---:|---:|---:|
| pretrained | 0.7993 | 0.3346 | 0.7216 | 0.9425 | 0.8358 |
| run_0 | 0.9551 | 0.9070 | 0.7012 | 0.9319 | 0.0825 |
| run_1 | 0.9564 | 0.9164 | 0.6920 | 0.9278 | 0.0528 |
| run_2 | 0.9539 | 0.9161 | 0.6974 | 0.9345 | 0.0550 |
| run_3 | 0.9526 | 0.9302 | 0.7038 | 0.9452 | 0.0377 |
| run_4 | 0.9551 | 0.9159 | 0.7038 | 0.9543 | 0.0052 |

## Training

Symmetric InfoNCE / NT-Xent over in-batch negatives. Best checkpoint selected by validation loss.

- **Run 0** — batch=16, epochs=5, lr=2e-05, schedule=constant, T=0.05
- **Run 1** — batch=50, epochs=10, lr=2e-05, schedule=constant, T=0.05
- **Run 2** — batch=70, epochs=30, lr=2e-05, schedule=constant, T=0.05
- **Run 3** — batch=128, epochs=30, lr=5e-05, schedule=warmup_cosine, T=0.05
- **Run 4** — batch=70, epochs=50, lr=2e-05, schedule=constant, T=0.07

## Loading

```python
from transformers import AutoModel, AutoTokenizer
tok   = AutoTokenizer.from_pretrained("shaswatamitra/falcon-snort-bi-all-MiniLM-L6-v2")
model = AutoModel.from_pretrained("shaswatamitra/falcon-snort-bi-all-MiniLM-L6-v2")
```

## Citation

```bibtex
@article{mitra2025falcon,
  title={FALCON: Autonomous Cyber Threat Intelligence Mining with LLMs for IDS Rule Generation},
  author={Mitra, Shaswata and Bazarov, Azim and Duclos, Martin and Mittal, Sudip and Piplai, Aritran and Rahman, Md Rayhanur and Zieglar, Edward and Rahimi, Shahram},
  journal={arXiv preprint arXiv:2508.18684},
  year={2025}
}
```
