---
license: cc-by-nc-nd-4.0
tags:
- cybersecurity
- cti
- yara
- contrastive-learning
- sentence-similarity
- bi-encoder
library_name: transformers
base_model: sentence-transformers/all-MiniLM-L6-v2
---

# FALCON bi-encoder — YARA / `all-MiniLM-L6-v2`

Contrastive encoder fine-tuned to map CTI text and YARA rules into a shared embedding space.
Backbone: `sentence-transformers/all-MiniLM-L6-v2`.

## Test-set metrics

| split | recall@1 | F1 | threshold | diag mean | off-diag mean |
|---|---:|---:|---:|---:|---:|
| pretrained | 0.7980 | 0.5409 | 0.7171 | 0.9198 | 0.7944 |
| run_0 | 0.9476 | 0.9075 | 0.7075 | 0.9657 | 0.1632 |
| run_1 | 0.9487 | 0.9262 | 0.7081 | 0.9649 | 0.0723 |
| run_2 | 0.9498 | 0.9156 | 0.7089 | 0.9674 | 0.0953 |
| run_3 | 0.9487 | 0.9347 | 0.7080 | 0.9672 | 0.0671 |
| run_4 | 0.9509 | 0.9355 | 0.7078 | 0.9765 | 0.0067 |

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
tok   = AutoTokenizer.from_pretrained("shaswatamitra/falcon-yara-bi-all-MiniLM-L6-v2")
model = AutoModel.from_pretrained("shaswatamitra/falcon-yara-bi-all-MiniLM-L6-v2")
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
