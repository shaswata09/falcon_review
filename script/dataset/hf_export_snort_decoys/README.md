---
license: cc-by-nc-nd-4.0
task_categories:
- sentence-similarity
- feature-extraction
language:
- en
tags:
- cybersecurity
- snort
- ids-rules
- contrastive-learning
- hard-negatives
size_categories:
- 1K<n<10K
---

# FALCON SNORT Rule ↔ Decoy-Rule Dataset

Ground-truth SNORT IDS rules paired with LLM-generated look-alike rules ("decoy" or "deprecated" rules). Intended as **hard negatives** for contrastive sentence-encoder fine-tuning and as a robustness benchmark for rule-versus-look-alike retrieval.

## Schema

| column | type | description |
|---|---|---|
| `rule` | string | ground-truth SNORT IDS rule (full source) |
| `decoy_rules` | list[string] | LLM-generated look-alike rules (3-8 per anchor) |
| `num_decoys` | int | length of `decoy_rules` (denormalized for filtering) |

## Size

- 4,017 anchor rules
- 15,217 decoys total  (mean 3.79 per anchor, range 0-6)

## Loading

```python
from datasets import load_dataset
ds = load_dataset("shaswatamitra/falcon-snort-rule-decoys", split="train")
row = ds[0]
row["rule"]          # the anchor
row["decoy_rules"]   # list of hard negatives
```

Pair with the FALCON CTI ↔ Rule dataset (`shaswatamitra/falcon-snort-cti-rule`) to mine triplets `(cti, true_rule, decoy_rule)` for triplet-loss training.

## Generation

Anchor rules are drawn from the same corpus as the CTI ↔ Rule dataset. For each anchor, an LLM is prompted to produce 3-8 distinct rules that look similar at the surface level (same syntactic skeleton, similar message tokens, comparable structure) but differ in their detection logic so they are not behaviourally interchangeable. The naming "deprecated" in user-facing language is interchangeable with "decoy" / "near-miss".

## Intended use

- Hard-negative augmentation for contrastive sentence-encoder fine-tuning (in   addition to in-batch negatives).
- Retrieval-robustness benchmarking: can a model distinguish a real rule from   its look-alikes given the CTI it justifies?

## Citation

```bibtex
@article{mitra2025falcon,
  title={FALCON: Autonomous Cyber Threat Intelligence Mining with LLMs for IDS Rule Generation},
  author={Mitra, Shaswata and Bazarov, Azim and Duclos, Martin and Mittal, Sudip and Piplai, Aritran and Rahman, Md Rayhanur and Zieglar, Edward and Rahimi, Shahram},
  journal={arXiv preprint arXiv:2508.18684},
  year={2025}
}
```
