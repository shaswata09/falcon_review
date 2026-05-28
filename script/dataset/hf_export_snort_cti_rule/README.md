---
license: cc-by-nc-nd-4.0
task_categories:
- text-generation
- text2text-generation
- sentence-similarity
language:
- en
tags:
- cybersecurity
- cti
- snort
- ids-rules
- rule-generation
- benchmark
size_categories:
- n<1K
---

# FALCON SNORT CTI ↔ Ground-Truth Rule Dataset

Cyber-threat-intelligence descriptions paired with their ground-truth SNORT IDS rule and the LLM-generated decoy rules (hard-negative look-alikes) of that gold rule. This is the FALCON held-out **test** benchmark used both for LLM rule-generation evaluation and for retrieval testing of contrastively fine-tuned sentence encoders.

## Schema

| column | type | description |
|---|---|---|
| `cti` | string | CTI description |
| `gold_rule` | string | ground-truth SNORT IDS rule (recovered via the v1/v2 inverse map) |
| `decoy_rules` | list[string] | LLM-generated decoy rules — the *same* hard negatives published in the companion decoy dataset, indexed by CTI |
| `num_decoys` | int | length of `decoy_rules` (denormalized for filtering) |

## Size

- 802 CTIs
- 3,063 decoys total (mean 3.82 per CTI, range 2-6)
- Single split: `test` (this **is** the held-out test set; do not train on it).

## Provenance

Held out from the FALCON snort3-community-rules fine-tuning corpus (deterministic 10 % test split, `SEED=42`). Gold rules are recovered by inverting the paraphrase pickles `snort3-community-rules_v1.pkl` and `_v2.pkl` (which map `rule -> cti`). For each held-out CTI, `decoy_rules == dummy_snort_rules_v1.pkl[gold_rule]` exactly — this dataset is a CTI-indexed view over the same decoy corpus, denormalized so the held-out benchmark is self-contained.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("shaswatamitra/falcon-snort-cti-rule", split="test")
row = ds[0]
row["cti"]           # CTI description
row["gold_rule"]     # the single ground-truth rule
row["decoy_rules"]   # list of LLM-generated decoy rules (hard negatives)
```

## Intended use

- **LLM rule-generation evaluation.** Prompt an LLM with `cti`; compare the   generated rule against `gold_rule` for exact-match scoring.
- **Retrieval test set.** Held-out evaluation for contrastive sentence encoders   trained on the FALCON snort fine-tuning corpus — for each CTI, rank   `gold_rule` above its `decoy_rules`.

## Citation

```bibtex
@article{mitra2025falcon,
  title={FALCON: Autonomous Cyber Threat Intelligence Mining with LLMs for IDS Rule Generation},
  author={Mitra, Shaswata and Bazarov, Azim and Duclos, Martin and Mittal, Sudip and Piplai, Aritran and Rahman, Md Rayhanur and Zieglar, Edward and Rahimi, Shahram},
  journal={arXiv preprint arXiv:2508.18684},
  year={2025}
}
```
