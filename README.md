# FALCON: Transforming Cyber Threat Intelligence into Deployable IDS Rules with Self-Reflection

[![Paper](https://img.shields.io/badge/arXiv-2508.18684-b31b1b.svg)](https://arxiv.org/abs/2508.18684)
[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)

FALCON is an automated framework that converts **Cyber Threat Intelligence (CTI)** reports into deployable **Snort** and **YARA** intrusion-detection rules. It uses large language models (LLMs) guided by a **self-reflective, multi-validator feedback loop** — no human-in-the-loop is needed at inference time. A fine-tuned **CTI-Rule bi-encoder** provides the semantic similarity signal that closes the loop.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [LLM Roster](#llm-roster)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Running Experiments](#running-experiments)
- [Evaluation Pipeline](#evaluation-pipeline)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

---

## Overview

Given a CTI description, FALCON:

1. **Generates** a candidate IDS rule (Snort or YARA) via an LLM served through vLLM.
2. **Validates** the rule through a three-stage pipeline — **Syntactic → Semantic → Performance** — with short-circuit ordering.
3. **Self-reflects**: on failure, validator feedback is appended to the conversation history and the LLM produces a corrected rule. This **chain-validator loop** repeats until the rule passes all three validators or the retry budget is exhausted.
4. **Evaluates** the final rule both against the input CTI (deployment-realistic) and a held-out ground-truth rule (offline scoring).

The framework compares **single-shot** generation (one LLM call, no feedback) against **chain-validator** generation (iterative refinement) across 22 LLMs, two rule families, and optional thinking-mode toggling.

---

## Architecture

```
CTI Report
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  LLM (vLLM-served)                                   │
│  System prompt + one-shot example + CTI → rule        │
└──────────────┬───────────────────────────────────────┘
               │
               ▼
     ┌─── Syntactic Validator ───┐
     │  Snort parser / YARA       │
     │  yara-python compile       │
     └────────┬──────────────────┘
              │ pass?
              ▼
     ┌─── Semantic Validator ────┐
     │  CTI-Rule bi-encoder       │
     │  (fine-tuned all-mpnet)    │
     │  cosine sim ≥ threshold    │
     └────────┬──────────────────┘
              │ pass?
              ▼
     ┌─── Performance Validator ─┐
     │  Rule-quality scoring      │
     │  (specificity, coverage,   │
     │   false-positive risk)     │
     └────────┬──────────────────┘
              │
         all passed? ──yes──▶ Final Rule
              │
              no
              │
              ▼
     Feedback appended to
     conversation history
              │
              ▼
         LLM re-generates
         (up to 15 retries)
```

---

## LLM Roster

All models are served via **vLLM** with OpenAI-compatible endpoints. The roster is defined in [`script/run_experiment/llm_registry.json`](script/run_experiment/llm_registry.json).

| Bucket | Model | Vendor | Params | Cybersec-FT | Thinking | Tool-Call |
|--------|-------|--------|--------|:-----------:|:--------:|:---------:|
| **<8B** | Llama-3.2-3B-Instruct | Meta | 3.2B | | | ✅ |
| | Phi-4-mini-instruct | Microsoft | 3.8B | | | ✅ |
| | Qwen3-4B | Qwen | 4.0B | | ✅ | ✅ |
| | Gemma-3-4B-it | Google | 4.3B | | | ✅ |
| | Foundation-Sec-8B-Instruct | Foundation AI | 8.0B | ✅ | | |
| | Lily-Cybersecurity-7B-v0.2 | Sego Lily Labs | 7.0B | ✅ | | |
| | SecGPT | Clouditera | 7.0B | ✅ | | |
| | Llama-Primus-Base | Trend Micro | 8.0B | ✅ | | |
| | Granite-4.1-3B | IBM | 3.0B | | | ✅ |
| **8–30B** | Llama-3.1-8B-Instruct | Meta | 8.0B | | | ✅ |
| | Qwen3-14B | Qwen | 14.0B | | ✅ | ✅ |
| | Mistral-Small-3.2-24B | Mistral | 24.0B | | | ✅ |
| | Nemotron-3-Nano-30B-A3B | NVIDIA | 30B/3B | | ✅ | ✅ |
| | Granite-4.1-8B | IBM | 8.0B | | | ✅ |
| | Granite-4.1-30B | IBM | 30.0B | | | ✅ |
| **30–120B** | Qwen3-32B | Qwen | 32.0B | | ✅ | ✅ |
| | Nemotron-Super-49B | NVIDIA | 49.0B | | ✅ | ✅ |
| | Llama-4-Scout-17B-16E | Meta | 109B/17B | | | ✅ |
| | GLM-4.5-Air | Z.ai | 106B/12B | | ✅ | ✅ |
| **120–400B** | GPT-OSS-120B | OpenAI | 117B/5.1B | | ✅ | ✅ |
| | Qwen3-235B-A22B | Qwen | 235B/22B | | ✅ | ✅ |
| | Nemotron-Ultra-253B | NVIDIA | 253B | | ✅ | ✅ |
| | Mistral-Medium-3.5-128B | Mistral | 128B | | | ✅ |

**Cybersec-FT models** run in `single_shot` + `chain_validator` modes only (no native tool-calling).  
**Thinking-toggle models** are evaluated under both `thinking_on` and `thinking_off` states.

---

## Project Structure

```
falcon/
├── src/                          # Core library
│   ├── pipeline/                 # Rule extraction / post-processing
│   │   └── parser_vllm.py        # Qwen3-32B-based rule extractor for cybersec LLMs
│   ├── validator/
│   │   ├── syntactic/            # Snort parser + YARA yara-python compile check
│   │   ├── semantic/             # Fine-tuned CTI-Rule bi-encoder similarity scorer
│   │   ├── performance/          # Rule quality / specificity / FP-risk scorer
│   │   └── operational/          # Operational testing (PCAP replay, etc.)
│   ├── models/cybersec/          # Cybersec model definitions
│   ├── data_io/loaders/          # Dataset loaders
│   └── hypotheses/               # Hypothesis testing utilities
│
├── script/                       # Experiment scripts & notebooks
│   ├── run_experiment/           # End-to-end experiment runners
│   │   ├── llm_registry.json     # Central LLM roster (22 models)
│   │   ├── _lib/                 # Shared experiment library
│   │   │   ├── modes.py          # single_shot, chain_validator pipelines
│   │   │   ├── validators.py     # ValidatorBundle (syntax → semantic → perf)
│   │   │   ├── vllm_client.py    # vLLM discovery + thinking-toggle translation
│   │   │   ├── registry.py       # LLM registry loader
│   │   │   └── encoder.py        # Fine-tuned CTI-Rule bi-encoder loader
│   │   ├── snort/                # Per-model Snort experiment notebooks
│   │   ├── yara/                 # Per-model YARA experiment notebooks
│   │   └── test_vllm_parser.py   # Parser integration tests
│   ├── fine_tuning/              # Encoder fine-tuning
│   │   ├── bi-encoder/           # Bi-encoder (all-mpnet, MiniLM, e5) sweeps
│   │   └── dual-encoder/         # Dual-encoder architecture sweeps
│   ├── dataset/                  # Dataset construction notebooks
│   ├── model_prep/               # Model download scripts
│   ├── analysis/                 # Hypothesis testing & analysis
│   └── validator/                # Standalone validator demo notebooks
│
├── configs/                      # Configuration files
│   ├── datasets/falcon/          # FALCON dataset config
│   ├── models/cybersec/          # Cybersec model configs
│   ├── embeddings/general/       # Embedding model configs (mpnet, MiniLM, e5)
│   └── prompts/{snort,yara}/     # Prompt templates
│
├── data/                         # Datasets
│   ├── evaluation/cti-rule/      # (CTI, rule) eval pairs for Snort & YARA
│   ├── generation/               # Ground-truth rules, dummy rules, CTI splits
│   ├── processed/                # Preprocessed dataset splits
│   └── qualitative/              # SME-rated PDFs for qualitative eval
│
├── results/                      # Experiment outputs
│   ├── end-to-end_quantitative/  # Per-model e2e notebooks & pickles (Snort + YARA)
│   ├── LLM_cti-rule/             # Generated-rule vs CTI scoring
│   ├── LLM_Rule_GtRule/          # Generated-rule vs ground-truth scoring
│   ├── cti-rule_retriever/       # Retriever (encoder) evaluation
│   ├── mode_model_evaluation/    # Cross-model/mode analysis, figures, CSV/LaTeX
│   ├── qualitative/sme_likert/   # SME Likert-scale evaluation
│   └── operational/pcap_replay/  # Operational PCAP-replay testing
│
├── models/cybersec/              # Downloaded model weights (gitignored)
├── appendix/                     # Paper appendix figures (PDF + PNG)
├── ui/                           # Dashboard (client + server)
├── start_vllm.sh                 # vLLM server launcher (GPU-aware, multi-model)
├── gpu_monitor.sh                # Real-time GPU utilization monitor
├── config.py                     # Legacy transformer training config
├── requirements.txt              # Python dependencies
└── .env                          # API keys (gitignored)
```

---

## Setup

### Prerequisites

- **Python 3.12+**
- **CUDA-capable GPU(s)** — the full roster was evaluated on 6× H200 NVL (141 GB each)
- **vLLM** installed in a separate conda environment (see `start_vllm.sh`)

### Installation

```bash
# Clone the repository
git clone https://github.com/shaswata09/falcon_private.git
cd falcon

# Install PyTorch with CUDA 12.8 support (adjust for your GPU)
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 xformers==0.0.35

# Install remaining dependencies
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file (gitignored) with:

```env
HF_TOKEN=<your-huggingface-token>
UPLOAD_TO_HF=true
```

### Model Download

```bash
# Download cybersec-specialized LLMs
./script/model_prep/download_cybersec_models.sh

# Or download specific models
./script/model_prep/download_cybersec_models.sh --only foundation_sec_8b secgpt

# Download all models + embeddings from configs/
python -m script.model_prep.download_all
```

---

## Running Experiments

### 1. Start a vLLM Server

The `start_vllm.sh` script reads the model roster from `llm_registry.json`, auto-selects tensor-parallel size based on model parameters, and picks free GPUs respecting the NVLink topology:

```bash
# Interactive model picker
./start_vllm.sh

# Launch a specific model
./start_vllm.sh qwen3_32b

# Specify GPU placement
./start_vllm.sh mistral_small_32_24b --gpus 2,3

# List all registered models
./start_vllm.sh --list

# Check GPU usage and running vLLM processes
./start_vllm.sh --status
```

**GPU allocation policy** (for 6× H200 NVL):
| Model Size | Tensor Parallel | GPU Selection |
|-----------|:--------------:|---------------|
| ≤ 32B | TP=1 | Island B {2,3} first, then A |
| 33–120B | TP=2 | NVLink pair: {2,3}, {0,1}, {4,5} |
| > 120B | TP=4 | Full island A: {0,1,4,5} |

### 2. Run End-to-End Experiments

Each model has a dedicated notebook under `results/end-to-end_quantitative/{snort,yara}/`:

```bash
# Run a Snort experiment for a specific model (legacy CLI runner)
python -m script.run_experiment.snort.run_C2 --model foundation_sec_8b --limit 50

# Or open the per-model notebook
jupyter notebook results/end-to-end_quantitative/snort/qwen3_32b.ipynb
```

**Experiment modes:**
- **`single_shot`** — one LLM call, no validator feedback
- **`chain_validator`** — iterative refinement with cumulative conversation history (up to 15 retries)

**Thinking-toggle models** are evaluated twice: `thinking_on` and `thinking_off`.

### 3. Rule Parser for Cybersec LLMs

Cybersec-finetuned models (Foundation-Sec, Lily, SecGPT, etc.) output prose around their rules. A separate **Qwen3-32B vLLM** instance acts as a deterministic rule extractor:

```python
from src.pipeline.parser_vllm import VllmRuleParser

parser = VllmRuleParser()
result = parser.parse_snort(noisy_llm_output)
print(result.rule)  # Clean rule body
```

Test the parser:
```bash
python -m script.run_experiment.test_vllm_parser
```

---

## Evaluation Pipeline

### Three-Stage Validation

The `ValidatorBundle` runs validators in sequence with optional short-circuit:

| Stage | What it checks | Pass condition |
|-------|---------------|----------------|
| **Syntactic** | Snort grammar / YARA compilation | Rule parses without errors |
| **Semantic** | Cosine similarity between generated rule and input CTI under the fine-tuned bi-encoder | Score ≥ F1-optimal threshold (Snort: 0.7112, YARA: 0.7107) |
| **Performance** | Rule specificity, coverage, false-positive risk | Composite score ≤ 20 |

### CTI-Rule Bi-Encoder

The semantic validator uses a **fine-tuned `all-mpnet-base-v2`** bi-encoder:
- Architecture: CLS-token extraction + L2 normalization
- Training: Contrastive learning on (CTI, rule) pairs with hard-negative decoys
- Selection: F1-ceiling ranking across 3 backbones × 5 training runs → `bi/all-mpnet-base-v2 RUN=4`
- Checkpoints: `script/fine_tuning/bi-encoder/{snort,yara}/all-mpnet-base-v2/r4_best.pt`

### Downstream Scoring

After end-to-end generation, two scoring pipelines run offline:

1. **LLM_cti-rule** (`results/LLM_cti-rule/`) — Generated rule vs. input CTI similarity (deployment-realistic)
2. **LLM_Rule_GtRule** (`results/LLM_Rule_GtRule/`) — Generated rule vs. held-out ground-truth rule (quality benchmark)

Both use RAGAS cosine similarity, BERTScore F1, and the FALCON bi-encoder sigmoid score.

### Cross-Model Analysis

The unified analysis notebook at [`results/mode_model_evaluation/mode_model_analysis.ipynb`](results/mode_model_evaluation/mode_model_analysis.ipynb) produces:

- Pass-rate comparisons (all-3-validator, syntax-only, generation coverage)
- Chain-validator rescue analysis (how many samples chain "saves" vs. single-shot)
- Thinking-toggle effect analysis
- Per-model quality heatmaps (Snort × YARA × scoring metric)
- Composite rankings and LaTeX tables

---

## Results

Key findings from the 22-model evaluation:

| Metric | Chain vs. Single-Shot Δ | Thinking On vs. Off Δ |
|--------|:----------------------:|:---------------------:|
| All-3-validator pass rate | **+13.0 pp** (+18.0%) | −0.05 pp (−0.06%) |
| Syntax pass rate | **+12.7 pp** (+17.2%) | +0.58 pp (+0.70%) |
| Generation coverage | +0.22 pp (+0.22%) | −0.94 pp (−0.94%) |
| CTI-Rule similarity | −0.04 pp (−0.05%) | −0.08 pp (−0.12%) |

**Chain-validator refinement consistently improves syntactic correctness and overall pass rates across all models and rule types. Thinking-mode toggling shows minimal aggregate effect.**

### Appendix Figures

#### Validator Pass Rates

![Validator Pass Rates](appendix/pass_rates.png)

#### Chain-Validator vs. Single-Shot

![Chain vs Single-Shot](appendix/chain_vs_single.png)

#### Chain vs. Single-Shot — Per Model

![Chain vs Single-Shot Per Model](appendix/chain_vs_single_per_model.png)

#### Chain-Validator Rescue Analysis

![Chain Rescue](appendix/chain_rescue.png)

#### Chain Rescue — Dumbbell Plot

![Chain Rescue Dumbbell](appendix/chain_rescue_dumbbell.png)

#### Thinking-Toggle Effect

![Thinking Effect](appendix/thinking_effect.png)

#### Composite Quality Heatmap

![Composite Heatmap](appendix/composite_heatmap.png)

#### Validator Failure Breakdown

![Validator Failures](appendix/validator_failures.png)

#### CTI-Rule Quality — FALCON Bi-Encoder Score

![CTI-Rule FALCON Score](appendix/quality_cti_rule_falcon_sigmoid_mean.png)

#### CTI-Rule Quality — BERTScore F1

![CTI-Rule BERTScore F1](appendix/quality_cti_rule_bert_f1_mean.png)

#### CTI-Rule Quality — RAGAS Cosine Similarity

![CTI-Rule RAGAS Cosine](appendix/quality_cti_rule_ragas_cos_mean.png)

#### Rule vs. Ground-Truth — FALCON Bi-Encoder Score

![Rule-GT FALCON Score](appendix/quality_rule_gtrule_falcon_sigmoid_mean.png)

#### Rule vs. Ground-Truth — BERTScore F1

![Rule-GT BERTScore F1](appendix/quality_rule_gtrule_bert_f1_mean.png)

#### Rule vs. Ground-Truth — RAGAS Cosine Similarity

![Rule-GT RAGAS Cosine](appendix/quality_rule_gtrule_ragas_cos_mean.png)

#### Generation Coverage — Snort

![Generation Coverage Snort](appendix/gen_coverage_snort.png)

#### Generation Coverage — YARA

![Generation Coverage YARA](appendix/gen_coverage_yara.png)

---

## Citation

If you use this dataset or codebase, please cite our paper:

```bibtex
@article{mitra2025falcon,
  title={FALCON: Transforming Cyber Threat Intelligence into Deployable IDS Rules with Self-Reflection},
  author={Mitra, Shaswata and Neupane, Subash and Duclos, Martin and Mittal, Sudip and Piplai, Aritran and Rahman, Md Rayhanur and Zieglar, Edward and Rahimi, Shahram},
  journal={arXiv preprint arXiv:2508.18684},
  year={2025}
}
```

Paper: https://arxiv.org/abs/2508.18684

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/) license.
