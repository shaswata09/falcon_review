"""C2 — one-shot Snort rule generation evaluation on the FALCON dataset.

Given:
  • a **cybersecurity-finetuned** LLM currently served via vLLM at the
    OpenAI-compatible chat endpoint (start it from the dashboard's Models
    page, or with
    `python -m vllm.entrypoints.openai.api_server --model <weights> --port <p>`),
  • the FALCON internal Snort `(cti, rule)` eval pickle under
    `data/evaluation/cti-rule/snort/cti_snort_eval_data.pkl`,

produce one generated rule per CTI using a one-shot prompt, run the Snort
syntactic validator on each output, and write a result pickle plus a
summary.json under `results/end_to_end/...`.

Usage:

    python -m script.run_experiment.snort.run_C2 --model foundation_sec_8b --limit 50
    python -m script.run_experiment.snort.run_C2 --model zysec_7b --limit 200
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.validator.syntactic.snort.snortparser import snort_syntax_checker  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_ROOT = REPO_ROOT / "results" / "end_to_end"

DEFAULT_VLLM_PORT_RANGE = range(8100, 8200)

# A short canonical example pair used for the one-shot prompt. Picked so the
# model sees both a representative CTI passage and a representative Snort rule.
ONE_SHOT_CTI = (
    "Pawn Storm (APT28) leveraged CVE-2023-23397, a Microsoft Outlook elevation "
    "of privilege vulnerability, in spear-phishing emails. The exploit triggers "
    "when Outlook processes a specially crafted appointment that points to an "
    "attacker-controlled SMB resource, leaking NTLM credentials over the network."
)
ONE_SHOT_RULE = (
    'alert smtp any any -> [$HOME_NET,$SMTP_SERVERS] any '
    '(msg:"ET EXPLOIT Microsoft Outlook Elevation of Privilege (CVE-2023-23397)"; '
    'content:"AElQTS5UYXNr"; fast_pattern; reference:cve,2023-23397; '
    'classtype:attempted-admin; sid:9000001; rev:1;)'
)

SYSTEM_PROMPT = (
    "You are an expert intrusion-detection engineer. Given a Cyber Threat "
    "Intelligence (CTI) description, produce ONE valid Snort 3 rule that "
    "would detect the activity described. Output ONLY the rule on a single "
    "line, with no commentary, no markdown fences."
)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_records() -> list[dict]:
    """Return the FALCON internal Snort `(cti, rule)` eval records."""
    falcon_pkl = REPO_ROOT / "data" / "evaluation" / "cti-rule" / "snort" / "cti_snort_eval_data.pkl"
    if not falcon_pkl.exists():
        raise FileNotFoundError(
            f"FALCON internal eval pickle missing: {falcon_pkl}"
        )
    with falcon_pkl.open("rb") as f:
        data = pickle.load(f)
    # FALCON internal shape may be a dict of {cti: rule(s)}; normalize to record list.
    if isinstance(data, dict):
        return [
            {
                "cti": k,
                "rule": v if isinstance(v, str) else (v[0] if v else ""),
                "src_cti_id": "falcon",
                "src_rule_id": "falcon",
            }
            for k, v in data.items()
        ]
    return data


def filter_records(records: list[dict], *, limit: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    if limit > 0 and len(records) > limit:
        out = list(records)
        rng.shuffle(out)
        return out[:limit]
    return records


# ---------------------------------------------------------------------------
# vLLM endpoint discovery
# ---------------------------------------------------------------------------

def _try_port(port: int, model_id: str) -> str | None:
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, ValueError, OSError):
        return None
    for m in data.get("data", []):
        if m.get("id") == model_id:
            return f"http://127.0.0.1:{port}/v1"
    return None


def discover_vllm_base(model_id: str, base_url: str | None) -> str:
    if base_url:
        return base_url.rstrip("/")
    for port in DEFAULT_VLLM_PORT_RANGE:
        found = _try_port(port, model_id)
        if found:
            return found
    raise RuntimeError(
        f"no vLLM server found serving '{model_id}' on ports "
        f"{DEFAULT_VLLM_PORT_RANGE.start}..{DEFAULT_VLLM_PORT_RANGE.stop - 1}. "
        "Start it from the dashboard's Models page or via "
        "`python -m vllm.entrypoints.openai.api_server --model <weights> --port <p>`."
    )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def generate(
    base_url: str,
    model_id: str,
    cti: str,
    *,
    max_tokens: int = 512,
    temperature: float = 0.2,
    timeout: int = 120,
) -> str:
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"CTI:\n{ONE_SHOT_CTI}\n\nRule:\n{ONE_SHOT_RULE}"},
            {"role": "user", "content": f"CTI:\n{cti}\n\nRule:"},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return body["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="cybersec LLM id (must match --served-model-name on the vLLM server)")
    parser.add_argument("--dataset", default="falcon", help="dataset id (FALCON-only; kept for UI compatibility)")
    parser.add_argument("--base-url", default=None, help="override vLLM base URL")
    parser.add_argument("--limit", type=int, default=50, help="cap sample count (0 = all)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    print(json.dumps({"phase": "load_dataset", "dataset": args.dataset}))
    records = load_records()
    records = filter_records(records, limit=args.limit, seed=args.seed)
    print(json.dumps({"phase": "loaded", "n_records": len(records)}))

    base_url = discover_vllm_base(args.model, args.base_url)
    print(json.dumps({"phase": "vllm_ready", "base_url": base_url, "model": args.model}))

    out_records: list[dict] = []
    failures = 0
    started = time.time()
    for i, rec in enumerate(records):
        cti = rec.get("cti", "")
        gt_rule = rec.get("rule", "")
        try:
            generated = generate(
                base_url, args.model, cti,
                max_tokens=args.max_tokens, temperature=args.temperature,
            )
        except Exception as e:  # noqa: BLE001
            failures += 1
            generated = ""
            err = str(e)
        else:
            err = None

        syntactic = snort_syntax_checker(generated) if generated else {"status": False, "error_comment": "(empty generation)"}

        out_records.append({
            "index": i,
            "cti": cti,
            "gt_rule": gt_rule,
            "generated_rule": generated,
            "syntactic_status": bool(syntactic["status"]),
            "syntactic_error": syntactic.get("error_comment"),
            "src_cti_id": rec.get("src_cti_id"),
            "src_rule_id": rec.get("src_rule_id"),
            "generation_error": err,
        })
        if (i + 1) % 5 == 0 or i + 1 == len(records):
            print(json.dumps({
                "phase": "progress",
                "done": i + 1,
                "of": len(records),
                "syntactic_passed_so_far": sum(1 for r in out_records if r["syntactic_status"]),
                "elapsed_sec": round(time.time() - started, 1),
            }))

    pass_count = sum(1 for r in out_records if r["syntactic_status"])

    out_dir = RESULTS_ROOT / "C2" / "snort" / args.model / "falcon"
    out_dir.mkdir(parents=True, exist_ok=True)

    report_pkl = out_dir / "report.pkl"
    with report_pkl.open("wb") as f:
        pickle.dump(out_records, f)

    summary = {
        "experiment": "C2",
        "rule_type": "snort",
        "model": args.model,
        "dataset": "falcon",
        "n_attempted": len(out_records),
        "syntactic_pass": pass_count,
        "syntactic_pass_rate": round(pass_count / max(1, len(out_records)), 4),
        "generation_failures": failures,
        "elapsed_sec": round(time.time() - started, 2),
        "model_base_url": base_url,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps({"phase": "done", **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
