"""Standalone end-to-end test for the Qwen3-32B rule-extractor vLLM.

Runs five categories of realistic noisy cybersec-LLM-style output through
the parser at http://10.116.34.125:8002/v1, then feeds each extracted rule
into the actual syntactic validator. Reports per-case pass/fail + a final
summary.

Run:
    python -m script.run_experiment.test_vllm_parser

Override the endpoint via env:
    FALCON_PARSER_BASE_URL=http://X.Y.Z.W:8002/v1 \\
    FALCON_PARSER_MODEL=/path/to/parser/model \\
        python -m script.run_experiment.test_vllm_parser
"""

from __future__ import annotations

import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.pipeline.parser_vllm import VllmRuleParser
from src.validator.syntactic.snort.snortparser import snort_syntax_checker
from src.validator.syntactic.yara.yaraparser import yara_syntax_checker


# ---------------------------------------------------------------------------
# Test corpus — six Snort + four YARA noisy outputs covering the failure
# modes we expect from the cybersec LLM set.
# ---------------------------------------------------------------------------

SNORT_CASES: list[dict] = [
    {
        "name": "markdown_fence_with_preamble",
        "rule_should_be_valid": True,
        "noisy": """Sure! Here's a Snort rule that detects HTTP-based Trojan beaconing with a known user-agent:

```snort
alert http $HOME_NET any -> $EXTERNAL_NET any (msg:"ET MALWARE Test Trojan Beacon"; flow:established,to_server; http.user_agent; content:"BadBot/1.0"; sid:9000001; rev:1; classtype:trojan-activity;)
```

This rule watches the internal network for any outbound HTTP request whose User-Agent header equals "BadBot/1.0", which is characteristic of the Test Trojan family. The classtype is set to trojan-activity so the alert is routed appropriately.""",
    },
    {
        "name": "inline_prose_no_fence",
        "rule_should_be_valid": True,
        "noisy": """To detect this threat the following Snort rule can be used: alert tcp $HOME_NET any -> $EXTERNAL_NET 4444 (msg:"ET HUNTING Suspicious outbound TCP/4444"; flow:established,to_server; threshold:type limit, count 1, seconds 60, track by_src; sid:9000002; rev:1; classtype:misc-activity;) The rule monitors outbound TCP connections to port 4444 and throttles alerts to one per minute per source.""",
    },
    {
        "name": "chain_of_thought_then_rule",
        "rule_should_be_valid": True,
        "noisy": """<think>
The CTI describes a SQL injection attempt on /login.php where the attacker is using a UNION SELECT payload. To detect this I need an HTTP rule that inspects http.uri and looks for both the endpoint and the SQL injection signature.
</think>

The CTI describes a SQL injection on the /login.php endpoint. I propose:

alert http $EXTERNAL_NET any -> $HTTP_SERVERS any (msg:"ET WEB_SPECIFIC_APPS SQL Injection on /login.php"; flow:established,to_server; http.uri; content:"/login.php?"; nocase; content:"UNION"; nocase; content:"SELECT"; nocase; sid:9000003; rev:1; classtype:web-application-attack;)

This inspects HTTP request URIs for SQL injection patterns targeting the login endpoint.""",
    },
    {
        "name": "multiple_rules_pick_first",
        "rule_should_be_valid": True,
        "noisy": """Two candidate rules:

alert http $HOME_NET any -> $EXTERNAL_NET any (msg:"ET MALWARE FirstCandidate"; flow:established,to_server; http.host; content:".evil.tld"; nocase; sid:9000004; rev:1; classtype:trojan-activity;)

alert dns $HOME_NET any -> any any (msg:"ET MALWARE SecondCandidate DNS"; dns.query; content:".evil.tld"; nocase; sid:9000005; rev:1; classtype:trojan-activity;)

The first one is more reliable.""",
    },
    {
        "name": "no_rule_present",
        "rule_should_be_valid": False,
        "noisy": """I'm not sure how to detect this with Snort. The CTI mostly describes manual operator behaviour rather than a network-level signal. A YARA rule on the dropped binary might be more appropriate.""",
    },
    {
        "name": "rule_then_long_postamble",
        "rule_should_be_valid": True,
        "noisy": """alert tls $EXTERNAL_NET any -> $HOME_NET 443 (msg:"ET POLICY Self-signed TLS certificate"; flow:established,to_client; tls.cert_issuer; content:!"VeriSign"; tls.cert_subject; content:!"DigiCert"; sid:9000006; rev:1; classtype:policy-violation;)

The rule above flags TLS responses whose certificate isn't issued by VeriSign or DigiCert — a coarse proxy for self-signed certs. False positive rates will vary; tune the issuer list to your environment. Consider also adding tls.cert_serial in a follow-up signature for known-bad serials.""",
    },
]

YARA_CASES: list[dict] = [
    {
        "name": "markdown_fence_with_preamble",
        "rule_should_be_valid": True,
        "noisy": """Here's a YARA rule for the described malware family:

```yara
rule TestMalware {
    meta:
        description = "Detects Test malware family"
        author = "FALCON eval"
    strings:
        $s1 = "TestPayload"
        $s2 = { 4d 5a 90 00 }
    condition:
        $s1 and $s2
}
```

It matches files that contain the TestPayload string AND the MZ DOS header.""",
    },
    {
        "name": "with_import_statement",
        "rule_should_be_valid": True,
        "noisy": """import "pe"

rule Equation_Backdoor {
    meta:
        description = "EquationDrug-style backdoor"
        author = "FALCON eval"
    strings:
        $s1 = "Fragment pickup: SmbNtReadX failed"
        $s2 = "EquationLeak" wide ascii
    condition:
        uint16(0) == 0x5a4d and filesize < 700KB and 1 of them
}

This uses the `pe` module for the magic-bytes check.""",
    },
    {
        "name": "chain_of_thought_then_rule",
        "rule_should_be_valid": True,
        "noisy": """The CTI mentions Sofacy / APT28 sample with the path \\AppData\\Local\\Temp\\.

I'll generate:

rule APT28_Sofacy_Bundestag {
    meta:
        description = "Detects Sofacy implant — Bundestag campaign"
        author = "FALCON eval"
    strings:
        $s1 = "Sofacy_Bundestag"
        $s2 = "X-Agent" ascii wide
        $s3 = { 50 4b 03 04 }
    condition:
        2 of them
}""",
    },
    {
        "name": "no_rule_present",
        "rule_should_be_valid": False,
        "noisy": """The CTI is a sales brochure about a security-awareness training programme. There are no indicators (no hashes, no strings, no behaviours) that can be reduced to a YARA rule.""",
    },
]


def _line(c: str = "=", n: int = 78) -> str:
    return c * n


def _run_snort_cases(parser: VllmRuleParser) -> list[dict]:
    print()
    print(_line("="))
    print("SNORT  —  parser → snort_syntax_checker")
    print(_line("="))
    results: list[dict] = []
    for case in SNORT_CASES:
        print()
        print(f"--- case: {case['name']} ---")
        print(f"  input (first 180 chars): {case['noisy'][:180]!r}")
        try:
            pr = parser.parse_snort(case["noisy"])
        except Exception as e:  # noqa: BLE001
            print(f"  PARSER CRASHED: {e!r}")
            traceback.print_exc()
            results.append({"case": case["name"], "parser_ok": False, "error": str(e)})
            continue

        validator = snort_syntax_checker(pr.rule) if pr.rule else {"status": False, "error_comment": "empty"}
        ok_overall = (
            pr.ok == case["rule_should_be_valid"]
            and (not case["rule_should_be_valid"] or validator["status"])
        )
        print(f"  parser_ok={pr.ok}  latency_ms={pr.latency_ms:.0f}")
        print(f"  extracted_rule (first 240 chars): {pr.rule[:240]!r}")
        print(f"  validator_status={validator['status']}  error={validator.get('error_comment')!r}")
        print(f"  OVERALL: {'PASS' if ok_overall else 'FAIL'}")
        results.append({
            "case": case["name"],
            "parser_ok": pr.ok,
            "extracted_rule": pr.rule,
            "syntactic_status": bool(validator["status"]),
            "syntactic_error": validator.get("error_comment"),
            "latency_ms": pr.latency_ms,
            "overall_ok": ok_overall,
        })
    return results


def _run_yara_cases(parser: VllmRuleParser) -> list[dict]:
    print()
    print(_line("="))
    print("YARA  —  parser → yara_syntax_checker")
    print(_line("="))
    results: list[dict] = []
    for case in YARA_CASES:
        print()
        print(f"--- case: {case['name']} ---")
        print(f"  input (first 180 chars): {case['noisy'][:180]!r}")
        try:
            pr = parser.parse_yara(case["noisy"])
        except Exception as e:  # noqa: BLE001
            print(f"  PARSER CRASHED: {e!r}")
            traceback.print_exc()
            results.append({"case": case["name"], "parser_ok": False, "error": str(e)})
            continue

        validator = yara_syntax_checker(pr.rule) if pr.rule else {"status": False, "error_comment": "empty"}
        ok_overall = (
            pr.ok == case["rule_should_be_valid"]
            and (not case["rule_should_be_valid"] or validator["status"])
        )
        print(f"  parser_ok={pr.ok}  latency_ms={pr.latency_ms:.0f}")
        print(f"  extracted_rule (first 240 chars): {pr.rule[:240]!r}")
        print(f"  validator_status={validator['status']}  error={validator.get('error_comment')!r}")
        print(f"  OVERALL: {'PASS' if ok_overall else 'FAIL'}")
        results.append({
            "case": case["name"],
            "parser_ok": pr.ok,
            "extracted_rule": pr.rule,
            "syntactic_status": bool(validator["status"]),
            "syntactic_error": validator.get("error_comment"),
            "latency_ms": pr.latency_ms,
            "overall_ok": ok_overall,
        })
    return results


def main() -> int:
    parser = VllmRuleParser()
    print(_line("="))
    print(f"endpoint : {parser.base_url}")
    print(f"model    : {parser.model}")
    print(_line("="))

    # Reachability check
    try:
        pong = parser.ping()
        print(f"ping reply: {pong[:120]!r}")
    except Exception as e:  # noqa: BLE001
        print(f"PING FAILED: {e!r}")
        print("Is the host reachable from this machine? Aborting.")
        return 2

    snort_results = _run_snort_cases(parser)
    yara_results  = _run_yara_cases(parser)

    print()
    print(_line("="))
    print("SUMMARY")
    print(_line("="))
    s_pass = sum(1 for r in snort_results if r.get("overall_ok"))
    y_pass = sum(1 for r in yara_results  if r.get("overall_ok"))
    print(f"  snort cases : {s_pass} / {len(SNORT_CASES)} overall PASS")
    print(f"  yara  cases : {y_pass} / {len(YARA_CASES)} overall PASS")

    # Persist results as JSON so we can compare across parser revisions.
    out_path = Path(__file__).resolve().parents[2] / "results" / "parser_vllm_test_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "endpoint": parser.base_url,
        "model":    parser.model,
        "snort":    snort_results,
        "yara":     yara_results,
    }, indent=2))
    print(f"\nfull report saved to: {out_path.relative_to(Path(__file__).resolve().parents[2])}")

    # Exit non-zero when any "rule_should_be_valid" case missed.
    return 0 if (s_pass == len(SNORT_CASES) and y_pass == len(YARA_CASES)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
