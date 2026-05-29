"""Three run-mode runners for the FALCON LLM rule-generation experiment.

- `run_single_shot`     -- one LLM call, no validation feedback.
- `run_chain_validator` -- non-agentic CoT: harness runs all three validators
                           sequentially each iteration; cumulative feedback is
                           appended to the LLM prompt for the next round.
- `run_agentic`         -- LLM decides which validator to call via the OpenAI
                           tools API; harness only dispatches tool calls. Only
                           applies to models with `tool_calling: true` in the
                           registry.

After the loop, every runner calls `validators.all(final_rule, gt_rule)` to
attach a uniform `final_validation` block to its output. Reports are returned
as dicts with stable keys so the LLM_cti-rule / LLM_Rule_GtRule downstream
notebooks can consume them without per-mode special-casing.
"""
import json
import re

from . import vllm_client


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = {
    "snort": (
        "You are an expert intrusion-detection engineer. Given a Cyber Threat "
        "Intelligence (CTI) description, produce ONE valid Snort 3 rule that "
        "would detect the activity described. Output ONLY the rule on a single "
        "line, with no commentary, no markdown fences."
    ),
    "yara": (
        "You are an expert malware-analysis engineer. Given a Cyber Threat "
        "Intelligence (CTI) description, produce ONE valid YARA rule that "
        "would detect the activity or artifacts described. Output ONLY the "
        "rule (rule keyword through closing brace), with no commentary, no "
        "markdown fences."
    ),
}

# One-shot example pair -- kept identical to run_C2.py for SNORT so single_shot
# is bit-comparable to the legacy baseline.
ONE_SHOT = {
    "snort": {
        "cti": (
            "Pawn Storm (APT28) leveraged CVE-2023-23397, a Microsoft Outlook "
            "elevation of privilege vulnerability, in spear-phishing emails. "
            "The exploit triggers when Outlook processes a specially crafted "
            "appointment that points to an attacker-controlled SMB resource, "
            "leaking NTLM credentials over the network."
        ),
        "rule": (
            'alert smtp any any -> [$HOME_NET,$SMTP_SERVERS] any '
            '(msg:"ET EXPLOIT Microsoft Outlook Elevation of Privilege (CVE-2023-23397)"; '
            'content:"AElQTS5UYXNr"; fast_pattern; reference:cve,2023-23397; '
            'classtype:attempted-admin; sid:9000001; rev:1;)'
        ),
    },
    "yara": {
        "cti": (
            "Mirai botnet variant samples drop an ELF payload that prints the "
            "string 'getting busy here' on launch and embeds the hardcoded "
            "C2 domain 'cnc.mirai-evolution.io' in the .rodata section."
        ),
        "rule": (
            'rule MIRAI_Variant_Evolution {\n'
            '    meta:\n'
            '        description = "Mirai variant with hardcoded C2"\n'
            '    strings:\n'
            '        $s1 = "getting busy here"\n'
            '        $s2 = "cnc.mirai-evolution.io"\n'
            '    condition:\n'
            '        uint32(0) == 0x464c457f and any of them\n'
            '}'
        ),
    },
}

MAX_TOKENS    = 768
TEMPERATURE   = 0.2
TIMEOUT_S     = 180


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _system(entry: dict, family: str, thinking_on: bool | None) -> str:
    """System prompt with optional Nemotron-style 'detailed thinking on/off' prefix."""
    prefix = vllm_client.system_prompt_thinking_prefix(entry, thinking_on)
    return prefix + SYSTEM_PROMPT[family]


def _user_one_shot(family: str, cti: str) -> list[dict]:
    """One-shot example pair + the actual CTI request."""
    ex = ONE_SHOT[family]
    return [
        {"role": "user", "content": f"CTI:\n{ex['cti']}\n\nRule:\n{ex['rule']}"},
        {"role": "user", "content": f"CTI:\n{cti}\n\nRule:"},
    ]


def _extract_rule(text: str, family: str) -> str:
    """Strip markdown fences / surrounding chatter from an LLM completion."""
    if not text:
        return ""
    s = text.strip()
    # Trim Markdown fences if present.
    if s.startswith("```"):
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    if family == "yara":
        # YARA rules are multi-line and start with `rule <name> {`.
        m = re.search(r"(rule\s+\w+\s*\{[\s\S]*?\n\})", s)
        if m:
            return m.group(1).strip()
    else:
        # SNORT: take the first line that starts with an action verb.
        for line in s.splitlines():
            line = line.strip()
            if line and line.split()[0].lower() in {"alert", "log", "pass", "drop", "reject", "sdrop"}:
                return line
    return s


def _chat(client, served_name: str, entry: dict, *, messages: list[dict],
          thinking_on: bool | None, tools: list[dict] | None = None,
          tool_choice: str | dict | None = None,
          max_tokens: int = MAX_TOKENS) -> dict:
    """Single OpenAI chat-completion call with the right extra_body for thinking
    toggle. Returns the raw `choices[0].message` as a dict."""
    kwargs = {
        "model": served_name,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "timeout": TIMEOUT_S,
    }
    extra_body = vllm_client.build_extra_body(entry, thinking_on)
    if extra_body:
        kwargs["extra_body"] = extra_body
    if tools:
        kwargs["tools"] = tools
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

    try:
        completion = client.chat.completions.create(**kwargs)
    except Exception as e:
        # Re-raise the most common server-misconfiguration errors with a clearer
        # pointer at the fix, so the dry-run sample tells the user what to do
        # instead of dumping a 400 trace through 6 layers of openai-sdk.
        emsg = str(e)
        if "auto" in emsg and "tool" in emsg and "enable-auto-tool-choice" in emsg:
            raise RuntimeError(
                f"vLLM server for {served_name!r} was started without "
                f"--enable-auto-tool-choice / --tool-call-parser. Fix one of:\n"
                f"  (a) restart it via `./start_vllm.sh {entry['nickname']}` "
                f"(registry entry now carries the right flags), OR\n"
                f"  (b) set `tool_calling: false` for {entry['nickname']!r} in "
                f"script/run_experiment/llm_registry.json to skip agentic mode."
            ) from e
        if "reasoning" in emsg.lower() and ("not supported" in emsg.lower() or "enable-reasoning" in emsg):
            raise RuntimeError(
                f"vLLM server for {served_name!r} was started without "
                f"--enable-reasoning / --reasoning-parser. Restart via "
                f"`./start_vllm.sh {entry['nickname']}` (or pass `thinking_on=None` "
                f"to the runner to skip the thinking toggle)."
            ) from e
        raise
    msg = completion.choices[0].message
    # Normalise to a dict so we can append to messages list and pickle it.
    out = {"role": msg.role, "content": msg.content or ""}
    if getattr(msg, "tool_calls", None):
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return out


# ---------------------------------------------------------------------------
# Mode 1: single-shot
# ---------------------------------------------------------------------------

def run_single_shot(client, served_name: str, entry: dict, family: str,
                    cti: str, gt_rule: str, validators, *,
                    thinking_on: bool | None) -> dict:
    """One LLM call, no validation feedback. Final-pass validators attached."""
    messages = [{"role": "system", "content": _system(entry, family, thinking_on)}] \
               + _user_one_shot(family, cti)
    msg = _chat(client, served_name, entry, messages=messages, thinking_on=thinking_on)
    generated = _extract_rule(msg.get("content", ""), family)
    return {
        "mode":         "single_shot",
        "cti":          cti,
        "gt_rule":      gt_rule,
        "generated_rule": generated,
        "raw_response": msg.get("content", ""),
        "iterations":   1,
        "final_validation": validators.all(generated, gt_rule),
        "thinking_on":  thinking_on,
    }


# ---------------------------------------------------------------------------
# Mode 2: chain-validator (non-agentic CoT)
# ---------------------------------------------------------------------------

_FEEDBACK_TEMPLATE = (
    "The previous rule you proposed failed one or more validation checks. "
    "Review the structured feedback below and produce a corrected {family} rule. "
    "Output ONLY the corrected rule, no commentary.\n\n"
    "Previous rule:\n{prev}\n\n"
    "Syntactic check:\n{syn}\n\n"
    "Semantic check (vs. ground-truth intent):\n{sem}\n\n"
    "Performance check:\n{perf}\n\n"
    "Corrected rule:"
)


def _format_feedback(family: str, prev: str, val: dict) -> str:
    return _FEEDBACK_TEMPLATE.format(
        family=family.upper(),
        prev=prev,
        syn=json.dumps(val["syntax"], default=str)[:1200],
        sem=json.dumps({"status": val["semantic"].get("status"),
                        "scores": val["semantic"].get("scores")}, default=str)[:600],
        perf=json.dumps({"score": val["performance"].get("score"),
                         "issues": val["performance"].get("issues")}, default=str)[:1200],
    )


def run_chain_validator(client, served_name: str, entry: dict, family: str,
                        cti: str, gt_rule: str, validators, *,
                        thinking_on: bool | None, max_retries: int = 15) -> dict:
    """Sequential syntactic -> semantic -> performance run each iteration;
    cumulative feedback in the prompt for the next round.

    Returns the trajectory (one entry per iteration) + final rule + final-pass
    validators. `converged=True` means the final iteration's validators all
    passed before the retry limit."""
    base_messages = [{"role": "system", "content": _system(entry, family, thinking_on)}] \
                    + _user_one_shot(family, cti)

    trajectory = []
    generated = ""
    val = None

    for t in range(max_retries):
        if t == 0:
            messages = list(base_messages)
        else:
            messages = list(base_messages) + [
                {"role": "user", "content": _format_feedback(family, generated, val)}
            ]
        msg = _chat(client, served_name, entry, messages=messages, thinking_on=thinking_on)
        generated = _extract_rule(msg.get("content", ""), family)
        val = validators.all(generated, gt_rule)
        trajectory.append({
            "iteration":  t,
            "generated_rule": generated,
            "validation": val,
        })
        if val["all_passed"]:
            break

    return {
        "mode":             "chain_validator",
        "cti":              cti,
        "gt_rule":          gt_rule,
        "generated_rule":   generated,
        "iterations":       len(trajectory),
        "converged":        bool(val and val["all_passed"]),
        "trajectory":       trajectory,
        "final_validation": validators.all(generated, gt_rule),
        "thinking_on":      thinking_on,
    }


# ---------------------------------------------------------------------------
# Mode 3: agentic (LLM picks which validator to call)
# ---------------------------------------------------------------------------

def _build_tools(family: str) -> list[dict]:
    fam = family.upper()
    return [
        {
            "type": "function",
            "function": {
                "name": "validate_syntactic",
                "description": f"Run the {fam} syntactic parser on a candidate rule and return its parse status and any error message.",
                "parameters": {
                    "type": "object",
                    "properties": {"rule": {"type": "string", "description": f"Candidate {fam} rule."}},
                    "required": ["rule"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "validate_semantic",
                "description": (
                    f"Compute a cosine similarity between the candidate {fam} rule and the ground-truth rule "
                    "under the FALCON fine-tuned CTI-Rule encoder; return the score and a pass/fail status "
                    "against the 0.9 threshold."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"rule": {"type": "string", "description": f"Candidate {fam} rule."}},
                    "required": ["rule"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "validate_performance",
                "description": (
                    f"Run the {fam} performance evaluator on a candidate rule and return a score (lower is better), "
                    "risk level, and list of issues."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"rule": {"type": "string", "description": f"Candidate {fam} rule."}},
                    "required": ["rule"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_final_rule",
                "description": (
                    f"Submit the final {fam} rule for evaluation. Call this exactly once when you are "
                    "confident the rule passes all validators."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"rule": {"type": "string", "description": f"Final {fam} rule to submit."}},
                    "required": ["rule"],
                },
            },
        },
    ]


def _dispatch_tool(name: str, args: dict, gt_rule: str, validators) -> dict:
    rule = args.get("rule", "")
    if name == "validate_syntactic":
        return validators.syntactic(rule)
    if name == "validate_semantic":
        return validators.semantic(rule, gt_rule)
    if name == "validate_performance":
        return validators.performance(rule)
    if name == "submit_final_rule":
        return {"submitted": True, "rule": rule}
    return {"error": f"unknown tool: {name}"}


_AGENTIC_USER_TEMPLATE = (
    "CTI:\n{cti}\n\n"
    "Produce a single valid {fam} rule that detects the activity described. "
    "You may freely call the validation tools to iterate. When you are confident, "
    "call `submit_final_rule` with your final rule. Stop calling tools after submitting."
)


def run_agentic(client, served_name: str, entry: dict, family: str,
                cti: str, gt_rule: str, validators, *,
                thinking_on: bool | None, max_iterations: int = 15) -> dict:
    """LLM-driven tool-calling loop. The LLM picks which validator to call; the
    harness only dispatches and returns results. Terminates when the LLM calls
    `submit_final_rule` or the iteration cap is hit."""
    tools = _build_tools(family)
    messages = [
        {"role": "system", "content": _system(entry, family, thinking_on)},
        {"role": "user",   "content": _AGENTIC_USER_TEMPLATE.format(cti=cti, fam=family.upper())},
    ]
    tool_log = []
    final_rule = ""
    submitted = False

    for it in range(max_iterations):
        msg = _chat(client, served_name, entry, messages=messages,
                    thinking_on=thinking_on, tools=tools, tool_choice="auto",
                    max_tokens=1024)
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})

        tcs = msg.get("tool_calls") or []
        if not tcs:
            # No tool call -- treat the response text as the final rule fallback.
            final_rule = _extract_rule(msg.get("content", ""), family)
            break

        for tc in tcs:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            result = _dispatch_tool(name, args, gt_rule, validators)
            tool_log.append({"iteration": it, "tool": name, "args": args, "result": result})
            messages.append({
                "role":         "tool",
                "tool_call_id": tc["id"],
                "content":      json.dumps(result, default=str)[:4000],
            })
            if name == "submit_final_rule" and isinstance(args.get("rule"), str):
                final_rule = args["rule"]
                submitted  = True

        if submitted:
            break

    if not final_rule:
        # Fallback: extract from the last assistant text in the trajectory.
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                final_rule = _extract_rule(m["content"], family)
                if final_rule:
                    break

    return {
        "mode":             "agentic",
        "cti":              cti,
        "gt_rule":          gt_rule,
        "generated_rule":   final_rule,
        "iterations":       it + 1,
        "submitted":        submitted,
        "tool_calls":       tool_log,
        "final_validation": validators.all(final_rule, gt_rule),
        "thinking_on":      thinking_on,
    }
