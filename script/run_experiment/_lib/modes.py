"""Sequential rule-generation pipeline for the FALCON LLM experiment.

- `run_chain_validator`     -- CTI -> model -> rule -> syntax -> semantic ->
                               performance, short-circuit ordering, with the full
                               attempt history accumulated in the prompt and
                               looped until the rule passes all three validators
                               or `max_retries` is hit.
- `single_shot_from_chain`  -- derives the single-shot result from a chain row
                               (round 0 == single-shot, same prompt, no feedback),
                               so single-shot needs no separate LLM pass.
- `run_single_shot`         -- standalone single LLM call (kept for the dry-run
                               smoke test); equivalent to chain round 0.

(Agentic mode was removed: this is a sequential pipeline.)

After the loop, every runner calls `validators.all(final_rule, cti)` to attach a
uniform `final_validation` block to its output -- the semantic step scores the
rule against the input CTI (the deployment-realistic signal; no ground-truth
rule is used during generation or validation). The held-out `gt_rule` is still
stored in each report for the downstream LLM_Rule_GtRule offline scoring, which
is where rule-vs-ground-truth comparison belongs. Reports are returned as dicts
with stable keys so the LLM_cti-rule / LLM_Rule_GtRule downstream notebooks can
consume them without per-mode special-casing.
"""
import json
import os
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

MAX_TOKENS    = int(os.environ.get("FALCON_MAX_TOKENS", "768"))
# Reasoning models (thinking_toggle=true) emit a think-trace before the answer.
# The reasoning parser buffers that trace until its end delimiter, so too small
# a budget runs out mid-think and `content` comes back EMPTY (finish=length).
# Give them headroom: a large cap when thinking is ON, a moderate one when OFF
# (some reasoning models still leak a short trace even with "thinking off").
MAX_TOKENS_REASONING     = int(os.environ.get("FALCON_MAX_TOKENS_REASONING", "4096"))
MAX_TOKENS_REASONING_OFF = int(os.environ.get("FALCON_MAX_TOKENS_REASONING_OFF", "2048"))
TEMPERATURE   = 0.2
TIMEOUT_S     = 180


def _effective_max_tokens(entry: dict, thinking_on: bool | None, requested: int) -> int:
    """Bump the token budget for reasoning models so the think-trace + answer
    both fit. Non-reasoning models keep `requested` unchanged."""
    if not entry.get("thinking_toggle"):
        return requested
    floor = MAX_TOKENS_REASONING if thinking_on else MAX_TOKENS_REASONING_OFF
    return max(requested, floor)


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
    # Strip any <think>...</think> reasoning block that reached the content.
    # Reasoning models whose think tags are plain text (not vocab tokens) can't
    # use a server-side reasoning parser (e.g. Llama-Nemotron-Super/Ultra), so
    # the trace lands inline in `content`; remove it before extracting the rule.
    # No-op when a reasoning parser already split it out.
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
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


def _normalize_messages(messages: list[dict], entry: dict) -> list[dict]:
    """Adapt the message list to a model whose chat template can't take a
    ``system`` role and/or requires strictly alternating user/assistant turns
    (e.g. Mistral-based models like Lily, which raise
    'Conversation roles must alternate user/assistant/...').

    Triggered only when the registry entry sets ``"supports_system": false`` --
    all other models pass through unchanged, preserving the legacy-comparable
    ``[system, user, user]`` structure. The fold keeps content identical: the
    system prompt is prepended to the first user turn and consecutive same-role
    turns are concatenated, so nothing the model sees is lost.
    """
    if entry.get("supports_system", True):
        return messages

    # 1. Fold any system message(s) into the next user turn.
    folded: list[dict] = []
    pending_system = None
    for m in messages:
        if m["role"] == "system":
            pending_system = (pending_system + "\n\n" + m["content"]) if pending_system else m["content"]
            continue
        m2 = dict(m)
        if pending_system and m2["role"] == "user":
            m2["content"] = f"{pending_system}\n\n{m2['content']}"
            pending_system = None
        folded.append(m2)
    if pending_system:  # no user turn to attach to -> make one
        folded.insert(0, {"role": "user", "content": pending_system})

    # 2. Coalesce consecutive same-role turns so roles strictly alternate.
    out: list[dict] = []
    for m in folded:
        if out and out[-1]["role"] == m["role"]:
            out[-1]["content"] = f"{out[-1]['content']}\n\n{m['content']}".strip()
        else:
            out.append(dict(m))
    return out


def _chat(client, served_name: str, entry: dict, *, messages: list[dict],
          thinking_on: bool | None, max_tokens: int = MAX_TOKENS) -> dict:
    """Single OpenAI chat-completion call with the right extra_body for the
    thinking toggle. Returns the raw `choices[0].message` as a dict."""
    messages = _normalize_messages(messages, entry)
    max_tokens = _effective_max_tokens(entry, thinking_on, max_tokens)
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

    try:
        completion = client.chat.completions.create(**kwargs)
    except Exception as e:
        # Re-raise the most common server-misconfiguration error with a clearer
        # pointer at the fix, instead of a 400 trace through 6 layers of openai-sdk.
        emsg = str(e)
        el = emsg.lower()
        # Only the genuine "server has no reasoning parser" case -- NOT the
        # mistral_common "Kwargs ['reasoning_effort'] are not supported" error,
        # which is a tokenizer-kwarg issue fixed in the vLLM mistral renderer.
        if (("reasoning parser" in el or "reasoning_parser" in el or "enable-reasoning" in el)
                and "reasoning_effort" not in el):
            raise RuntimeError(
                f"vLLM server for {served_name!r} was started without "
                f"--enable-reasoning / --reasoning-parser. Restart via "
                f"`./start_vllm.sh {entry['nickname']}` (or pass `thinking_on=None` "
                f"to the runner to skip the thinking toggle)."
            ) from e
        raise
    choice = completion.choices[0]
    msg = choice.message
    # Reasoning models sometimes exhaust the token budget mid-think and return
    # EMPTY content (finish_reason='length' -- the reasoning parser buffers the
    # whole trace and never reaches the answer). Retry once with a doubled budget
    # so the chain loop doesn't get a blank rule that fails syntax every round.
    if (entry.get("thinking_toggle") and choice.finish_reason == "length"
            and not (msg.content or "").strip()):
        kwargs["max_tokens"] = max_tokens * 2
        choice = client.chat.completions.create(**kwargs).choices[0]
        msg = choice.message
    # Normalise to a dict so we can append to the messages list and pickle it.
    return {"role": msg.role, "content": msg.content or ""}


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
        "final_validation": validators.all(generated, cti),
        "thinking_on":  thinking_on,
    }


# ---------------------------------------------------------------------------
# Mode 2: chain-validator (non-agentic CoT)
# ---------------------------------------------------------------------------

def _format_feedback(family: str, val: dict) -> str:
    """Build the validator-feedback user turn for the next chain round.

    The rule itself is the *preceding assistant turn*, so it is not repeated
    here. Only the validators that actually ran are included (the loop uses
    short-circuit validation), so a syntactically-broken rule gets focused
    syntax feedback with no meaningless semantic/performance numbers."""
    parts = [
        f"The {family.upper()} rule you just proposed failed validation at the "
        f"`{val.get('failed_at')}` stage. Review the feedback and output ONLY a "
        f"corrected {family.upper()} rule, no commentary."
    ]
    parts.append("Syntactic check:\n" + json.dumps(val["syntax"], default=str)[:1200])
    if not val["semantic"].get("skipped"):
        parts.append("Semantic check (similarity of the rule to the input CTI; "
                     "higher is better):\n" + json.dumps(
                         {"status": val["semantic"].get("status"),
                          "scores": val["semantic"].get("scores")}, default=str)[:600])
    if not val["performance"].get("skipped"):
        parts.append("Performance check:\n" + json.dumps(
            {"score": val["performance"].get("score"),
             "issues": val["performance"].get("issues")}, default=str)[:1200])
    parts.append("Corrected rule:")
    return "\n\n".join(parts)


def run_chain_validator(client, served_name: str, entry: dict, family: str,
                        cti: str, gt_rule: str, validators, *,
                        thinking_on: bool | None, max_retries: int = 15) -> dict:
    """Sequential CTI -> model -> rule -> syntax -> semantic -> performance loop
    with *cumulative* conversation history.

    Each round the rule is validated with short-circuit ordering (stop at the
    first failing stage). On failure the model's rule (assistant turn) and the
    validator feedback (user turn) are appended, so the prompt grows as

        CTI -> rule_0 -> feedback_0 -> rule_1 -> feedback_1 -> ...

    The loop ends when a rule passes all three validators or `max_retries` is
    hit. Round 0 (system + CTI, no feedback) is identical to single-shot, so
    `single_shot_from_chain` can lift the single-shot result from trajectory[0].
    """
    messages = [{"role": "system", "content": _system(entry, family, thinking_on)}] \
               + _user_one_shot(family, cti)

    trajectory = []
    generated = ""
    val = None

    for t in range(max_retries):
        msg = _chat(client, served_name, entry, messages=messages, thinking_on=thinking_on)
        raw = msg.get("content", "")
        generated = _extract_rule(raw, family)
        val = validators.all(generated, cti, short_circuit=True)
        trajectory.append({
            "iteration":      t,
            "generated_rule": generated,
            "raw_response":   raw,
            "validation":     val,
        })
        if val["all_passed"]:
            break
        # Accumulate: the model's rule becomes an assistant turn, the validator
        # feedback a user turn -- the full attempt history carries into the next
        # round (cumulative, not just the latest feedback).
        messages = messages + [
            {"role": "assistant", "content": generated},
            {"role": "user",      "content": _format_feedback(family, val)},
        ]

    return {
        "mode":             "chain_validator",
        "cti":              cti,
        "gt_rule":          gt_rule,
        "generated_rule":   generated,
        "iterations":       len(trajectory),
        "converged":        bool(val and val["all_passed"]),
        "trajectory":       trajectory,
        "final_validation": validators.all(generated, cti),
        "thinking_on":      thinking_on,
    }


def single_shot_from_chain(chain_row: dict, validators) -> dict:
    """Derive the single-shot result from a chain-validator report row.

    Round 0 of the chain (system + CTI, before any validator feedback) is exactly
    a single-shot generation, so the single-shot output IS trajectory[0]; running
    a separate single-shot pass would just repeat that call. The validation here
    is recomputed in full (not the loop's short-circuit form) so the single-shot
    pickle carries every validator field for the downstream scoring notebooks.
    """
    traj = chain_row.get("trajectory") or []
    if not traj:
        # Chain errored before producing any round -- carry the error through.
        return {
            "mode": "single_shot", "cti": chain_row["cti"], "gt_rule": chain_row["gt_rule"],
            "generated_rule": chain_row.get("generated_rule", ""),
            "raw_response": "", "iterations": 1,
            "error": chain_row.get("error", "empty chain trajectory"),
            "thinking_on": chain_row.get("thinking_on"),
        }
    t0 = traj[0]
    rule = t0["generated_rule"]
    return {
        "mode":             "single_shot",
        "cti":              chain_row["cti"],
        "gt_rule":          chain_row["gt_rule"],
        "generated_rule":   rule,
        "raw_response":     t0.get("raw_response", ""),
        "iterations":       1,
        "final_validation": validators.all(rule, chain_row["cti"]),
        "thinking_on":      chain_row["thinking_on"],
    }
