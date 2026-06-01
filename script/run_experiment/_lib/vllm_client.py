"""vLLM discovery + per-model request-kwargs builder.

Each notebook calls `connect(nickname)` to obtain an OpenAI-client pointed at
the vLLM server that hosts this model. Discovery scans ports 8100..8119 (the
range reserved in `llm_registry.json`) and matches by served-model-name.

The same module owns the thinking-toggle translation: given a model entry and
a desired thinking state, `build_extra_body(entry, thinking_on)` returns the
right `extra_body` for the OpenAI chat completion call. This avoids spreading
vendor-specific quirks (Qwen `enable_thinking`, gpt-oss `reasoning_effort`,
Nemotron `detailed thinking on`, GLM `thinking.type`) across 120 notebooks.
"""
import json
import urllib.error
import urllib.request

from openai import OpenAI

from . import registry


_VLLM_PORT_RANGE = range(8100, 8123)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def _try_port(port: int, served_name: str) -> str | None:
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, ValueError, OSError):
        return None
    for m in data.get("data", []):
        if m.get("id") == served_name:
            return f"http://127.0.0.1:{port}/v1"
    return None


def served_model_name(entry: dict) -> str:
    """Name the remote vLLM advertises in GET /v1/models.

    Defaults to the nickname (the convention `start_vllm.sh` uses when launching
    locally via `--served-model-name <nickname>`). For models pinned to an
    external server, the entry may override via `served_model_name`."""
    return entry.get("served_model_name") or entry["nickname"]


def discover_vllm_base(nickname: str) -> str:
    """Return the OpenAI-compatible base URL of the vLLM server hosting `nickname`.

    Three cases, in priority order:
      1. Entry has `vllm_base_url` set -> use it verbatim (no port scan).
         Probes once to fail loud if the remote server isn't reachable.
      2. Otherwise: probe the model's pre-allocated port first, then the rest
         of the reserved 8100..8119 range, matching by served-name.
      3. Nothing found -> raise with the exact start_vllm.sh command.
    """
    entry  = registry.get(nickname)
    served = served_model_name(entry)

    # (1) Externally-served model -- use the pinned URL.
    if entry.get("vllm_base_url"):
        base = entry["vllm_base_url"].rstrip("/")
        try:
            with urllib.request.urlopen(f"{base}/models", timeout=3) as resp:
                ids = {m.get("id") for m in json.loads(resp.read()).get("data", [])}
        except (urllib.error.URLError, ValueError, OSError) as e:
            raise RuntimeError(
                f"Remote vLLM for {nickname!r} ({entry['vllm_base_url']}) unreachable: {e}"
            ) from e
        if served not in ids:
            raise RuntimeError(
                f"Remote vLLM at {entry['vllm_base_url']} does not serve {served!r}. "
                f"Available: {sorted(ids)}"
            )
        return base

    # (2) Local port scan.
    preferred = entry["default_port"]
    ports = [preferred] + [p for p in _VLLM_PORT_RANGE if p != preferred]
    for p in ports:
        found = _try_port(p, served)
        if found:
            return found

    # (3) Nothing matched.
    raise RuntimeError(
        f"No vLLM server serving '{served}' on ports "
        f"{_VLLM_PORT_RANGE.start}..{_VLLM_PORT_RANGE.stop - 1}.\n"
        f"Start it with:\n"
        f"    ./start_vllm.sh {nickname}"
    )


def connect(nickname: str) -> tuple[OpenAI, str]:
    """Return (openai_client, served_model_name) ready for chat.completions calls.

    The second element is what the notebooks must pass as the `model` argument
    to `client.chat.completions.create(...)` -- vLLM matches the served-model-name,
    not the underlying HF weights path. For external-server entries this equals
    `entry["served_model_name"]`; for locally-launched entries it equals the
    nickname.
    """
    entry    = registry.get(nickname)
    base_url = discover_vllm_base(nickname)
    client   = OpenAI(base_url=base_url, api_key="EMPTY")
    return client, served_model_name(entry)


# ---------------------------------------------------------------------------
# Thinking-toggle translation
# ---------------------------------------------------------------------------

def build_extra_body(entry: dict, thinking_on: bool | None) -> dict:
    """Translate the desired thinking state into vLLM-friendly extra_body kwargs.

    Args:
        entry: registry entry for the model.
        thinking_on:
            - True   -> request thinking enabled (only honoured if the model supports it)
            - False  -> request thinking disabled (only honoured if the model supports it)
            - None   -> model has no toggle; return {}.

    Vendor conventions handled:
        - Qwen3:       extra_body.chat_template_kwargs.enable_thinking
        - gpt-oss:     extra_body.reasoning_effort = 'high' | 'low'
        - GLM-4.5:     extra_body.thinking.type = 'enabled' | 'disabled'
        - Nemotron:    handled at system-prompt level (see `system_prompt_thinking_prefix`)
                       -- returns {} here.
    """
    if thinking_on is None:
        return {}

    method = entry.get("thinking_method", "none")
    if method == "qwen_chat_template":
        return {"chat_template_kwargs": {"enable_thinking": bool(thinking_on)}}
    if method == "reasoning_effort":
        return {"reasoning_effort": "high" if thinking_on else "low"}
    if method == "glm_thinking_param":
        return {"thinking": {"type": "enabled" if thinking_on else "disabled"}}
    if method in ("system_prompt_directive", "none"):
        return {}
    raise ValueError(f"unknown thinking_method: {method!r} in entry {entry['nickname']}")


def system_prompt_thinking_prefix(entry: dict, thinking_on: bool | None) -> str:
    """For models that toggle thinking via a system-prompt directive (Nemotron),
    return the prefix to prepend to the system prompt. Empty for other models."""
    if thinking_on is None or entry.get("thinking_method") != "system_prompt_directive":
        return ""
    return "detailed thinking on\n\n" if thinking_on else "detailed thinking off\n\n"
