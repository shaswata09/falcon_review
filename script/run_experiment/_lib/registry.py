"""Load the LLM roster from llm_registry.json.

Each notebook calls `get(nickname)` to retrieve its model entry. The notebook
then passes that entry through `vllm_client.discover_vllm_base()` and the
mode runners in `modes.py`.

The registry is the single source of truth for: HF id, port assignment,
size bucket, vendor, cybersec-FT flag, thinking-toggle method, and
tool-calling support. Editing one place re-flows through every notebook.
"""
import json
import os
from functools import lru_cache

_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "llm_registry.json",
)


@lru_cache(maxsize=1)
def _load() -> dict:
    with open(_REGISTRY_PATH) as f:
        return json.load(f)


def all_models() -> list[dict]:
    return _load()["models"]


def get(nickname: str) -> dict:
    for entry in all_models():
        if entry["nickname"] == nickname:
            return entry
    raise KeyError(
        f"nickname {nickname!r} not in {_REGISTRY_PATH}; "
        f"available: {[m['nickname'] for m in all_models()]}"
    )


def by_bucket(bucket: str) -> list[dict]:
    return [m for m in all_models() if m["bucket"] == bucket]


def by_vendor(vendor: str) -> list[dict]:
    return [m for m in all_models() if m["vendor"].lower() == vendor.lower()]


def modes_for(entry: dict) -> list[str]:
    """Return the list of run modes applicable to this model.

    - `single_shot` and `chain_validator` always apply.
    - `agentic` applies only when the model has native tool-calling support.
    Cybersec-FT models in the current roster have `tool_calling=False`, so they
    get 2 pickles per family; tool-calling models get 3.
    """
    modes = ["single_shot", "chain_validator"]
    if entry.get("tool_calling"):
        modes.append("agentic")
    return modes


def thinking_states_for(entry: dict) -> list[str]:
    """Return the list of thinking states this model should be evaluated under.

    Thinking-toggle models run twice (thinking_off + thinking_on); others run once
    (no_thinking).
    """
    if entry.get("thinking_toggle"):
        return ["thinking_off", "thinking_on"]
    return ["no_thinking"]
