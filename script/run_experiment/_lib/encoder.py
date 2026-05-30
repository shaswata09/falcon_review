"""Load the F1-ceiling fine-tuned CTI-Rule bi-encoder (`bi/all-mpnet-base-v2 RUN=4`)
once and expose `embed(texts)` + `dot_matrix(A, B)` for quantitative-eval notebooks.

This matches the verdict of `script/fine_tuning/{snort,yara}_best_model.ipynb`
(F1-ceiling ranking) for both rule families. The semantic validator under
`src/validator/semantic/{snort,yara}/*` was patched to load the same checkpoint
(RUN=4, `r{RUN}_best.pt` on-disk naming) -- one model now drives both the e2e
inner-loop semantic feedback and the LLM_cti-rule / LLM_Rule_GtRule
quantitative scoring.
"""
import os
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from functools import lru_cache


_BACKBONE_LOCAL = "/data/common/models/sentence-transformers/all-mpnet-base-v2"
_BACKBONE_HF    = "sentence-transformers/all-mpnet-base-v2"
# Prefer the shared local mount when present (production FALCON box); fall back
# to the HF id so AutoModel resolves from the HF cache or downloads on demand.
BACKBONE_PATH = _BACKBONE_LOCAL if os.path.isdir(_BACKBONE_LOCAL) else _BACKBONE_HF
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
MAX_LEN = 512


class SentenceEncoder(nn.Module):
    """CLS-token, L2-normalised bi-encoder. Matches the architecture in
    `src/validator/semantic/{snort,yara}/*_semantic_validator.py:SentenceEncoder`."""

    def __init__(self, backbone_path: str = BACKBONE_PATH):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_path)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state[:, 0]
        return nn.functional.normalize(embeddings, p=2, dim=1)


def _state_dict_path(family: str) -> str:
    assert family in ("snort", "yara")
    return os.path.join(
        PROJECT_ROOT,
        "script", "fine_tuning", "bi-encoder", family,
        "all-mpnet-base-v2", "r4_best.pt",
    )


def _auto_device() -> torch.device:
    """Pick a CUDA device for the (small) encoder, avoiding GPUs already filled
    by a co-located vLLM server.

    Resolution order:
      1. ``FALCON_ENCODER_DEVICE`` env var, if set (e.g. ``cuda:3`` / ``cpu``).
      2. The visible CUDA device with the most free memory, read via ``nvidia-smi``.
         We deliberately use ``nvidia-smi`` rather than ``torch.cuda.mem_get_info``
         so we never create a CUDA context on a full GPU (that probe would itself
         OOM on, e.g., a 141 GB card already saturated by a TP shard).
      3. ``cpu`` if no GPU is usable.

    ``nvidia-smi`` reports memory in *physical* GPU order; we map that through
    ``CUDA_VISIBLE_DEVICES`` (when set) so the returned ``cuda:<i>`` index is the
    one torch sees.
    """
    forced = os.environ.get("FALCON_ENCODER_DEVICE")
    if forced:
        return torch.device(forced)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        free_mib = [int(x) for x in out.split()]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible not in (None, ""):
            phys = [int(i) for i in visible.split(",") if i.strip() != ""]
        else:
            phys = list(range(len(free_mib)))
        # torch index == position within the visible list; pick the freest.
        best = max(range(len(phys)), key=lambda pos: free_mib[phys[pos]])
        return torch.device(f"cuda:{best}")
    except Exception:
        # nvidia-smi unavailable / parse failure: fall back to torch's default.
        return torch.device("cuda")


@lru_cache(maxsize=2)
def load(family: str, device: str | None = None) -> tuple[SentenceEncoder, AutoTokenizer, torch.device]:
    """Load the per-family encoder + tokenizer. Cached so notebooks can call
    this once and reuse the model across cells without re-loading."""
    dev = torch.device(device) if device else _auto_device()
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_PATH)
    model = SentenceEncoder().to(dev)
    state_path = _state_dict_path(family)
    if not os.path.isfile(state_path):
        raise FileNotFoundError(
            f"CTI-Rule encoder checkpoint missing: {state_path}. "
            f"Re-run the fine-tuning sweep for bi-encoder/{family}/all-mpnet-base-v2 "
            "or update the RUN/path in this module."
        )
    model.load_state_dict(torch.load(state_path, map_location=dev))
    model.eval()
    return model, tokenizer, dev


@torch.no_grad()
def embed(texts: list[str], family: str, batch_size: int = 32) -> torch.Tensor:
    """Embed a list of texts under the family's fine-tuned encoder.

    Returns a (N, D) L2-normalised tensor on CPU."""
    model, tokenizer, dev = load(family)
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
        emb = model(enc["input_ids"], enc["attention_mask"])
        out.append(emb.cpu())
    return torch.cat(out, dim=0)


def dot_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine-similarity matrix between two L2-normalised embedding tensors."""
    return a @ b.T
