"""Download one or many HuggingFace model/embedding configs.

Reads YAMLs that follow the schema documented in `configs/README.md`. Skips
configs without an `hf_repo` (e.g. API-only providers like OpenAI). Skips
gated repos when no HF token is available unless `--require-token` is set.

Usage:
    python script/model_prep/download_hf.py --config configs/models/cybersec/foundation_sec_8b.yaml
    python script/model_prep/download_hf.py --group  configs/models/cybersec
    python script/model_prep/download_hf.py --group  configs/embeddings
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from script._common import (  # noqa: E402
    REPO_ROOT,
    hf_snapshot,
    iter_yaml_configs,
    load_yaml,
    write_manifest,
)


def _resolve_local_dir(cfg: dict, dest_root: Path) -> Path | None:
    local = cfg.get("local_dir")
    if local in (None, "null", ""):
        return None
    p = Path(local)
    return p if p.is_absolute() else (dest_root / p)


def _download_one(cfg: dict, dest_root: Path, *, skip_gated: bool) -> dict:
    cid = cfg.get("id", "<unnamed>")
    repo = cfg.get("hf_repo")
    if not repo:
        return {"id": cid, "status": "skip", "reason": "no hf_repo (likely API-only)"}

    if cfg.get("gated") and skip_gated:
        return {"id": cid, "status": "skip", "reason": "gated repo (skip-gated set)"}

    if cfg.get("gated") and not os.environ.get("HUGGINGFACE_HUB_TOKEN"):
        return {
            "id": cid,
            "status": "skip",
            "reason": "gated repo; set HUGGINGFACE_HUB_TOKEN to download",
        }

    dest = _resolve_local_dir(cfg, dest_root)
    if dest is None:
        return {"id": cid, "status": "skip", "reason": "config has local_dir=null"}

    entry = hf_snapshot(
        repo_id=repo,
        dest=dest,
        revision=cfg.get("revision"),
        repo_type="model",
    )
    if entry is None:
        return {"id": cid, "status": "fail", "repo": repo, "dest": str(dest)}

    write_manifest(dest, [entry], header=f"{cid} ({repo})")
    return {"id": cid, "status": "ok", "repo": repo, "dest": str(dest)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path, help="single YAML file")
    src.add_argument("--group", type=Path, help="walk all *.yaml under this dir")
    parser.add_argument(
        "--dest-root",
        type=Path,
        default=REPO_ROOT,
        help="root prefix for relative local_dir paths (default: repo root)",
    )
    parser.add_argument(
        "--skip-gated",
        action="store_true",
        help="skip configs with `gated: true` even when a token is available",
    )
    args = parser.parse_args()

    configs: list[dict] = []
    if args.config:
        configs.append(load_yaml(args.config))
    else:
        for _, cfg in iter_yaml_configs(args.group):
            configs.append(cfg)

    summary = [
        _download_one(cfg, args.dest_root, skip_gated=args.skip_gated)
        for cfg in configs
    ]
    print(json.dumps(summary, indent=2))
    return 0 if all(s["status"] != "fail" for s in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
