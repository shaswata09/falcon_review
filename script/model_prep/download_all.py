"""Pull every downloadable model + embedding listed under configs/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from script._common import REPO_ROOT, iter_yaml_configs  # noqa: E402
from script.model_prep.download_hf import _download_one  # noqa: E402

GROUPS = {
    "models":     REPO_ROOT / "configs" / "models",
    "embeddings": REPO_ROOT / "configs" / "embeddings",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["models", "embeddings", "both"], default="both")
    parser.add_argument("--dest-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--skip-gated", action="store_true")
    args = parser.parse_args()

    kinds = ["models", "embeddings"] if args.kind == "both" else [args.kind]
    summary: list[dict] = []
    for kind in kinds:
        for _, cfg in iter_yaml_configs(GROUPS[kind]):
            row = _download_one(cfg, args.dest_root, skip_gated=args.skip_gated)
            row["kind"] = kind
            summary.append(row)

    print(json.dumps(summary, indent=2))
    failures = [r for r in summary if r["status"] == "fail"]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
