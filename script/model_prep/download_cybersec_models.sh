#!/usr/bin/env bash
# Download FALCON's cybersecurity-specialized LLMs from HuggingFace.
#
# Models (Table 1 of the experiment plan):
#   foundation_sec_8b         fdtn-ai/Foundation-Sec-8B
#   lily_cybersecurity_7b     segolilylabs/Lily-Cybersecurity-7B-v0.2
#   whiterabbitneo_7b         WhiteRabbitNeo/WhiteRabbitNeo-7B-v1.5a    (gated)
#   whiterabbitneo_13b        WhiteRabbitNeo/WhiteRabbitNeo-13B-v1      (gated)
#   zysec_7b                  ZySec-AI/ZySec-7B-v2
#   llama_primus_base         trend-cybertron/Llama-Primus-Base
#   secgpt                    clouditera/secgpt
#
# Disk: ~14 GB per 7B, ~16 GB per 8B, ~26 GB for 13B → ~95 GB total.
#
# Usage:
#   ./download_cybersec_models.sh                              # all → ./models/cybersec/
#   ./download_cybersec_models.sh --dest /mnt/big              # custom destination
#   ./download_cybersec_models.sh --only foundation_sec_8b zysec_7b
#   ./download_cybersec_models.sh --skip-gated                 # bypass WhiteRabbitNeo
#   ./download_cybersec_models.sh --include-safetensors-only   # smaller download
#
# Auth (required for gated models):
#   export HF_TOKEN=<your-hf-token>          # or HUGGINGFACE_HUB_TOKEN
#   # also: accept the license at https://huggingface.co/WhiteRabbitNeo
#

set -euo pipefail

# ---------- model registry: id|hf_repo|gated  (no padding — fields are read raw) ----------
MODELS=(
  "foundation_sec_8b|fdtn-ai/Foundation-Sec-8B|0"
  "lily_cybersecurity_7b|segolilylabs/Lily-Cybersecurity-7B-v0.2|0"
  "whiterabbitneo_7b|WhiteRabbitNeo/WhiteRabbitNeo-7B-v1.5a|1"
  "whiterabbitneo_13b|WhiteRabbitNeo/WhiteRabbitNeo-13B-v1|1"
  "zysec_7b|ZySec-AI/ZySec-7B-v2|0"
  "llama_primus_base|trend-cybertron/Llama-Primus-Base|0"
  "secgpt|clouditera/secgpt|0"
)

# ---------- defaults ----------
# Default destination is anchored to the repo root (this script's parent's
# parent), NOT the caller's CWD — running from any directory writes weights
# to <repo>/models/cybersec/.  Override with --dest.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEST_ROOT="$REPO_ROOT/models/cybersec"
ONLY=()
SKIP_GATED=0
REVISION="main"
ALLOW_PATTERNS=()

# ---------- arg parse ----------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)       DEST_ROOT="$2"; shift 2 ;;
    --only)       shift; while [[ $# -gt 0 && "$1" != --* ]]; do ONLY+=("$1"); shift; done ;;
    --skip-gated) SKIP_GATED=1; shift ;;
    --revision)   REVISION="$2"; shift 2 ;;
    --include-safetensors-only)
      ALLOW_PATTERNS=(--include "*.safetensors" --include "*.json" --include "tokenizer*" --include "*.txt")
      shift ;;
    -h|--help)
      sed -n '1,/^set -euo pipefail/p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)  echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# ---------- dependency check ----------
if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "ERROR: huggingface-cli not on PATH." >&2
  echo "Install with:  pip install -U huggingface_hub" >&2
  echo "(in your falcon conda env this is already pulled in via requirements-ui.txt)" >&2
  exit 1
fi

# Authenticate via env if HF_TOKEN was set by the caller.
TOKEN="${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-}}"
if [[ -n "$TOKEN" ]]; then
  export HUGGINGFACE_HUB_TOKEN="$TOKEN"
fi

mkdir -p "$DEST_ROOT"

# ---------- coloured output ----------
if [[ -t 1 ]]; then
  C_OK=$'\033[32m'; C_SKIP=$'\033[33m'; C_FAIL=$'\033[31m'; C_INFO=$'\033[36m'; C_OFF=$'\033[0m'
else
  C_OK=""; C_SKIP=""; C_FAIL=""; C_INFO=""; C_OFF=""
fi

# Return codes from fetch_model:
#   0  - downloaded successfully (or already on disk)
#   1  - error invoking huggingface-cli
#   2  - intentionally skipped (filtered out by --only, or gated without auth)

fetch_model() {
  local id="$1"; local repo="$2"; local gated="$3"
  local target="$DEST_ROOT/$id"

  if (( ${#ONLY[@]} > 0 )); then
    local hit=0
    for want in "${ONLY[@]}"; do [[ "$id" == "$want" ]] && { hit=1; break; }; done
    (( hit == 0 )) && return 2
  fi

  if [[ "$gated" == "1" && "$SKIP_GATED" == "1" ]]; then
    printf "%s[skip]%s %-22s %s (gated, --skip-gated)\n" "$C_SKIP" "$C_OFF" "$id" "$repo"
    return 2
  fi
  if [[ "$gated" == "1" && -z "$TOKEN" ]]; then
    printf "%s[skip]%s %-22s %s (gated, no HF_TOKEN)\n" "$C_SKIP" "$C_OFF" "$id" "$repo"
    return 2
  fi

  if [[ -f "$target/config.json" ]]; then
    printf "%s[ok  ]%s %-22s already present\n" "$C_OK" "$C_OFF" "$id"
    return 0
  fi

  printf "%s[get ]%s %-22s %s\n" "$C_INFO" "$C_OFF" "$id" "$repo"
  mkdir -p "$target"

  if huggingface-cli download "$repo" \
        --revision "$REVISION" \
        --local-dir "$target" \
        --local-dir-use-symlinks False \
        "${ALLOW_PATTERNS[@]}" \
        >/tmp/hf_download_"$id".log 2>&1; then
    printf "%s[ok  ]%s %-22s -> %s\n" "$C_OK" "$C_OFF" "$id" "$target"
    return 0
  else
    printf "%s[err ]%s %-22s see /tmp/hf_download_%s.log\n" "$C_FAIL" "$C_OFF" "$id" "$id"
    return 1
  fi
}

# ---------- main loop ----------
FAILS=()
OK_COUNT=0
SKIP_COUNT=0

for entry in "${MODELS[@]}"; do
  IFS='|' read -r id repo gated <<< "$entry"
  set +e
  fetch_model "$id" "$repo" "$gated"
  rc=$?
  set -e
  case "$rc" in
    0) OK_COUNT=$((OK_COUNT + 1)) ;;
    1) FAILS+=("$id") ;;
    2) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
  esac
done

echo
echo "=== summary ==="
echo "  downloaded : $OK_COUNT"
echo "  skipped    : $SKIP_COUNT"
echo "  failed     : ${#FAILS[@]}"
if (( ${#FAILS[@]} > 0 )); then
  printf "    - %s\n" "${FAILS[@]}"
fi
echo "  dest       : $DEST_ROOT"
echo "  revision   : $REVISION"
(( ${#FAILS[@]} > 0 )) && exit 1
exit 0
