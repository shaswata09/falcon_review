#!/usr/bin/env bash
# start_vllm.sh -- Launch a vLLM server for any FALCON-registered LLM.
#
# Reads the model roster from script/run_experiment/llm_registry.json, picks a
# tensor-parallel size based on `param_count_b`, and selects a free GPU set that
# matches the NVLink topology of this box so the maximum number of models can
# run in parallel.
#
# Hardware (this box): 6 x H200 NVL @ 141 GB each.
#   NVLink islands (verified via `nvidia-smi topo -m`):
#     island A {0,1,4,5} -- fully meshed (every pair NV6)
#     island B {2,3}    -- NV6 pair; PHB-connected to island A
#
# GPU policy (BF16 model size ~ 2 GB per 1B params):
#     param_count_b
#       <= 32        -> TP=1, single GPU.   Preference order: 2, 3, 0, 1, 4, 5.
#                          We use island B first so the larger island A stays
#                          free for any TP>=2 job that might land next.
#       33-120       -> TP=2, NVLink pair.  Preference: {2,3}, then within
#                          island A: {0,1}, {4,5}, then mixed {0,4} ... etc.
#       >120         -> TP=4, full island A {0,1,4,5}. Runs serially with
#                          other TP=4 jobs.
#
# Maximum concurrent models with this policy:
#   - 6 TP=1 models           (one per GPU; biggest parallel count)
#   - 3 TP=2 models           ({2,3} + {0,1} + {4,5})
#   - 1 TP=4 + 2 TP=1         ({0,1,4,5} + {2} + {3})
#   - 2 TP=2 + 2 TP=1         (one pair on island A, {2,3}, plus singles)
#
# Usage:
#   ./start_vllm.sh                       # interactive picker, then prompts for
#                                         #   CUDA device numbers (blank = auto)
#   ./start_vllm.sh <nickname>            # also prompts for CUDA numbers on a TTY
#   ./start_vllm.sh <nickname> --gpus 0,1 # set CUDA_VISIBLE_DEVICES (skips prompt)
#   ./start_vllm.sh <nickname> --tp 4     # override tensor-parallel-size
#   ./start_vllm.sh --list                # list registered models
#   ./start_vllm.sh --status              # show GPU usage + running vLLM procs
#
# Interactive GPU pick: after choosing a model (and unless --gpus is given), the
# script shows current GPU usage and asks for the CUDA device numbers to place
# this model on (e.g. 0,1). Tensor-parallel size follows the count you type, so
# you can pack two TP=2 models onto island A: mistral on 0,1 and gpt_oss on 4,5,
# leaving 2,3 for the notebook encoders. Blank input falls back to auto-allocation.
#
# Env vars:
#   VLLM_PYTHON   # path to python with vllm installed (default: agenticcyops env)
#   DRY_RUN=1     # print the resolved command without launching

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REGISTRY="$REPO_ROOT/script/run_experiment/llm_registry.json"
VLLM_PY="${VLLM_PYTHON:-/home/student/.conda/envs/agenticcyops/bin/python}"

# Memory threshold above which a GPU is considered "busy" (a model is loaded).
# Set above the footprint of the validator bi-encoders that the e2e notebooks
# load onto GPUs (~2 GB per open kernel, a few per card) so those don't make a
# 141 GB card read as occupied, but well below a real model shard (tens of GB+),
# so a loading/loaded vLLM server is still detected. Override per-invocation
# with --gpus if you need to co-locate explicitly.
BUSY_THRESHOLD_MB=20000

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

[[ -f "$REGISTRY" ]] || { echo "registry not found: $REGISTRY" >&2; exit 1; }
[[ -x "$VLLM_PY"  ]] || { echo "vllm python not executable: $VLLM_PY (set VLLM_PYTHON)" >&2; exit 1; }

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

_load_models_tsv() {
    # Emit one model per line: nickname<TAB>hf_id<TAB>bucket<TAB>port<TAB>pcb<TAB>tags
    "$VLLM_PY" - "$REGISTRY" <<'PYEOF'
import json, sys
reg = json.load(open(sys.argv[1]))["models"]
for m in reg:
    tags = []
    if m.get("cybersec_ft"):     tags.append("cyber")
    if m.get("thinking_toggle"): tags.append("think")
    if m.get("tool_calling"):    tags.append("tools")
    pcb = m.get("param_count_b", "?")
    pcb_str = f"{pcb}" if isinstance(pcb, (int, float)) else str(pcb)
    print(f"{m['nickname']}\t{m['hf_id']}\t{m['bucket']}\t{m['default_port']}\t{pcb_str}\t{','.join(tags) or '-'}")
PYEOF
}

list_models() {
    printf "%-4s %-28s %-58s %-10s %-6s %-6s %s\n" "#" "NICKNAME" "HF_ID" "BUCKET" "PORT" "PARAMS" "TAGS"
    printf "%-4s %s\n" "" "$(printf -- '-%.0s' $(seq 1 124))"
    local i=1
    while IFS=$'\t' read -r nick hf bucket port pcb tags; do
        printf "%-4d %-28s %-58s %-10s %-6s %-6s %s\n" "$i" "$nick" "$hf" "$bucket" "$port" "$pcb" "$tags"
        i=$((i + 1))
    done < <(_load_models_tsv)
}

# Interactive arrow-key picker. Emits ONLY the chosen nickname on stdout; all
# UI lives on stderr so $(pick_model) captures cleanly. Returns 1 on cancel.
pick_model_arrows() {
    local -a NICKS HFS BUCKETS PORTS PCBS TAGS
    while IFS=$'\t' read -r nick hf bucket port pcb tags; do
        NICKS+=("$nick"); HFS+=("$hf"); BUCKETS+=("$bucket")
        PORTS+=("$port"); PCBS+=("$pcb"); TAGS+=("$tags")
    done < <(_load_models_tsv)

    local n=${#NICKS[@]} cur=0 key key2 rendered=0
    local header_lines=4
    local total_lines=$((header_lines + n))

    # Hide cursor; restore on exit even if interrupted.
    # NB: write tput's CSI bytes to /dev/tty, NOT stdout -- otherwise they leak
    # into $(pick_model) and contaminate the captured nickname.
    tput civis >/dev/tty 2>/dev/null
    _restore_cursor() { tput cnorm >/dev/tty 2>/dev/null; }
    trap _restore_cursor EXIT INT TERM

    while true; do
        if (( rendered > 0 )); then
            # Rewind cursor over previous render.
            tput cuu "$rendered" >&2 2>/dev/null
        fi

        {
            echo "  Use ↑/↓ to navigate, Enter to select, q or Esc to cancel."
            echo
            printf "  %-3s %-28s %-46s %-9s %-6s %s\n" "#" "NICKNAME" "HF_ID" "BUCKET" "PARAMS" "TAGS"
            printf "  %-3s %s\n" "" "$(printf -- '-%.0s' $(seq 1 114))"
            for i in "${!NICKS[@]}"; do
                if (( i == cur )); then
                    printf "  \e[7m%-3d %-28s %-46s %-9s %-6s %s\e[0m\n" \
                        "$((i+1))" "${NICKS[$i]}" "${HFS[$i]}" "${BUCKETS[$i]}" "${PCBS[$i]}" "${TAGS[$i]}"
                else
                    printf "  %-3d %-28s %-46s %-9s %-6s %s\n" \
                        "$((i+1))" "${NICKS[$i]}" "${HFS[$i]}" "${BUCKETS[$i]}" "${PCBS[$i]}" "${TAGS[$i]}"
                fi
            done
        } >&2
        rendered=$total_lines

        # Read one keystroke from the controlling terminal.
        IFS= read -rsn1 key </dev/tty
        case "$key" in
            $'\x1b')   # Esc or arrow sequence
                IFS= read -rsn2 -t 0.05 key2 </dev/tty || key2=""
                case "$key2" in
                    "[A") (( cur = (cur - 1 + n) % n )) ;;   # up
                    "[B") (( cur = (cur + 1) % n )) ;;       # down
                    *)    _restore_cursor; trap - EXIT INT TERM
                          echo "(cancelled)" >&2; return 1 ;;  # bare Esc
                esac
                ;;
            "")        # Enter
                break ;;
            q|Q)
                _restore_cursor; trap - EXIT INT TERM
                echo "(cancelled)" >&2; return 1 ;;
            [0-9])     # Numeric prefix: jump to that 1-indexed model
                local digits="$key"
                # Read up to 1 more digit with short timeout (allows "1"+Enter or "12"+Enter)
                IFS= read -rsn1 -t 0.5 key2 </dev/tty || key2=""
                [[ "$key2" =~ [0-9] ]] && digits="$digits$key2"
                local idx=$((10#$digits - 1))
                if (( idx >= 0 && idx < n )); then
                    cur=$idx
                fi
                ;;
        esac
    done

    _restore_cursor
    trap - EXIT INT TERM
    echo "${NICKS[$cur]}"
}

# Non-TTY fallback: print the numbered list and read either a number or a nickname.
pick_model_numbered() {
    list_models >&2
    echo >&2
    local input idx nick
    while true; do
        read -r -p "Enter nickname or number: " input
        [[ -z "$input" ]] && continue
        if [[ "$input" =~ ^[0-9]+$ ]]; then
            nick="$("$VLLM_PY" - "$REGISTRY" "$input" <<'PYEOF'
import json, sys
idx = int(sys.argv[2]) - 1
reg = json.load(open(sys.argv[1]))["models"]
if 0 <= idx < len(reg):
    print(reg[idx]["nickname"])
else:
    sys.exit(1)
PYEOF
            )" || { echo "  invalid number" >&2; continue; }
            echo "$nick"; return 0
        else
            echo "$input"; return 0
        fi
    done
}

# Picker dispatcher: arrow-key UI when interactive, numbered prompt otherwise.
pick_model() {
    if [[ -t 0 && -t 2 ]] && command -v tput >/dev/null 2>&1; then
        pick_model_arrows
    else
        pick_model_numbered
    fi
}

show_status() {
    echo "=== GPU usage ==="
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader \
        | sed 's/^/  /'
    echo
    echo "=== NVLink topology ==="
    nvidia-smi topo -m 2>/dev/null | sed -n '1,9p' | sed 's/^/  /'
    echo
    echo "=== Running vLLM processes ==="
    if ps -eo pid,user,cmd | grep -E 'vllm[.\.]entrypoints|--served-model-name' | grep -v grep; then :
    else echo "  (none)"
    fi
}

busy_gpus() {
    # Returns space-separated indices of GPUs with memory.used > BUSY_THRESHOLD_MB.
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F',' -v t="$BUSY_THRESHOLD_MB" '$2+0 > t { gsub(/ /,"",$1); print $1 }' \
        | tr '\n' ' '
}

is_free() {  # arg: gpu index; uses $BUSY env from caller
    local g="$1"
    [[ " $BUSY " != *" $g "* ]]
}

pick_free_single() {
    # Preference: island B first (2,3) so island A stays free for TP>=2 jobs.
    local BUSY; BUSY="$(busy_gpus)"
    for g in 2 3 0 1 4 5; do is_free "$g" && { echo "$g"; return; }; done
    echo "ERR"
}

pick_free_nvlink_pair() {
    # Island B {2,3} first; then within island A; then mixed-A pairs (still NV6).
    local BUSY; BUSY="$(busy_gpus)"
    if is_free 2 && is_free 3; then echo "2,3"; return; fi
    for pair in "0,1" "4,5" "0,4" "1,5" "0,5" "1,4"; do
        IFS=',' read -r a b <<< "$pair"
        if is_free "$a" && is_free "$b"; then echo "$pair"; return; fi
    done
    echo "ERR"
}

pick_free_island_a() {
    local BUSY; BUSY="$(busy_gpus)"
    for g in 0 1 4 5; do is_free "$g" || { echo "ERR"; return; }; done
    echo "0,1,4,5"
}

# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

NICKNAME=""
GPU_OVERRIDE=""
TP_OVERRIDE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)   usage; exit 0 ;;
        --list)      list_models; exit 0 ;;
        --status)    show_status; exit 0 ;;
        --gpus)      GPU_OVERRIDE="${2:?--gpus needs a value}"; shift 2 ;;
        --tp)        TP_OVERRIDE="${2:?--tp needs a value}";     shift 2 ;;
        --)          shift; EXTRA_ARGS+=("$@"); break ;;
        --*)         EXTRA_ARGS+=("$1"); shift ;;
        *)
            if [[ -z "$NICKNAME" ]]; then NICKNAME="$1"
            else EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

if [[ -z "$NICKNAME" ]]; then
    NICKNAME="$(pick_model)" || exit 0
    [[ -z "$NICKNAME" ]] && { echo "no model selected" >&2; exit 1; }
    echo "selected: $NICKNAME"
fi

# ---------------------------------------------------------------------------
# Lookup model entry in the registry
# ---------------------------------------------------------------------------

# Use NUL separators so values with spaces in the registry survive intact.
mapfile -d '' FIELDS < <("$VLLM_PY" - "$REGISTRY" "$NICKNAME" <<'PYEOF'
import json, sys
reg_path, nickname = sys.argv[1], sys.argv[2]
reg = {m["nickname"]: m for m in json.load(open(reg_path))["models"]}
e = reg.get(nickname)
if not e:
    sys.stderr.write(f"unknown nickname: {nickname!r}\n")
    sys.stderr.write("available: " + ", ".join(sorted(reg)) + "\n")
    sys.exit(2)
extras = e.get("vllm_extra_args") or []
fields = [
    e["hf_id"], str(e["default_port"]), str(e.get("param_count_b", 0)),
    "Y" if e.get("tool_calling")    else "n",
    "Y" if e.get("thinking_toggle") else "n",
    "Y" if e.get("cybersec_ft")     else "n",
    e.get("vllm_base_url", ""),
    e.get("served_model_name", ""),
    str(len(extras)),
] + extras
sys.stdout.write("\0".join(fields))
PYEOF
)

HF_ID="${FIELDS[0]}"
PORT="${FIELDS[1]}"
PCOUNT="${FIELDS[2]}"
TC="${FIELDS[3]}"
THINK="${FIELDS[4]}"
CYBSC="${FIELDS[5]}"
REMOTE_URL="${FIELDS[6]}"
REMOTE_SERVED="${FIELDS[7]}"
N_EXTRA="${FIELDS[8]}"
REG_EXTRA=()
if (( N_EXTRA > 0 )); then
    REG_EXTRA=("${FIELDS[@]:9:N_EXTRA}")
fi

# ---------------------------------------------------------------------------
# Externally-hosted model: skip the local launch, just verify reachability.
# ---------------------------------------------------------------------------

if [[ -n "$REMOTE_URL" ]]; then
    cat <<EOF

==========================================================
  $NICKNAME is served externally -- nothing to launch locally.
----------------------------------------------------------
  vllm_base_url     : $REMOTE_URL
  served name (remote): ${REMOTE_SERVED:-$NICKNAME}
==========================================================
EOF
    if command -v curl >/dev/null 2>&1; then
        echo "Probing GET ${REMOTE_URL%/}/models ..."
        if body="$(curl -fsS --max-time 5 "${REMOTE_URL%/}/models" 2>&1)"; then
            echo "  reachable. Advertised models:"
            "$VLLM_PY" - <<PYEOF
import json, sys
data = json.loads('''$body''').get("data", [])
want = "${REMOTE_SERVED:-$NICKNAME}"
for m in data:
    mark = "<-- match" if m.get("id") == want else ""
    print(f"    - {m.get('id'):<40} {mark}")
PYEOF
        else
            echo "  UNREACHABLE: $body" >&2
            exit 1
        fi
    else
        echo "  (curl not installed; cannot probe -- assuming server is up)"
    fi
    exit 0
fi

# ---------------------------------------------------------------------------
# Interactive GPU pick: if --gpus wasn't passed and we're on a TTY, let the user
# type the CUDA device numbers for this model now (blank = auto-allocate). When
# numbers are typed, tensor-parallel size follows the count (unless --tp is set),
# so e.g. "0,1" runs TP=2 on those two GPUs.
# ---------------------------------------------------------------------------

GPU_FROM_PROMPT=0
if [[ -z "$GPU_OVERRIDE" && -t 0 ]]; then
    echo
    echo "GPU usage (index: used/total MiB):"
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
        | awk -F',' '{printf "  %s: %d/%d MiB\n", $1, $2, $3}' || true
    read -r -p "CUDA device numbers for $NICKNAME (e.g. 0,1 ; blank = auto): " _gpu_in
    # Normalise: spaces -> commas, squeeze repeats, trim leading/trailing commas.
    _gpu_in="${_gpu_in//[[:space:]]/,}"
    _gpu_in="$(sed 's/,\+/,/g; s/^,//; s/,$//' <<< "$_gpu_in")"
    if [[ -n "$_gpu_in" ]]; then
        if [[ "$_gpu_in" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            GPU_OVERRIDE="$_gpu_in"
            GPU_FROM_PROMPT=1
        else
            echo "  '$_gpu_in' is not a valid GPU list -- falling back to auto-allocation." >&2
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Choose TP and GPU set
# ---------------------------------------------------------------------------

if [[ -n "$TP_OVERRIDE" ]]; then
    TP="$TP_OVERRIDE"
elif [[ "$GPU_FROM_PROMPT" == "1" ]]; then
    # User typed the GPUs -> tensor-parallel size follows how many they listed.
    TP="$(awk -F',' '{print NF}' <<< "$GPU_OVERRIDE")"
else
    TP="$(python3 -c "p = float('$PCOUNT'); print(1 if p <= 32 else (2 if p <= 120 else 4))")"
fi

if [[ -n "$GPU_OVERRIDE" ]]; then
    CUDA_GPUS="$GPU_OVERRIDE"
else
    case "$TP" in
        1) CUDA_GPUS="$(pick_free_single)"       ;;
        2) CUDA_GPUS="$(pick_free_nvlink_pair)"  ;;
        4) CUDA_GPUS="$(pick_free_island_a)"     ;;
        *)
            echo "TP=$TP not supported by auto-allocator; pass --gpus." >&2
            CUDA_GPUS="ERR"
            ;;
    esac
fi

if [[ "$CUDA_GPUS" == "ERR" ]]; then
    echo
    echo "ERROR: no free GPU slot for TP=$TP" >&2
    echo "  (busy GPUs > ${BUSY_THRESHOLD_MB} MB used: $(busy_gpus))" >&2
    echo
    show_status
    exit 1
fi

# ---------------------------------------------------------------------------
# Compose command
# ---------------------------------------------------------------------------

ALL_EXTRA=("${REG_EXTRA[@]}" "${EXTRA_ARGS[@]}")

cat <<EOF

==========================================================
  Starting vLLM
----------------------------------------------------------
  nickname         : $NICKNAME
  model (HF)       : $HF_ID
  served-name      : $NICKNAME
  port             : $PORT
  param_count_b    : $PCOUNT
  tensor parallel  : $TP
  CUDA_VISIBLE_DEV : $CUDA_GPUS
  tool_calling     : $TC
  thinking_toggle  : $THINK
  cybersec_ft      : $CYBSC
  vllm python      : $VLLM_PY
  registry extras  : ${REG_EXTRA[*]:-(none)}
  cli extras       : ${EXTRA_ARGS[*]:-(none)}
==========================================================
EOF

CMD=(env "CUDA_VISIBLE_DEVICES=$CUDA_GPUS" "$VLLM_PY" -m vllm.entrypoints.openai.api_server
     --model "$HF_ID"
     --served-model-name "$NICKNAME"
     --port "$PORT"
     --tensor-parallel-size "$TP"
     "${ALL_EXTRA[@]}")

echo "Command:"
printf '  %q' "${CMD[@]}"
echo
echo

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY_RUN=1 -> not starting."
    exit 0
fi

read -r -p "Start? [y/N] " confirm
[[ "$confirm" =~ ^[Yy]$ ]] || { echo "aborted."; exit 0; }

exec "${CMD[@]}"
