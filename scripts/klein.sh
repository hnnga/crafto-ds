#!/usr/bin/env bash
# Run an isolated edit comparison on an existing CRAFTO session.
set -euo pipefail
umask 077
if [[ $# -lt 1 || "$1" == --help ]]; then
    echo 'Usage: bash scripts/klein.sh /path/to/outputs/tryon_ID [--prompt TEXT] [--seed N] [--ref] [--masked-ref] [--qwen]'
    echo '  --ref   Compare Klein without and with person_input.png as a reference.'
    echo '  --masked-ref  Compare Klein without, with full and with masked reference.'
    echo '  --qwen  Include the original Qwen editor in the comparison.'
    echo 'Offline export: bash scripts/klein.sh --export-ablation /path/to/outputs[/klein_ID]'
    exit 0
fi
if [[ "$1" == --export-ablation ]]; then
    [[ $# == 2 ]] || { echo 'Pass one outputs/ or klein_ID directory.' >&2; exit 1; }
    target=$(realpath -e "$2")
    cd "$(dirname "$0")/.."
    envs="${CRAFTO_ENVS:-$PWD/.venvs}"
    if [[ -z "${CRAFTO_ENVS:-}" && -x ../compact/venvs/ui/bin/python ]]; then
        envs=../compact/venvs
    fi
    exec "$envs/ui/bin/python" -I scripts/klein_ablation.py "$target"
fi
session=$(realpath -e "$1")
shift
[[ -f "$session/selected_best.png" ]] || { echo 'Missing selected_best.png in the session.' >&2; exit 1; }
cd "$(dirname "$0")/.."
root=$(dirname "$PWD")
data="${CRAFTO_DATA:-$(dirname "$(dirname "$session")")}"
if [[ -z "${CRAFTO_DATA:-}" && "$(basename "$(dirname "$session")")" != outputs ]]; then
    echo 'Set CRAFTO_DATA to the model storage directory or pass a session under outputs/.' >&2
    exit 1
fi
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV GEMINI_API_KEY GOOGLE_API_KEY GEMINI_KEY_FILE
if [[ -x "$root/compact/venvs/deco/bin/python" && -z "${CRAFTO_ENVS:-}" ]]; then
    # Reuse the server's existing Python and uv wheel cache on the executable mount.
    export PATH="$root/bin:$PATH" CRAFTO_ENVS="$root/compact/venvs"
    export UV_PYTHON_INSTALL_DIR="$root/python" UV_PYTHON_PREFERENCE=only-managed
    export UV_CACHE_DIR="$root/compact/cache/uv" UV_LINK_MODE=hardlink
    export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
fi
export CRAFTO_ENVS="${CRAFTO_ENVS:-$PWD/.venvs}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$CRAFTO_ENVS/mpl}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$CRAFTO_ENVS/yolo-config}"
if [[ -f "$data/models/yoloe-26l-seg.pt" ]]; then
    export CRAFTO_MODEL_DIR="${CRAFTO_MODEL_DIR:-$data/models}"
fi
export HF_HUB_CACHE="$data/hf/hub" HF_XET_CACHE="$data/hf/xet" HF_ASSETS_CACHE="$data/hf/assets"
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 CRAFTO_LOW_VRAM=1
export CRAFTO_WORKER_TIMEOUT="${CRAFTO_WORKER_TIMEOUT:-3600}"
if [[ ! -x "$CRAFTO_ENVS/klein/bin/python" ]] || [[ requirements/klein.txt -nt "$CRAFTO_ENVS/klein/.installed" ]]; then
    bash scripts/setup.sh klein
    touch "$CRAFTO_ENVS/klein/.installed"
fi
exec "$CRAFTO_ENVS/klein/bin/python" -I scripts/klein_trial.py "$session" --data "$data" "$@"
