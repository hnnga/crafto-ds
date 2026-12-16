#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="${CRAFTO_ENVS:-$PWD/.venvs}"
export GRADIO_ANALYTICS_ENABLED=False
export MPLCONFIGDIR="${MPLCONFIGDIR:-$base/mpl}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$base/yolo-config}"
mkdir -p "$MPLCONFIGDIR" "$YOLO_CONFIG_DIR"
if [[ $# -eq 0 || $1 == --* ]]; then set -- app.py "$@"; fi
exec "$base/ui/bin/python" "$@"
