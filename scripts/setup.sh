#!/usr/bin/env bash
# Linux / Colab. Never install packages into the notebook kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
base="${CRAFTO_ENVS:-$PWD/.venvs}"
models="${CRAFTO_MODEL_DIR:-$base/models}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$base/cache}" UV_SYSTEM_CERTS=true
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$base/python}"
command -v uv >/dev/null || { echo 'Install uv first (https://docs.astral.sh/uv/)' >&2; exit 1; }

install_env() {
    local name="$1" version="$2" py="$base/$1/bin/python"
    if [[ ! -x "$py" ]]; then
        uv venv --python "$version" "$base/$name"
    fi
    "$py" -I -c 'import sys; assert sys.version_info[:2] == tuple(map(int, sys.argv[1].split("."))), "Wrong Python version"' "$version"
    if [[ "$name" == yolo ]]; then
        uv pip install --python "$py" --index https://download.pytorch.org/whl/cpu \
            --index-strategy unsafe-best-match torch==2.8.0+cpu torchvision==0.23.0+cpu
    fi
    local -a options=()
    if [[ "$name" == deco || "$name" == klein ]]; then
        local backend="${DECO_TORCH_BACKEND:-cu128}"
        if [[ "$name" == klein ]]; then backend="${KLEIN_TORCH_BACKEND:-cu128}"; fi
        case "$backend" in
            cpu|cu126|cu128|cu129) ;;
            *) echo 'Torch backend must be cpu, cu126, cu128 or cu129' >&2; exit 2 ;;
        esac
        options=(--torch-backend "$backend" "torch==2.8.0+$backend" "torchvision==0.23.0+$backend")
    fi
    uv pip install --python "$py" "${options[@]}" -r "requirements/$name.txt"
    uv pip check --python "$py"
}

asset() {
    local target="$models/$1"
    if [[ ! -f "$target" ]]; then
        curl -fLSs --retry 2 "https://github.com/ultralytics/assets/releases/download/v8.4.0/$1" -o "$target.part"
        echo "$2  $target.part" | sha256sum -c -
        mv "$target.part" "$target"
    fi
    echo "$2  $target" | sha256sum -c -
}

case "${1:-cpu}" in
    cpu|yolo)
        if [[ "${1:-cpu}" == cpu ]]; then
            for name in ui pose; do install_env "$name" 3.12; done
        fi
        install_env yolo 3.12
        mkdir -p "$models"
        asset yoloe-26l-seg.pt a612d2d505f24e14d87ec82d688b823b6cb600646664f16125ce6c84ce360da9
        asset mobileclip2_b.ts 35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f
        ;;
    gpu)
        install_env deco 3.12
        for name in oot edit; do install_env "$name" 3.11; done
        ;;
    deco) install_env deco 3.12 ;;
    klein) install_env klein 3.11 ;;
    cat) install_env cat 3.11 ;;
    *) echo "Usage: $0 [cpu|yolo|gpu|deco|klein|cat]" >&2; exit 2 ;;
esac
