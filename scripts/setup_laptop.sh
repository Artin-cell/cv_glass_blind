#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venv"
CACHE="$ROOT/.cache/pip"
mkdir -p "$CACHE" "$ROOT/models"
export PIP_CACHE_DIR="$CACHE"
export YOLO_CONFIG_DIR="$ROOT/.yolo"

if ! command -v python3 >/dev/null; then
  echo "Нужен python3 (3.10+)." >&2
  exit 1
fi

python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
# Сначала CPU-сборки PyTorch: они не тянут гигабайты CUDA-библиотек на ноутбук.
"$VENV/bin/pip" install --index-url https://download.pytorch.org/whl/cpu torch torchvision
"$VENV/bin/pip" install -r "$ROOT/requirements.txt"

cat <<EOF
Готово. Всё устанавливалось на SSD:
  virtualenv: $VENV
  pip cache:  $CACHE
  YOLO cache: $ROOT/.yolo

Запуск в bash/zsh:
  source "$VENV/bin/activate"
  python "$ROOT/src/app.py" --camera webcam

Запуск в fish (активация не нужна):
  "$VENV/bin/python" "$ROOT/src/app.py" --camera webcam
EOF
