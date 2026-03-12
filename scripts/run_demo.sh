#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# shellcheck disable=SC1090
source "$SCRIPT_DIR/venv_helper.sh"

cd "$SCRIPT_DIR"
VENV_PATH="$(find_or_create_venv "$ROOT_DIR")"
activate_venv "$VENV_PATH"
ensure_requirements "$SCRIPT_DIR/requirements.txt" "$VENV_PATH"

echo "[AI Skill] Using venv: $VENV_PATH"

echo "[AI Skill] Generating demo dataset..."
python generate_complex_demo.py

echo "[AI Skill] Running classification demo..."
python advanced_ml_skill.py \
  --data-path ./demo_complex.csv \
  --target-col target_label

echo
cat <<'EOF'
Demo finished.
Start UI with:
  ./one_click_start.sh

Or custom port:
  ./one_click_start.sh --port 18501
EOF
