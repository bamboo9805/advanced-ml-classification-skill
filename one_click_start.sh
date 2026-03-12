#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$ROOT_DIR/scripts"
HELPER="$SCRIPT_DIR/venv_helper.sh"

HOST="127.0.0.1"
PORT="8501"
OPEN_BROWSER=1

usage() {
  cat <<'EOF'
Usage: ./one_click_start.sh [--host HOST] [--port PORT] [--no-browser]

默认行为：
- 自动寻找最合适虚拟环境（优先当前激活环境）
- 若不存在则自动创建 scripts/.venv
- 自动按 requirements 变更增量安装依赖
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown arg: $1"
      usage
      exit 1
      ;;
  esac
done

# shellcheck disable=SC1090
source "$HELPER"

cd "$SCRIPT_DIR"

VENV_PATH="$(find_or_create_venv "$ROOT_DIR")"
activate_venv "$VENV_PATH"
ensure_requirements "$SCRIPT_DIR/requirements.txt" "$VENV_PATH"

echo "[AI Skill] Using venv: $VENV_PATH"
echo "[AI Skill] Launching: http://${HOST}:${PORT}"

if [[ "$OPEN_BROWSER" == "1" ]]; then
  (
    sleep 2
    open "http://${HOST}:${PORT}"
  ) >/dev/null 2>&1 &
fi

exec python -m streamlit run app.py \
  --server.address "$HOST" \
  --server.port "$PORT" \
  --browser.gatherUsageStats false
