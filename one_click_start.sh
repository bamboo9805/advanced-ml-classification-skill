#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$ROOT_DIR/scripts"
HOST="127.0.0.1"
PORT="8501"
SKIP_INSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      if [[ $# -lt 2 ]]; then
        echo "--host 需要一个参数" >&2
        exit 1
      fi
      HOST="$2"
      shift 2
      ;;
    --port)
      if [[ $# -lt 2 ]]; then
        echo "--port 需要一个参数" >&2
        exit 1
      fi
      PORT="$2"
      shift 2
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./one_click_start.sh [--host 127.0.0.1] [--port 8501] [--skip-install]

启动 Streamlit 前端（自动选择/创建虚拟环境并安装依赖）。
EOF
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      exit 1
      ;;
  esac
done

cd "$SCRIPT_DIR"
# shellcheck disable=SC1091
if [[ "$SKIP_INSTALL" -eq 1 ]]; then
  source "$SCRIPT_DIR/setup_env.sh" --skip-install
else
  source "$SCRIPT_DIR/setup_env.sh"
fi

(
  sleep 2
  open "http://${HOST}:${PORT}"
) >/dev/null 2>&1 &

echo "[one_click_start] 启动中: http://${HOST}:${PORT}"
exec python -m streamlit run app.py \
  --server.address "$HOST" \
  --server.port "$PORT" \
  --browser.gatherUsageStats false
