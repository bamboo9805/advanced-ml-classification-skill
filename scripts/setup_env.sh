#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements.txt"

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "请使用 source 调用：source scripts/setup_env.sh [--skip-install]" >&2
  exit 1
fi

SKIP_INSTALL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: source scripts/setup_env.sh [--skip-install]

功能：
  1) 自动选择/创建虚拟环境
  2) 默认安装 requirements.txt
  3) 可通过 --skip-install 跳过依赖安装
EOF
      return 0
      ;;
    *)
      echo "setup_env.sh 未知参数: $1" >&2
      return 1
      ;;
  esac
done

activate_env() {
  local env_dir="$1"
  if [[ -f "$env_dir/bin/activate" ]]; then
    # shellcheck disable=SC1090
    source "$env_dir/bin/activate"
    export ACTIVE_VENV_PATH="$env_dir"
    return 0
  fi
  return 1
}

if [[ -n "${VIRTUAL_ENV:-}" && -f "${VIRTUAL_ENV}/bin/activate" ]]; then
  export ACTIVE_VENV_PATH="$VIRTUAL_ENV"
else
  CANDIDATES=(
    "$SCRIPT_DIR/.venv"
    "$SCRIPT_DIR/venv"
    "$SCRIPT_DIR/env"
    "$ROOT_DIR/.venv"
    "$ROOT_DIR/venv"
    "$ROOT_DIR/env"
  )

  FOUND=""
  for candidate in "${CANDIDATES[@]}"; do
    if activate_env "$candidate"; then
      FOUND="$candidate"
      break
    fi
  done

  if [[ -z "$FOUND" ]]; then
    NEW_ENV="$SCRIPT_DIR/.venv"
    python3 -m venv "$NEW_ENV"
    activate_env "$NEW_ENV"
  fi
fi

echo "[setup_env] 使用虚拟环境: ${ACTIVE_VENV_PATH}"

if [[ "$SKIP_INSTALL" -eq 1 ]]; then
  echo "[setup_env] 已跳过依赖安装（--skip-install）"
else
  python -m pip install --disable-pip-version-check -q -r "$REQUIREMENTS_FILE"
  echo "[setup_env] 依赖已安装: $REQUIREMENTS_FILE"
fi
