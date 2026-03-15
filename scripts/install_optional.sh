#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SHOW_HELP() {
  cat <<'EOF'
Usage: ./scripts/install_optional.sh [--prophet] [--all]

可选依赖安装器（复用当前/已存在虚拟环境）：
  --prophet   安装 Prophet
  --all       安装全部可选依赖（当前等同于 --prophet）

说明：
  1) 脚本会先 source setup_env.sh --skip-install，优先复用现有虚拟环境。
  2) 已安装则直接跳过并返回成功。
  3) 未安装则执行 pip install，并进行 import 校验。
EOF
}

INSTALL_PROPHET=0

if [[ $# -eq 0 ]]; then
  SHOW_HELP
  exit 0
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prophet)
      INSTALL_PROPHET=1
      shift
      ;;
    --all)
      INSTALL_PROPHET=1
      shift
      ;;
    -h|--help)
      SHOW_HELP
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      SHOW_HELP
      exit 1
      ;;
  esac
done

# shellcheck disable=SC1091
source "$SCRIPT_DIR/setup_env.sh" --skip-install

echo "[install_optional] 当前虚拟环境: ${ACTIVE_VENV_PATH:-${VIRTUAL_ENV:-unknown}}"

ensure_module() {
  local module_name="$1"
  local pkg_name="$2"

  if python - <<PY >/dev/null 2>&1
import importlib
importlib.import_module("${module_name}")
PY
  then
    echo "[install_optional] 已安装 ${pkg_name}（module: ${module_name}），跳过。"
    return 0
  fi

  echo "[install_optional] 开始安装 ${pkg_name} ..."
  if ! python -m pip install --disable-pip-version-check "${pkg_name}"; then
    echo "[install_optional] 安装失败: ${pkg_name}" >&2
    return 1
  fi

  if python - <<PY >/dev/null 2>&1
import importlib
importlib.import_module("${module_name}")
PY
  then
    echo "[install_optional] 安装并校验成功: ${pkg_name}"
    return 0
  fi

  echo "[install_optional] 安装后校验失败: ${pkg_name}（无法 import ${module_name}）" >&2
  return 1
}

if [[ "$INSTALL_PROPHET" -eq 1 ]]; then
  if ! ensure_module "prophet" "prophet"; then
    echo "[install_optional] 提示：如果当前 Python 版本与 prophet wheel 不兼容，请尝试切换到较新/受支持环境后重试。" >&2
    exit 2
  fi
fi

echo "[install_optional] 全部可选依赖处理完成。"
