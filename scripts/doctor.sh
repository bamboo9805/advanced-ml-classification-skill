#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

SKIP_INSTALL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/doctor.sh [--skip-install]

检查项：
  - Python 与 pip 可用性
  - 核心依赖导入（pandas/sklearn/xgboost/lightgbm/plotly/streamlit/openai）
  - 示例数据文件存在性
EOF
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      exit 1
      ;;
  esac
done

# shellcheck disable=SC1091
if [[ "$SKIP_INSTALL" -eq 1 ]]; then
  source "$SCRIPT_DIR/setup_env.sh" --skip-install
else
  source "$SCRIPT_DIR/setup_env.sh"
fi

echo "[doctor] Python: $(python --version 2>&1)"
echo "[doctor] Pip: $(python -m pip --version 2>&1)"

python - <<'PY'
import importlib
import sys

mods = ["pandas", "sklearn", "xgboost", "lightgbm", "plotly", "streamlit", "openai"]
missing = []
for m in mods:
    try:
        importlib.import_module(m)
        print(f"[doctor] OK import: {m}")
    except Exception as exc:
        print(f"[doctor] FAIL import: {m} -> {exc}")
        missing.append(m)

if missing:
    print(f"[doctor] 缺少依赖: {', '.join(missing)}")
    sys.exit(2)

print("[doctor] 依赖检查通过")
PY

for f in demo.csv demo_binary.csv demo_multiclass.csv demo_complex.csv; do
  if [[ -f "$SCRIPT_DIR/$f" ]]; then
    echo "[doctor] OK 数据文件: $f"
  else
    echo "[doctor] 缺失数据文件: $f"
    exit 3
  fi
done

echo "[doctor] 全部检查通过。"
echo "[doctor] 启动前端: cd $ROOT_DIR && ./one_click_start.sh"
