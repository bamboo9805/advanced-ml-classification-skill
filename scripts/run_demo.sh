#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

DATASET="./demo_complex.csv"
TARGET_COL="target_label"
SKIP_INSTALL=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASET="${2:-}"
      shift 2
      ;;
    --target-col)
      TARGET_COL="${2:-}"
      shift 2
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/run_demo.sh [options] [advanced_ml_skill.py args...]

Options:
  --dataset <path>      数据集路径（默认: ./demo_complex.csv）
  --target-col <name>   目标列名（默认: target_label）
  --skip-install        跳过 pip 安装依赖

Examples:
  ./scripts/run_demo.sh
  ./scripts/run_demo.sh --dataset ./demo_binary.csv --target-col label
  ./scripts/run_demo.sh --enable-cv --enable-search
  ./scripts/run_demo.sh --skip-install --dataset ./demo.csv --target-col label --enable-cv
EOF
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

# shellcheck disable=SC1091
if [[ "$SKIP_INSTALL" -eq 1 ]]; then
  source "$SCRIPT_DIR/setup_env.sh" --skip-install
else
  source "$SCRIPT_DIR/setup_env.sh"
fi

# 默认 demo 数据不存在时自动生成
if [[ "$DATASET" == "./demo_complex.csv" || "$DATASET" == "demo_complex.csv" ]]; then
  python generate_complex_demo.py
fi

DATASET_PATH="$DATASET"
if [[ ! -f "$DATASET_PATH" ]]; then
  if [[ -f "$ROOT_DIR/$DATASET" ]]; then
    DATASET_PATH="$ROOT_DIR/$DATASET"
  elif [[ "$DATASET" == ./* && -f "$ROOT_DIR/${DATASET#./}" ]]; then
    DATASET_PATH="$ROOT_DIR/${DATASET#./}"
  fi
fi

if [[ ! -f "$DATASET_PATH" ]]; then
  echo "数据文件不存在: $DATASET" >&2
  exit 1
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  python advanced_ml_skill.py \
    --data-path "$DATASET_PATH" \
    --target-col "$TARGET_COL" \
    "${EXTRA_ARGS[@]}"
else
  python advanced_ml_skill.py \
    --data-path "$DATASET_PATH" \
    --target-col "$TARGET_COL"
fi

echo
echo "Demo finished. 当前环境: ${ACTIVE_VENV_PATH:-${VIRTUAL_ENV:-unknown}}"
echo "启动前端："
echo "  cd $ROOT_DIR && ./one_click_start.sh"
