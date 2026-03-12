#!/usr/bin/env bash
# shellcheck shell=bash

set -euo pipefail

find_or_create_venv() {
  local root_dir="$1"
  local default_venv="$root_dir/scripts/.venv"

  # 1) 优先复用当前激活环境
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    echo "$VIRTUAL_ENV"
    return 0
  fi

  # 2) 依次查找常见位置
  local candidates=(
    "$root_dir/scripts/.venv"
    "$root_dir/.venv"
    "$HOME/.venvs/advanced-ml-classification-skill"
  )

  local item
  for item in "${candidates[@]}"; do
    if [[ -x "$item/bin/python" ]]; then
      echo "$item"
      return 0
    fi
  done

  # 3) 未找到则自动创建默认虚拟环境
  python3 -m venv "$default_venv"
  echo "$default_venv"
}

activate_venv() {
  local venv_path="$1"
  # shellcheck disable=SC1090
  source "$venv_path/bin/activate"
}

ensure_requirements() {
  local requirements_file="$1"
  local venv_path="$2"

  local stamp_file="$venv_path/.requirements.sha1"
  local current_sha
  current_sha="$(shasum "$requirements_file" | awk '{print $1}')"

  if [[ -f "$stamp_file" ]] && [[ "$(cat "$stamp_file")" == "$current_sha" ]]; then
    return 0
  fi

  python -m pip install --disable-pip-version-check -q -r "$requirements_file"
  echo "$current_sha" > "$stamp_file"
}
