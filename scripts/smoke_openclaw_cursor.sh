#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS_DIR="$ROOT_DIR/scripts"
export PATH="$HOME/.local/bin:$PATH"

PASS=0
FAIL=0
WARN=0

log_pass() { echo "[PASS] $1"; PASS=$((PASS+1)); }
log_fail() { echo "[FAIL] $1"; FAIL=$((FAIL+1)); }
log_warn() { echo "[WARN] $1"; WARN=$((WARN+1)); }

run_cmd() {
  local name="$1"
  shift
  if "$@"; then
    log_pass "$name"
  else
    log_fail "$name"
  fi
}

echo "=== Smoke Test: OpenClaw x Cursor CLI x advanced-ml-classification-skill ==="
echo "Workspace: $ROOT_DIR"
echo

# 1) 基础版本检查
run_cmd "openclaw --version" openclaw --version >/dev/null
run_cmd "cursor --version" cursor --version >/dev/null
run_cmd "agent --version" agent --version >/dev/null

# 2) agent 登录状态（允许未登录）
AGENT_STATUS_CODE=0
AGENT_STATUS_OUT="$(python3 - <<'PY'
import os, subprocess, sys
env = os.environ.copy()
env['PATH'] = os.path.expanduser('~/.local/bin') + ':' + env.get('PATH', '')
try:
    p = subprocess.run(['agent', 'status'], capture_output=True, text=True, timeout=8, env=env)
    out = ((p.stdout or '') + (p.stderr or '')).strip()
    print(out)
    if 'Not logged in' in out or 'not logged in' in out.lower():
        sys.exit(10)
    if p.returncode == 0:
        sys.exit(0)
    sys.exit(11)
except subprocess.TimeoutExpired:
    print('agent status timeout')
    sys.exit(12)
except FileNotFoundError:
    print('agent command not found')
    sys.exit(13)
PY
)"
AGENT_STATUS_CODE=$?

if [[ "$AGENT_STATUS_CODE" -eq 0 ]]; then
  log_pass "agent status（已登录）"
elif [[ "$AGENT_STATUS_CODE" -eq 10 ]]; then
  log_warn "agent status（未登录，跳过需要鉴权的交互项）"
else
  log_warn "agent status 异常（code=${AGENT_STATUS_CODE}）：${AGENT_STATUS_OUT}"
fi

# 3) 运行分类 demo（依赖当前 venv）
if (cd "$ROOT_DIR" && ./scripts/run_demo.sh --skip-install >/tmp/smoke_run_demo.log 2>&1); then
  log_pass "run_demo.sh --skip-install"
else
  log_fail "run_demo.sh --skip-install（日志: /tmp/smoke_run_demo.log）"
fi

# 4) 时间序列（含 prophet）
if bash -lc "cd '$SCRIPTS_DIR' && source ./setup_env.sh --skip-install && python time_series_forecast_skill.py --data-path ./demo_timeseries.csv --date-col date --value-col sales --horizon 5 --models naive_last,prophet > /tmp/smoke_ts.json"; then
  if python3 - <<'PY'
import json
p='/tmp/smoke_ts.json'
with open(p,'r',encoding='utf-8') as f:
    d=json.load(f)
assert 'best_model' in d
rows=d.get('model_results',[])
assert isinstance(rows,list) and len(rows)>=1
ok=[r for r in rows if r.get('status')=='ok']
assert len(ok)>=1
print('ok')
PY
  then
    log_pass "time_series_forecast_skill.py（naive_last+prophet）"
  else
    log_fail "time_series 结果校验失败（文件: /tmp/smoke_ts.json）"
  fi
else
  log_fail "time_series 命令执行失败（文件: /tmp/smoke_ts.json）"
fi

# 5) 回归预测
if bash -lc "cd '$SCRIPTS_DIR' && source ./setup_env.sh --skip-install && python regression_forecast_skill.py --data-path ./demo_regression.csv --target-col target --models linear_regression,random_forest,xgboost > /tmp/smoke_reg.json"; then
  if python3 - <<'PY'
import json
p='/tmp/smoke_reg.json'
with open(p,'r',encoding='utf-8') as f:
    d=json.load(f)
assert 'best_model' in d
m=d.get('best_metrics',{})
assert 'rmse' in m and 'mae' in m
rows=d.get('model_results',[])
assert isinstance(rows,list) and len(rows)>=1
print('ok')
PY
  then
    log_pass "regression_forecast_skill.py（linear_regression+random_forest+xgboost）"
  else
    log_fail "regression 结果校验失败（文件: /tmp/smoke_reg.json）"
  fi
else
  log_fail "regression 命令执行失败（文件: /tmp/smoke_reg.json）"
fi

echo
echo "=== Smoke Summary ==="
echo "PASS=$PASS  WARN=$WARN  FAIL=$FAIL"

if [[ "$FAIL" -gt 0 ]]; then
  exit 1
fi
exit 0
