---
name: AdvancedMLClassificationSkill
description: 自动化完成工业级机器学习预测任务：支持分类建模、多模型时间序列预测（含 Prophet 可选）以及多模型回归预测，输出指标对比、可视化和新手友好解读。
---

# AdvancedMLClassificationSkill

## 输入参数

- `data_path: str`（必填）CSV 数据集路径
- `target_col: str`（必填）预测目标列名
- `algorithms: list[str]`（可选）默认 `[
  "逻辑回归", "决策树", "随机森林", "XGBoost", "LightGBM"
]`
- `test_size: float`（可选）默认 `0.2`
- `random_state: int`（可选）默认 `42`

## 输出结构

- `accuracy_results: dict[str, float|None]`
- `interpretation: str`
- `generated_codes: dict[str, str]`
- `visualization_data: dict`

## 关键流程

1. 自动预处理（缺失值、类别编码、数值标准化）
2. 按算法生成训练代码（优先 `code-davinci-002`，失败回退本地模板）
3. 执行算法代码并统计准确率（失败时返回具体错误）
4. 可选交叉验证（`StratifiedKFold`/`KFold`/`RepeatedStratifiedKFold`）
5. 可选参数搜索（`GridSearchCV`/`RandomizedSearchCV`）
6. 生成置换特征重要性排序（默认对最佳算法）
7. 生成新手友好中文解读（优先 `gpt-3.5-turbo`）
8. 输出可视化数据（柱状图/折线图）

## 最小可行运行（推荐）

```bash
cd /Users/bamboo/skills/advanced-ml-classification-skill
./scripts/run_demo.sh
```

脚本会自动：

- 优先使用当前已激活虚拟环境（`VIRTUAL_ENV`）
- 否则复用已有环境（按顺序查找 `scripts/.venv`、`scripts/venv`、`scripts/env`、`./.venv`、`./venv`、`./env`）
- 都没有时自动创建 `scripts/.venv`
- 默认安装 `scripts/requirements.txt`

## 常用命令

### 1) 运行 Demo

```bash
./scripts/run_demo.sh
```

指定数据集与目标列：

```bash
./scripts/run_demo.sh --dataset ./scripts/demo_binary.csv --target-col label
```

把额外参数透传给核心脚本（例如开启 CV/搜索）：

```bash
./scripts/run_demo.sh --enable-cv --enable-search
```

### 2) 环境体检

```bash
./scripts/doctor.sh
```

### 3) 时间序列任务（多模型）

```bash
cd /Users/bamboo/skills/advanced-ml-classification-skill/scripts
source ./setup_env.sh
python time_series_forecast_skill.py \
  --data-path ./demo_timeseries.csv \
  --date-col date \
  --value-col sales \
  --horizon 14 \
  --models naive_last,seasonal_naive,drift,holt,exp_smoothing,arima,autoreg,prophet
```

可选模型：
- `naive_last`
- `seasonal_naive`
- `drift`
- `holt`
- `exp_smoothing`
- `arima`
- `autoreg`
- `prophet`

> 提示：`prophet` 是可选依赖。未安装时该模型会在结果中显示失败，但不会影响其它模型继续评估与预测。

### 4) 回归预测任务（多模型，非时间序列）

```bash
cd /Users/bamboo/skills/advanced-ml-classification-skill/scripts
source ./setup_env.sh
python regression_forecast_skill.py \
  --data-path ./demo_regression.csv \
  --target-col target \
  --models linear_regression,random_forest,xgboost,lightgbm,elasticnet,svr,knn
```

可选模型：
- `linear_regression`
- `random_forest`
- `xgboost`
- `lightgbm`
- `elasticnet`
- `svr`
- `knn`

### 5) 可选依赖安装（复用现有虚拟环境）

安装 Prophet：

```bash
./scripts/install_optional.sh --prophet
```

安装全部可选依赖（当前等同于 Prophet）：

```bash
./scripts/install_optional.sh --all
```

> 脚本会优先复用当前已激活环境（或已有 venv），并在同一环境内安装；已安装则自动跳过。

### 6) 启动前端

```bash
./one_click_start.sh
```

自定义地址和端口（参数方式，不依赖环境变量）：

```bash
./one_click_start.sh --host 127.0.0.1 --port 8501
```

## 可选：跳过重复安装依赖

如果你已确认依赖都在当前环境中，可加 `--skip-install`：

```bash
./scripts/run_demo.sh --skip-install
./scripts/doctor.sh --skip-install
./one_click_start.sh --skip-install
```

## 手动调用核心脚本（可选）

```bash
cd /Users/bamboo/skills/advanced-ml-classification-skill/scripts
source ./setup_env.sh
python advanced_ml_skill.py --data-path ./demo_complex.csv --target-col target_label
```
