# Advanced ML Classification Skill

一个可复用的「AI 预测」技能仓库，包含两类任务：

1) **分类建模（Classification）**
- 自动预处理（缺失值、编码、标准化）
- 多算法对比（逻辑回归 / 决策树 / 随机森林 / XGBoost / LightGBM）
- 可选交叉验证、参数搜索、特征重要性
- 输出中文结果解读 + 可视化数据

2) **时间序列预测（Time Series Forecasting）**
- 输入 `date_col + value_col` 做单变量预测
- 优先使用 `statsmodels`（ExponentialSmoothing）
- 若依赖缺失或拟合失败，自动回退线性趋势模型并给清晰提示

---

## 1. 环境准备（已做减法）

推荐直接一键启动，不需要你手动折腾环境变量：

```bash
./one_click_start.sh
```

启动脚本会自动：
1. 优先复用当前已激活虚拟环境（`$VIRTUAL_ENV`）
2. 否则自动寻找仓库已有 `.venv`
3. 都没有时自动创建 `scripts/.venv`
4. 仅在 `requirements.txt` 变更时才重新安装依赖

> 说明：
> - 默认纯本地运行，不需要配置任何环境变量。
> - `xgboost` / `lightgbm` / `statsmodels` 在部分系统可能需要额外编译依赖。
> - 即使 `statsmodels` 不可用，时间序列模块也会回退并继续输出预测结果。

---

## 2. 命令行使用

### 2.1 分类建模（最小示例）

```bash
python advanced_ml_skill.py \
  --data-path ./demo.csv \
  --target-col label
```

### 2.2 分类建模（开启 CV + 参数搜索）

```bash
python advanced_ml_skill.py \
  --data-path ./demo_complex.csv \
  --target-col target_label \
  --enable-cv \
  --cv-method StratifiedKFold \
  --cv-folds 5 \
  --enable-search \
  --search-method GridSearchCV
```

### 2.3 时间序列预测（新增）

```bash
python time_series_forecast_skill.py \
  --data-path ./demo_timeseries.csv \
  --date-col date \
  --value-col sales \
  --horizon 14 \
  --freq D \
  --test-size 14
```

输出包含：
- 模型名称（是否 fallback）
- MAE / RMSE / MAPE
- 历史序列尾部数据
- 未来预测点明细

---

## 3. Web 可视化（Streamlit）

最简单：

```bash
./one_click_start.sh
```

自定义端口（不需要环境变量）：

```bash
./one_click_start.sh --port 18501 --host 0.0.0.0
```

新版 UI 特性：
- 任务模式切换：`分类建模` / `时间序列预测`
- 指标卡片（最佳准确率、平均准确率、MAE/RMSE/MAPE 等）
- 参数区分组（基础参数 / 交叉验证 / 参数搜索 / 高级选项）
- 友好错误展示（可展开查看详细报错）

---

## 4. 核心参数

### 分类
- `data_path`（必填）：CSV 文件路径
- `target_col`（必填）：目标列名
- `algorithms`（可选）：算法列表
- `test_size`（默认 `0.2`）
- `random_state`（默认 `42`）
- `cv_options`：交叉验证配置
- `search_options`：参数搜索配置
- `feature_importance_enabled`：是否计算特征重要性

### 时间序列
- `data_path`（必填）：CSV 文件路径
- `date_col`（必填）：日期列名
- `value_col`（必填）：数值列名
- `horizon`（默认 `14`）：预测未来步数
- `freq`（默认 `D`）：频率（D/W/M）
- `test_size`（默认 `14`）：回测窗口大小

---

## 5. 项目结构

```text
.
├── SKILL.md
├── skill_definition.json
├── one_click_start.sh
├── 一键启动AI平台.command
└── scripts/
    ├── advanced_ml_skill.py
    ├── time_series_forecast_skill.py   # 新增
    ├── app.py                          # UI 升级
    ├── requirements.txt
    ├── run_demo.sh
    ├── generate_complex_demo.py
    ├── demo_timeseries.csv             # 新增
    └── demo*.csv
```

---

## 6. OpenClaw 技能说明

本仓库可作为 OpenClaw Skill 使用，核心定义见：
- `SKILL.md`
- `skill_definition.json`

建议发布到 ClawHub 前至少执行：
1. 分类 CLI 一次
2. 时间序列 CLI 一次
3. Streamlit 页面可启动验证一次
