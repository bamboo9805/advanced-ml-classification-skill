# Advanced ML Classification Skill

一个可复用的「AI 分类预测」技能仓库：
- 自动预处理（缺失值、编码、标准化）
- 多算法对比（逻辑回归 / 决策树 / 随机森林 / XGBoost / LightGBM）
- 可选交叉验证与参数搜索
- 可选特征重要性排序（Permutation Importance）
- 输出中文结果解读 + 可视化数据

---

## 1. 环境准备

```bash
cd scripts
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> 如需使用 XGBoost / LightGBM，请确保相关依赖可安装。

---

## 2. 命令行快速运行

### 2.1 最小可跑示例

```bash
python advanced_ml_skill.py \
  --data-path ./demo.csv \
  --target-col label
```

### 2.2 开启交叉验证 + 参数搜索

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

---

## 3. Web 可视化（Streamlit）

```bash
cd scripts
source .venv/bin/activate
streamlit run app.py
```

打开浏览器后可：
- 上传 CSV 或填写本地路径
- 勾选交叉验证 / 参数搜索
- 查看准确率表格、柱状图、趋势图、特征重要性和中文解读

---

## 4. 关键输入参数

- `data_path`（必填）：CSV 文件路径
- `target_col`（必填）：目标列名
- `algorithms`（可选）：算法列表
- `test_size`（可选，默认 `0.2`）
- `random_state`（可选，默认 `42`）
- `--enable-cv` / `cv_options`：交叉验证开关与配置
- `--enable-search` / `search_options`：参数搜索开关与配置
- `feature_importance_enabled`：是否计算特征重要性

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
    ├── app.py
    ├── requirements.txt
    ├── run_demo.sh
    ├── generate_complex_demo.py
    └── demo*.csv
```

---

## 6. OpenClaw 技能说明

本仓库也可作为 OpenClaw Skill 使用，核心定义见：
- `SKILL.md`
- `skill_definition.json`

如果你希望发布到 ClawHub，建议先本地验证 CLI 和 Streamlit 都可运行，再打版本标签发布。
