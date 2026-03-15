#!/usr/bin/env python3
"""Streamlit 前端：分类 + 时间序列 + 回归预测三模式工作台。"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from advanced_ml_skill import AdvancedMLClassificationSkill
from regression_forecast_skill import run_skill as run_regression_skill
from time_series_forecast_skill import run_skill as run_timeseries_skill

TIME_SERIES_MODEL_OPTIONS = [
    "naive_last",
    "seasonal_naive",
    "drift",
    "holt",
    "exp_smoothing",
    "arima",
    "autoreg",
    "prophet",
]

REGRESSION_MODEL_OPTIONS = [
    "linear_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "elasticnet",
    "svr",
    "knn",
]


st.set_page_config(page_title="AI预测工作台", page_icon="📊", layout="wide")
st.title("📊 AI预测工作台")
st.caption("分类建模 + 时间序列预测 + 回归预测，一站式实验与可视化")
st.info("默认纯本地运行：无需配置任何环境变量。仅在你想启用大模型代码增强时，再填写可选 API Key。")


# ---------- shared helpers ----------
def persist_uploaded_csv(uploaded_file) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(uploaded_file.getvalue())
        return str(Path(tmp.name))


def safe_mean(nums: list[float]) -> float:
    return sum(nums) / len(nums) if nums else 0.0


def render_error_panel(errors: Dict[str, str]) -> None:
    if not errors:
        return
    st.error("部分算法执行失败，已展示可用结果。")
    with st.expander("查看详细报错"):
        for name, msg in errors.items():
            st.markdown(f"**{name}**")
            st.code(msg)


# ---------- sidebar ----------
with st.sidebar:
    st.header("任务模式")
    task_mode = st.radio("选择任务", options=["分类建模", "时间序列预测", "回归预测"], index=0)

    st.divider()
    st.header("数据输入")
    uploaded_file = st.file_uploader("上传 CSV", type=["csv"])
    manual_path = st.text_input("或输入本地 CSV 路径", value="")

    if task_mode == "分类建模":
        st.caption("分类 demo：./demo.csv | ./demo_binary.csv | ./demo_multiclass.csv | ./demo_complex.csv")

        with st.expander("基础参数", expanded=True):
            target_col = st.text_input("目标列名", value="label")
            algorithms = st.multiselect(
                "选择算法",
                options=AdvancedMLClassificationSkill.DEFAULT_ALGORITHMS,
                default=AdvancedMLClassificationSkill.DEFAULT_ALGORITHMS,
            )
            test_size = st.slider("测试集比例", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
            random_state = st.number_input("随机种子", min_value=0, max_value=99999, value=42, step=1)

        with st.expander("交叉验证", expanded=False):
            enable_cv = st.checkbox("启用交叉验证", value=False)
            cv_method = st.selectbox(
                "交叉验证方式",
                options=["StratifiedKFold", "KFold", "RepeatedStratifiedKFold"],
                index=0,
                disabled=not enable_cv,
            )
            cv_folds = st.slider("CV 折数", min_value=2, max_value=10, value=5, disabled=not enable_cv)
            cv_repeats = st.slider(
                "重复次数（RepeatedStratifiedKFold）",
                min_value=1,
                max_value=6,
                value=2,
                disabled=(not enable_cv or cv_method != "RepeatedStratifiedKFold"),
            )
            cv_scoring = st.selectbox(
                "CV 评分指标",
                options=["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"],
                index=0,
                disabled=not enable_cv,
            )

        with st.expander("参数搜索", expanded=False):
            enable_search = st.checkbox("启用参数搜索", value=False)
            search_method = st.selectbox(
                "搜索方式",
                options=["GridSearchCV", "RandomizedSearchCV"],
                index=0,
                disabled=not enable_search,
            )
            search_cv = st.slider("搜索 CV 折数", min_value=2, max_value=8, value=3, disabled=not enable_search)
            search_n_iter = st.slider(
                "随机搜索迭代次数",
                min_value=5,
                max_value=80,
                value=20,
                disabled=(not enable_search or search_method != "RandomizedSearchCV"),
            )
            search_scoring = st.selectbox(
                "搜索评分指标",
                options=["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"],
                index=0,
                disabled=not enable_search,
            )

        with st.expander("高级选项", expanded=False):
            feature_importance_enabled = st.checkbox("计算特征重要性排序", value=True)
            openai_api_key = st.text_input(
                "可选 API Key（仅启用大模型代码增强时填写）",
                type="password",
                help="留空时走纯本地模板，不需要任何环境变量。",
            )

    elif task_mode == "时间序列预测":
        st.caption("时间序列 demo：./demo_timeseries.csv")
        with st.expander("时间序列参数", expanded=True):
            date_col = st.text_input("日期列名", value="date")
            value_col = st.text_input("数值列名", value="sales")
            horizon = st.slider("预测步数", min_value=3, max_value=90, value=14, step=1)
            freq = st.selectbox("频率", options=["D", "W", "M"], index=0)
            ts_test_size = st.slider("回测窗口", min_value=3, max_value=60, value=14, step=1)
            season_length = st.slider("季节长度", min_value=2, max_value=30, value=7, step=1)
            ts_models = st.multiselect(
                "时间序列模型",
                options=TIME_SERIES_MODEL_OPTIONS,
                default=TIME_SERIES_MODEL_OPTIONS,
                help="可多选，建议先保留默认全选。若未安装 prophet，会在结果中显示该模型失败，但不影响其它模型。",
            )
    else:
        st.caption("回归 demo：./scripts/demo_regression.csv")
        with st.expander("回归参数", expanded=True):
            reg_target_col = st.text_input("目标列名（数值）", value="target")
            reg_test_size = st.slider("测试集比例", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
            reg_random_state = st.number_input("随机种子", min_value=0, max_value=99999, value=42, step=1)
            reg_models = st.multiselect(
                "回归模型",
                options=REGRESSION_MODEL_OPTIONS,
                default=REGRESSION_MODEL_OPTIONS,
                help="可多选。若部分模型依赖缺失，仅该模型失败，不影响其它模型。",
            )

run_clicked = st.button("🚀 开始运行", type="primary")


if run_clicked:
    if uploaded_file is None and not manual_path.strip():
        st.error("请先上传 CSV 或填写本地路径。")
        st.stop()

    data_path = manual_path.strip() if manual_path.strip() else persist_uploaded_csv(uploaded_file)

    if task_mode == "分类建模":
        if not target_col.strip():
            st.error("请填写目标列名。")
            st.stop()

        try:
            skill = AdvancedMLClassificationSkill(
                data_path=data_path,
                target_col=target_col.strip(),
                algorithms=algorithms,
                test_size=test_size,
                random_state=int(random_state),
                openai_api_key=openai_api_key.strip() or None,
                cv_options={
                    "enabled": enable_cv,
                    "method": cv_method,
                    "folds": cv_folds,
                    "repeats": cv_repeats,
                    "scoring": cv_scoring,
                },
                search_options={
                    "enabled": enable_search,
                    "method": search_method,
                    "cv": search_cv,
                    "n_iter": search_n_iter,
                    "scoring": search_scoring,
                },
                feature_importance_enabled=feature_importance_enabled,
            )

            with st.spinner("分类模型训练中，请稍候..."):
                result = skill.run()

            st.success("分类任务完成")

            valid_scores = [v for v in result["accuracy_results"].values() if isinstance(v, float)]
            best_algo = max(result["accuracy_results"], key=lambda k: result["accuracy_results"][k] or -1)
            best_score = result["accuracy_results"][best_algo]

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("最佳算法", best_algo)
            col2.metric("最佳准确率", f"{best_score:.4f}" if isinstance(best_score, float) else "-")
            col3.metric("平均准确率", f"{safe_mean(valid_scores):.4f}" if valid_scores else "-")
            col4.metric("成功算法数", f"{len(valid_scores)}/{len(result['accuracy_results'])}")

            render_error_panel(skill.execution_errors)

            rows = []
            for algo, score in result["accuracy_results"].items():
                cv_score = result.get("cv_results", {}).get(algo)
                search_info = result.get("search_results", {}).get(algo, {})
                rows.append(
                    {
                        "算法": algo,
                        "测试集准确率": f"{score:.4f}" if isinstance(score, float) else "失败",
                        "CV 平均分": f"{cv_score:.4f}" if isinstance(cv_score, float) else "-",
                        "搜索最优分": (
                            f"{search_info.get('best_score'):.4f}"
                            if isinstance(search_info.get("best_score"), float)
                            else "-"
                        ),
                    }
                )
            st.subheader("算法结果总览")
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

            vis = result["visualization_data"]
            c1, c2 = st.columns(2)

            with c1:
                bar_fig = go.Figure(
                    data=[
                        go.Bar(
                            x=vis["algorithms"],
                            y=vis["accuracies"],
                            text=[f"{value:.4f}" for value in vis["accuracies"]],
                            textposition="auto",
                            marker_color="#1f77b4",
                            name="测试集准确率",
                        )
                    ]
                )
                bar_fig.update_layout(title="准确率柱状对比", xaxis_title="算法", yaxis_title="准确率")
                st.plotly_chart(bar_fig, use_container_width=True)

            with c2:
                line_fig = go.Figure()
                line_fig.add_trace(
                    go.Scatter(
                        x=vis["algorithms"],
                        y=vis["accuracies"],
                        mode="lines+markers",
                        line={"color": "#ff7f0e", "width": 3},
                        name="测试集准确率",
                    )
                )
                if enable_cv and any(isinstance(v, float) for v in vis.get("cv_scores", [])):
                    line_fig.add_trace(
                        go.Scatter(
                            x=vis["algorithms"],
                            y=vis.get("cv_scores", []),
                            mode="lines+markers",
                            line={"color": "#2ca02c", "width": 2, "dash": "dash"},
                            name="CV 平均分",
                        )
                    )
                line_fig.update_layout(title="分数趋势", xaxis_title="算法", yaxis_title="分数")
                st.plotly_chart(line_fig, use_container_width=True)

            feature_info = result.get("feature_importance") or {}
            feature_items = feature_info.get("items") or []
            if feature_items:
                st.subheader(f"特征重要性（{feature_info.get('algorithm', 'N/A')}）")
                top_n = st.slider("展示前 N 个特征", min_value=5, max_value=30, value=12, step=1)
                fi_df = pd.DataFrame(feature_items[:top_n])
                st.dataframe(fi_df, use_container_width=True)

            st.subheader("业务解读")
            st.write(result["interpretation"])

            with st.expander("查看生成的训练代码"):
                for algo_name, code in result["generated_codes"].items():
                    st.markdown(f"**{algo_name}**")
                    st.code(code, language="python")

        except Exception as exc:
            st.error("分类任务执行失败")
            st.exception(exc)

    elif task_mode == "时间序列预测":
        if not date_col.strip() or not value_col.strip():
            st.error("请填写日期列和值列。")
            st.stop()

        if not ts_models:
            st.error("请至少选择一个时间序列模型。")
            st.stop()

        try:
            with st.spinner("时间序列预测中，请稍候..."):
                ts_result = run_timeseries_skill(
                    {
                        "data_path": data_path,
                        "date_col": date_col.strip(),
                        "value_col": value_col.strip(),
                        "horizon": int(horizon),
                        "freq": freq,
                        "test_size": int(ts_test_size),
                        "models": ts_models,
                        "season_length": int(season_length),
                    }
                )

            st.success("时间序列任务完成")

            best_metrics = ts_result.get("best_metrics", {})
            best_model = ts_result.get("best_label") or ts_result.get("best_model", "-")
            ok_models = [m for m in ts_result.get("model_results", []) if m.get("status") == "ok"]

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("最佳模型", best_model)
            col2.metric("MAE", best_metrics.get("mae", "-"))
            col3.metric("RMSE", best_metrics.get("rmse", "-"))
            mape_val = best_metrics.get("mape")
            col4.metric("MAPE", f"{mape_val}%" if mape_val is not None else "-")

            if ts_result.get("fallback_used"):
                st.warning(ts_result.get("message", "已启用 fallback 模型"))
            else:
                st.info(ts_result.get("message", "预测完成"))

            st.caption(f"成功模型数：{len(ok_models)}/{len(ts_result.get('model_results', []))}")

            model_rows = []
            for item in ts_result.get("model_results", []):
                metrics = item.get("metrics") or {}
                model_rows.append(
                    {
                        "模型": item.get("label") or item.get("model"),
                        "状态": item.get("status"),
                        "MAE": metrics.get("mae", "-"),
                        "RMSE": metrics.get("rmse", "-"),
                        "MAPE": metrics.get("mape", "-"),
                        "SMAPE": metrics.get("smape", "-"),
                        "备注": item.get("message", ""),
                    }
                )

            if model_rows:
                st.subheader("模型对比结果")
                st.dataframe(pd.DataFrame(model_rows), use_container_width=True)

            render_error_panel(ts_result.get("errors", {}))

            history_df = pd.DataFrame(ts_result.get("history_tail", []))
            forecast_df = pd.DataFrame(ts_result.get("forecast", []))

            if not history_df.empty and "date" in history_df.columns:
                history_df["date"] = pd.to_datetime(history_df["date"])
            if not forecast_df.empty and "date" in forecast_df.columns:
                forecast_df["date"] = pd.to_datetime(forecast_df["date"])

            if not history_df.empty and not forecast_df.empty:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=history_df["date"],
                        y=history_df["value"],
                        mode="lines",
                        name="历史值",
                        line={"color": "#1f77b4", "width": 2},
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=forecast_df["date"],
                        y=forecast_df["prediction"],
                        mode="lines+markers",
                        name="预测值",
                        line={"color": "#ff7f0e", "width": 2, "dash": "dash"},
                    )
                )
                fig.update_layout(title="时间序列预测结果", xaxis_title="日期", yaxis_title="数值")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("未来预测明细")
            st.dataframe(forecast_df, use_container_width=True)

        except Exception as exc:
            st.error("时间序列任务执行失败")
            st.exception(exc)

    else:
        if not reg_target_col.strip():
            st.error("请填写回归目标列。")
            st.stop()

        if not reg_models:
            st.error("请至少选择一个回归模型。")
            st.stop()

        try:
            with st.spinner("回归预测中，请稍候..."):
                reg_result = run_regression_skill(
                    {
                        "data_path": data_path,
                        "target_col": reg_target_col.strip(),
                        "test_size": float(reg_test_size),
                        "random_state": int(reg_random_state),
                        "models": reg_models,
                    }
                )

            st.success("回归任务完成")

            best_metrics = reg_result.get("best_metrics", {})
            best_model = reg_result.get("best_label") or reg_result.get("best_model", "-")
            ok_models = [m for m in reg_result.get("model_results", []) if m.get("status") == "ok"]

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("最佳模型", best_model)
            col2.metric("MAE", best_metrics.get("mae", "-"))
            col3.metric("RMSE", best_metrics.get("rmse", "-"))
            col4.metric("R²", best_metrics.get("r2", "-"))

            st.caption(f"成功模型数：{len(ok_models)}/{len(reg_result.get('model_results', []))}")

            model_rows = []
            for item in reg_result.get("model_results", []):
                metrics = item.get("metrics") or {}
                model_rows.append(
                    {
                        "模型": item.get("label") or item.get("model"),
                        "状态": item.get("status"),
                        "MAE": metrics.get("mae", "-"),
                        "RMSE": metrics.get("rmse", "-"),
                        "R²": metrics.get("r2", "-"),
                        "MAPE": metrics.get("mape", "-"),
                        "备注": item.get("message", ""),
                    }
                )

            if model_rows:
                st.subheader("回归模型对比结果")
                st.dataframe(pd.DataFrame(model_rows), use_container_width=True)

            render_error_panel(reg_result.get("errors", {}))

            pred_df = pd.DataFrame(reg_result.get("prediction_table", []))
            if not pred_df.empty:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=pred_df["actual"],
                        y=pred_df["prediction"],
                        mode="markers",
                        name="预测散点",
                        marker={"size": 7, "opacity": 0.7, "color": "#1f77b4"},
                    )
                )
                if len(pred_df) >= 2:
                    min_v = float(min(pred_df["actual"].min(), pred_df["prediction"].min()))
                    max_v = float(max(pred_df["actual"].max(), pred_df["prediction"].max()))
                    fig.add_trace(
                        go.Scatter(
                            x=[min_v, max_v],
                            y=[min_v, max_v],
                            mode="lines",
                            name="理想线 y=x",
                            line={"color": "#ff7f0e", "dash": "dash"},
                        )
                    )
                fig.update_layout(title="回归预测：真实值 vs 预测值", xaxis_title="真实值", yaxis_title="预测值")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("预测明细（测试集）")
            st.dataframe(pred_df, use_container_width=True)

        except Exception as exc:
            st.error("回归任务执行失败")
            st.exception(exc)
