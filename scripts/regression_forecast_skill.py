#!/usr/bin/env python3
"""Regression forecast skill (multi-model).

面向“非时间序列预测”场景：
- 输入 CSV + 数值目标列
- 自动做特征预处理
- 多模型并行评估（单模型失败不影响全局）
- 输出最优模型、指标对比与预测明细
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

REGRESSION_MODELS: List[str] = [
    "linear_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "elasticnet",
    "svr",
    "knn",
]

MODEL_LABELS: Dict[str, str] = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest Regressor",
    "xgboost": "XGBoost Regressor",
    "lightgbm": "LightGBM Regressor",
    "elasticnet": "ElasticNet",
    "svr": "SVR (RBF)",
    "knn": "KNN Regressor",
}

MODEL_ALIASES: Dict[str, str] = {
    "linear": "linear_regression",
    "linear_regression": "linear_regression",
    "lr": "linear_regression",
    "random_forest": "random_forest",
    "rf": "random_forest",
    "xgboost": "xgboost",
    "xgb": "xgboost",
    "lightgbm": "lightgbm",
    "lgbm": "lightgbm",
    "elasticnet": "elasticnet",
    "en": "elasticnet",
    "svr": "svr",
    "knn": "knn",
}


class RegressionForecastSkill:
    def __init__(
        self,
        data_path: str,
        target_col: str,
        test_size: float = 0.2,
        random_state: int = 42,
        models: Optional[List[str]] = None,
    ) -> None:
        if not 0.05 <= test_size <= 0.8:
            raise ValueError("test_size 必须在 [0.05, 0.8] 区间")

        self.data_path = data_path
        self.target_col = target_col
        self.test_size = test_size
        self.random_state = random_state
        self.models = self._normalize_models(models or REGRESSION_MODELS)

    def _normalize_models(self, models: List[str]) -> List[str]:
        normalized: List[str] = []
        for item in models:
            key = str(item).strip().lower().replace("-", "_")
            canonical = MODEL_ALIASES.get(key)
            if canonical and canonical not in normalized:
                normalized.append(canonical)

        if not normalized:
            normalized = ["linear_regression"]

        if "linear_regression" not in normalized:
            normalized.append("linear_regression")

        return normalized

    def _load_xy(self) -> tuple[pd.DataFrame, pd.Series]:
        df = pd.read_csv(self.data_path)
        if self.target_col not in df.columns:
            raise KeyError(f"target_col 不存在: {self.target_col}")

        y = pd.to_numeric(df[self.target_col], errors="coerce")
        X = df.drop(columns=[self.target_col])

        if X.shape[1] == 0:
            raise ValueError("特征列为空，至少需要 1 列特征")

        mask = y.notna()
        X = X.loc[mask].copy()
        y = y.loc[mask].copy()

        if len(y) < 20:
            raise ValueError(f"有效样本太少（当前 {len(y)}），建议至少 20 条")

        return X, y

    def _build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in X.columns if c not in num_cols]

        transformers = []
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    num_cols,
                )
            )

        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    cat_cols,
                )
            )

        if not transformers:
            raise ValueError("没有可用特征列")

        return ColumnTransformer(transformers=transformers)

    def _build_model(self, model_name: str):
        if model_name == "linear_regression":
            return LinearRegression()

        if model_name == "random_forest":
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(
                n_estimators=280,
                random_state=self.random_state,
                n_jobs=-1,
            )

        if model_name == "xgboost":
            from xgboost import XGBRegressor

            return XGBRegressor(
                n_estimators=320,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=self.random_state,
                tree_method="hist",
                objective="reg:squarederror",
            )

        if model_name == "lightgbm":
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=320,
                learning_rate=0.05,
                num_leaves=31,
                random_state=self.random_state,
            )

        if model_name == "elasticnet":
            return ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=self.random_state, max_iter=5000)

        if model_name == "svr":
            return SVR(C=8.0, epsilon=0.1, kernel="rbf")

        if model_name == "knn":
            return KNeighborsRegressor(n_neighbors=8, weights="distance")

        raise ValueError(f"不支持的模型: {model_name}")

    @staticmethod
    def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
        denom = np.where(np.abs(y_true) < 1e-12, np.nan, np.abs(y_true))
        m = np.nanmean(np.abs((y_true - y_pred) / denom))
        if np.isnan(m) or np.isinf(m):
            return None
        return float(m * 100)

    def _calc_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        r2 = float(r2_score(y_true, y_pred))
        mape = self._safe_mape(y_true, y_pred)
        return {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
            "mape": round(mape, 4) if mape is not None else None,
        }

    def run(self) -> Dict[str, Any]:
        X, y = self._load_xy()
        preprocessor = self._build_preprocessor(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        model_results: List[Dict[str, Any]] = []
        predictions_cache: Dict[str, np.ndarray] = {}

        for model_name in self.models:
            try:
                estimator = self._build_model(model_name)
                pipe = Pipeline(
                    steps=[
                        ("preprocess", preprocessor),
                        ("model", estimator),
                    ]
                )
                pipe.fit(X_train, y_train)
                pred = pipe.predict(X_test)
                metrics = self._calc_metrics(y_test.values, pred)

                predictions_cache[model_name] = pred
                model_results.append(
                    {
                        "model": model_name,
                        "label": MODEL_LABELS.get(model_name, model_name),
                        "status": "ok",
                        "metrics": metrics,
                        "message": "ok",
                    }
                )
            except Exception as exc:
                model_results.append(
                    {
                        "model": model_name,
                        "label": MODEL_LABELS.get(model_name, model_name),
                        "status": "failed",
                        "metrics": None,
                        "message": str(exc),
                    }
                )

        success_rows = [r for r in model_results if r["status"] == "ok" and r["metrics"]]
        fallback_used = False

        if not success_rows:
            fallback_used = True
            estimator = LinearRegression()
            pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            metrics = self._calc_metrics(y_test.values, pred)

            predictions_cache["linear_regression"] = pred
            fallback_row = {
                "model": "linear_regression",
                "label": MODEL_LABELS["linear_regression"],
                "status": "ok",
                "metrics": metrics,
                "message": "所有模型失败，已回退到 Linear Regression",
            }
            model_results.append(fallback_row)
            success_rows = [fallback_row]

        best = min(success_rows, key=lambda x: x["metrics"]["rmse"])
        best_model = best["model"]
        best_pred = predictions_cache.get(best_model)
        if best_pred is None:
            raise RuntimeError("最佳模型预测结果缺失")

        pred_df = pd.DataFrame(
            {
                "actual": y_test.values.astype(float),
                "prediction": best_pred.astype(float),
            }
        )
        pred_df["residual"] = pred_df["actual"] - pred_df["prediction"]
        pred_df = pred_df.round(4)

        errors: Dict[str, str] = {}
        compact_results: List[Dict[str, Any]] = []
        for item in model_results:
            compact_results.append(
                {
                    "model": item["model"],
                    "label": item["label"],
                    "status": item["status"],
                    "metrics": item["metrics"],
                    "message": item["message"],
                }
            )
            if item["status"] != "ok":
                errors[item["model"]] = item["message"]

        return {
            "models": self.models,
            "best_model": best_model,
            "best_label": best["label"],
            "best_metrics": best["metrics"],
            "model_results": compact_results,
            "errors": errors,
            "fallback_used": fallback_used,
            "message": "回归模型对比完成",
            "prediction_table": pred_df.head(200).to_dict(orient="records"),
        }


def run_skill(params: Dict[str, Any]) -> Dict[str, Any]:
    runner = RegressionForecastSkill(
        data_path=params["data_path"],
        target_col=params["target_col"],
        test_size=float(params.get("test_size", 0.2)),
        random_state=int(params.get("random_state", 42)),
        models=params.get("models"),
    )
    return runner.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regression Forecast Skill (multi-model)")
    parser.add_argument("--data-path", required=True, help="CSV 路径")
    parser.add_argument("--target-col", required=True, help="目标列名（数值）")
    parser.add_argument("--test-size", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--models",
        default=",".join(REGRESSION_MODELS),
        help="模型列表，逗号分隔（linear_regression,random_forest,xgboost,lightgbm,elasticnet,svr,knn）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    result = run_skill(
        {
            "data_path": args.data_path,
            "target_col": args.target_col,
            "test_size": args.test_size,
            "random_state": args.random_state,
            "models": models,
        }
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
