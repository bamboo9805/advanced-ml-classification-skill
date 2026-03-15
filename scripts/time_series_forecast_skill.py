#!/usr/bin/env python3
"""Time series forecasting skill (multi-model).

支持单变量时间序列多模型对比：
- Naive Last
- Seasonal Naive
- Drift (线性漂移)
- Holt
- Exponential Smoothing
- ARIMA
- AutoReg
- Prophet (可选依赖)

输出：
- 每个模型的回测指标（MAE/RMSE/MAPE/SMAPE）
- 最优模型（默认按 RMSE 最小）
- 未来 horizon 预测值
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

TIME_SERIES_MODELS: List[str] = [
    "naive_last",
    "seasonal_naive",
    "drift",
    "holt",
    "exp_smoothing",
    "arima",
    "autoreg",
    "prophet",
]

MODEL_LABELS: Dict[str, str] = {
    "naive_last": "Naive Last",
    "seasonal_naive": "Seasonal Naive",
    "drift": "Drift",
    "holt": "Holt",
    "exp_smoothing": "Exponential Smoothing",
    "arima": "ARIMA(1,1,1)",
    "autoreg": "AutoReg(lag=7)",
    "prophet": "Prophet",
}

MODEL_ALIASES: Dict[str, str] = {
    "naive": "naive_last",
    "naive_last": "naive_last",
    "last": "naive_last",
    "seasonal": "seasonal_naive",
    "seasonal_naive": "seasonal_naive",
    "drift": "drift",
    "trend": "drift",
    "holt": "holt",
    "exp": "exp_smoothing",
    "exp_smoothing": "exp_smoothing",
    "exponentialsmoothing": "exp_smoothing",
    "arima": "arima",
    "autoreg": "autoreg",
    "ar": "autoreg",
    "prophet": "prophet",
}


class TimeSeriesForecastSkill:
    def __init__(
        self,
        data_path: str,
        date_col: str,
        value_col: str,
        horizon: int = 14,
        freq: str = "D",
        test_size: int = 14,
        models: Optional[List[str]] = None,
        season_length: int = 7,
    ) -> None:
        if horizon <= 0:
            raise ValueError("horizon 必须 > 0")
        if test_size <= 0:
            raise ValueError("test_size 必须 > 0")

        self.data_path = data_path
        self.date_col = date_col
        self.value_col = value_col
        self.horizon = horizon
        self.freq = freq
        self.test_size = test_size
        self.season_length = max(2, int(season_length))
        self.models = self._normalize_models(models or TIME_SERIES_MODELS)

    def _normalize_models(self, models: List[str]) -> List[str]:
        normalized: List[str] = []
        for item in models:
            key = str(item).strip().lower().replace("-", "_")
            canonical = MODEL_ALIASES.get(key)
            if canonical and canonical not in normalized:
                normalized.append(canonical)

        if not normalized:
            normalized = ["naive_last"]

        if "naive_last" not in normalized:
            # 保底模型，确保全部模型失败时仍可产出
            normalized.append("naive_last")

        return normalized

    def _load_series(self) -> pd.Series:
        df = pd.read_csv(self.data_path)
        if self.date_col not in df.columns:
            raise KeyError(f"date_col 不存在: {self.date_col}")
        if self.value_col not in df.columns:
            raise KeyError(f"value_col 不存在: {self.value_col}")

        work = df[[self.date_col, self.value_col]].copy()
        work[self.date_col] = pd.to_datetime(work[self.date_col], errors="coerce")
        work[self.value_col] = pd.to_numeric(work[self.value_col], errors="coerce")
        work = work.dropna(subset=[self.date_col, self.value_col]).sort_values(self.date_col)

        if work.empty:
            raise ValueError("有效时间序列为空，请检查日期列和值列")

        series = work.set_index(self.date_col)[self.value_col].asfreq(self.freq)
        series = series.interpolate(method="time").ffill().bfill()

        min_required = max(24, self.test_size + self.season_length + 2)
        if series.shape[0] < min_required:
            raise ValueError(f"样本点不足（当前 {series.shape[0]}），建议至少 {min_required} 条")

        return series

    @staticmethod
    def _safe_mape(y_true: pd.Series, y_pred: pd.Series) -> Optional[float]:
        base = y_true.replace(0, np.nan)
        m = np.nanmean(np.abs((y_true - y_pred) / base))
        if np.isnan(m) or np.isinf(m):
            return None
        return float(m * 100)

    @staticmethod
    def _safe_smape(y_true: pd.Series, y_pred: pd.Series) -> Optional[float]:
        denom = np.abs(y_true) + np.abs(y_pred)
        denom = denom.replace(0, np.nan)
        s = np.nanmean(2 * np.abs(y_pred - y_true) / denom)
        if np.isnan(s) or np.isinf(s):
            return None
        return float(s * 100)

    def _calc_metrics(self, y_true: pd.Series, y_pred: pd.Series) -> Dict[str, Optional[float]]:
        err = y_true - y_pred
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(np.square(err))))
        mape = self._safe_mape(y_true, y_pred)
        smape = self._safe_smape(y_true, y_pred)
        return {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 4) if mape is not None else None,
            "smape": round(smape, 4) if smape is not None else None,
        }

    def _future_index(self, train: pd.Series, steps: int) -> pd.DatetimeIndex:
        start = train.index[-1]
        return pd.date_range(start=start, periods=steps + 1, freq=train.index.freq)[1:]

    def _fit_naive_last(self, train: pd.Series, steps: int) -> pd.Series:
        idx = self._future_index(train, steps)
        return pd.Series([float(train.iloc[-1])] * steps, index=idx)

    def _fit_seasonal_naive(self, train: pd.Series, steps: int) -> pd.Series:
        idx = self._future_index(train, steps)
        season_len = min(self.season_length, max(2, len(train) // 2))
        season = train.iloc[-season_len:].values
        vals = [float(season[i % season_len]) for i in range(steps)]
        return pd.Series(vals, index=idx)

    def _fit_drift(self, train: pd.Series, steps: int) -> pd.Series:
        x = np.arange(len(train), dtype=float)
        y = train.values.astype(float)
        slope, intercept = np.polyfit(x, y, 1)
        x_future = np.arange(len(train), len(train) + steps, dtype=float)
        idx = self._future_index(train, steps)
        vals = slope * x_future + intercept
        return pd.Series(vals, index=idx)

    def _fit_holt(self, train: pd.Series, steps: int) -> pd.Series:
        from statsmodels.tsa.holtwinters import Holt

        fitted = Holt(train, damped_trend=True, initialization_method="estimated").fit(optimized=True)
        pred = fitted.forecast(steps)
        return pd.Series(pred.values, index=pred.index)

    def _fit_exp_smoothing(self, train: pd.Series, steps: int) -> pd.Series:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        seasonal_periods = self.season_length if len(train) >= self.season_length * 2 else None
        seasonal = "add" if seasonal_periods else None
        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            damped_trend=True,
            initialization_method="estimated",
        )
        fitted = model.fit(optimized=True)
        pred = fitted.forecast(steps)
        return pd.Series(pred.values, index=pred.index)

    def _fit_arima(self, train: pd.Series, steps: int) -> pd.Series:
        from statsmodels.tsa.arima.model import ARIMA

        fitted = ARIMA(train, order=(1, 1, 1)).fit()
        pred = fitted.forecast(steps=steps)
        return pd.Series(pred.values, index=self._future_index(train, steps))

    def _fit_autoreg(self, train: pd.Series, steps: int) -> pd.Series:
        from statsmodels.tsa.ar_model import AutoReg

        lag = min(max(3, self.season_length), max(3, len(train) // 3))
        fitted = AutoReg(train, lags=lag, old_names=False).fit()
        start = len(train)
        end = len(train) + steps - 1
        pred = fitted.predict(start=start, end=end, dynamic=False)
        return pd.Series(pred.values, index=self._future_index(train, steps))

    def _fit_prophet(self, train: pd.Series, steps: int) -> pd.Series:
        try:
            from prophet import Prophet
        except Exception as exc:  # pragma: no cover
            raise ImportError(f"prophet 未安装，请执行: pip install prophet。原始错误: {exc}")

        prophet_df = train.reset_index()
        prophet_df.columns = ["ds", "y"]
        model = Prophet(daily_seasonality=self.freq.upper().startswith("D"), weekly_seasonality=True)
        model.fit(prophet_df)

        future = model.make_future_dataframe(periods=steps, freq=self.freq)
        fcst = model.predict(future)
        tail = fcst.tail(steps)[["ds", "yhat"]]
        return pd.Series(tail["yhat"].values, index=pd.to_datetime(tail["ds"]).values)

    def _predict_with_model(self, model_name: str, train: pd.Series, steps: int) -> pd.Series:
        if model_name == "naive_last":
            return self._fit_naive_last(train, steps)
        if model_name == "seasonal_naive":
            return self._fit_seasonal_naive(train, steps)
        if model_name == "drift":
            return self._fit_drift(train, steps)
        if model_name == "holt":
            return self._fit_holt(train, steps)
        if model_name == "exp_smoothing":
            return self._fit_exp_smoothing(train, steps)
        if model_name == "arima":
            return self._fit_arima(train, steps)
        if model_name == "autoreg":
            return self._fit_autoreg(train, steps)
        if model_name == "prophet":
            return self._fit_prophet(train, steps)
        raise ValueError(f"未知模型: {model_name}")

    def _run_single_model(
        self,
        model_name: str,
        train: pd.Series,
        test: pd.Series,
        series: pd.Series,
    ) -> Dict[str, Any]:
        try:
            pred_test = self._predict_with_model(model_name, train, len(test)).reindex(test.index)
            pred_future = self._predict_with_model(model_name, series, self.horizon)
            metrics = self._calc_metrics(test, pred_test)
            return {
                "model": model_name,
                "label": MODEL_LABELS.get(model_name, model_name),
                "status": "ok",
                "metrics": metrics,
                "message": "ok",
                "forecast": pred_future,
            }
        except Exception as exc:
            return {
                "model": model_name,
                "label": MODEL_LABELS.get(model_name, model_name),
                "status": "failed",
                "metrics": None,
                "message": str(exc),
                "forecast": None,
            }

    def run(self) -> Dict[str, Any]:
        series = self._load_series()
        test_size = min(self.test_size, max(3, len(series) // 5))
        train, test = series.iloc[:-test_size], series.iloc[-test_size:]

        model_results: List[Dict[str, Any]] = []
        for model_name in self.models:
            model_results.append(self._run_single_model(model_name, train, test, series))

        success_rows = [item for item in model_results if item["status"] == "ok" and item["metrics"]]
        fallback_used = False

        if not success_rows:
            fallback_used = True
            force_row = self._run_single_model("naive_last", train, test, series)
            force_row["message"] = "所有模型失败，已强制回退 Naive Last"
            model_results.append(force_row)
            success_rows = [force_row] if force_row.get("status") == "ok" else []

        if not success_rows:
            raise RuntimeError("所有时间序列模型都失败，请检查数据与依赖")

        best = min(success_rows, key=lambda x: x["metrics"]["rmse"])
        best_forecast: pd.Series = best["forecast"]

        history_tail = (
            series.tail(60)
            .reset_index()
            .rename(columns={self.date_col: "date", self.value_col: "value"})
            .assign(date=lambda d: d.iloc[:, 0].dt.strftime("%Y-%m-%d"))
            .to_dict(orient="records")
        )

        forecast = (
            pd.DataFrame({"date": best_forecast.index, "prediction": best_forecast.values})
            .assign(
                date=lambda d: pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d"),
                prediction=lambda d: d["prediction"].round(4),
            )
            .to_dict(orient="records")
        )

        compact_results: List[Dict[str, Any]] = []
        errors: Dict[str, str] = {}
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
            "best_model": best["model"],
            "best_label": best["label"],
            "best_metrics": best["metrics"],
            "model_results": compact_results,
            "errors": errors,
            "fallback_used": fallback_used,
            "message": "时间序列模型对比完成",
            "history_tail": history_tail,
            "forecast": forecast,
        }


def run_skill(params: Dict[str, Any]) -> Dict[str, Any]:
    runner = TimeSeriesForecastSkill(
        data_path=params["data_path"],
        date_col=params["date_col"],
        value_col=params["value_col"],
        horizon=int(params.get("horizon", 14)),
        freq=str(params.get("freq", "D")),
        test_size=int(params.get("test_size", 14)),
        models=params.get("models"),
        season_length=int(params.get("season_length", 7)),
    )
    return runner.run()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Time Series Forecast Skill (multi-model)")
    parser.add_argument("--data-path", required=True, help="CSV 路径")
    parser.add_argument("--date-col", required=True, help="日期列名")
    parser.add_argument("--value-col", required=True, help="数值列名")
    parser.add_argument("--horizon", type=int, default=14, help="预测步数")
    parser.add_argument("--freq", default="D", help="时间频率，例如 D/W/M")
    parser.add_argument("--test-size", type=int, default=14, help="回测窗口大小")
    parser.add_argument(
        "--models",
        default=",".join(TIME_SERIES_MODELS),
        help="模型列表，逗号分隔（naive_last,seasonal_naive,drift,holt,exp_smoothing,arima,autoreg,prophet）",
    )
    parser.add_argument("--season-length", type=int, default=7, help="季节长度（默认7）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    result = run_skill(
        {
            "data_path": args.data_path,
            "date_col": args.date_col,
            "value_col": args.value_col,
            "horizon": args.horizon,
            "freq": args.freq,
            "test_size": args.test_size,
            "models": models,
            "season_length": args.season_length,
        }
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
