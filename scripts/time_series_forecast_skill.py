#!/usr/bin/env python3
"""Time series forecasting module for AdvancedMLClassificationSkill.

支持单变量时间序列预测：
- 优先使用 statsmodels ExponentialSmoothing
- 若缺少依赖或训练失败，自动回退到线性趋势模型
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class ForecastResult:
    model_used: str
    fallback_used: bool
    message: str
    metrics: Dict[str, Optional[float]]
    history_tail: list[dict[str, Any]]
    forecast: list[dict[str, Any]]


class TimeSeriesForecastSkill:
    def __init__(
        self,
        data_path: str,
        date_col: str,
        value_col: str,
        horizon: int = 14,
        freq: str = "D",
        test_size: int = 14,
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
        # 时间序列缺失值用时间插值 + 前后填充
        series = series.interpolate(method="time").ffill().bfill()

        if series.shape[0] < max(20, self.test_size + 3):
            raise ValueError(
                f"样本点不足（当前 {series.shape[0]}），建议至少 {max(20, self.test_size + 3)} 条"
            )

        return series

    @staticmethod
    def _calc_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, Optional[float]]:
        err = y_true - y_pred
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(np.square(err))))

        non_zero = y_true.replace(0, np.nan)
        mape_series = np.abs(err / non_zero)
        mape = float(np.nanmean(mape_series) * 100) if np.isfinite(np.nanmean(mape_series)) else None
        if mape is not None and (np.isnan(mape) or np.isinf(mape)):
            mape = None

        return {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 4) if mape is not None else None,
        }

    def _fit_with_statsmodels(self, train: pd.Series, steps: int) -> pd.Series:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        seasonal_periods = 7 if self.freq.upper().startswith("D") and train.shape[0] >= 21 else None
        trend = "add"
        seasonal = "add" if seasonal_periods else None

        model = ExponentialSmoothing(
            train,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            damped_trend=True,
        )
        fitted = model.fit(optimized=True)
        pred = fitted.forecast(steps)
        return pd.Series(pred.values, index=pred.index)

    @staticmethod
    def _fit_with_linear_trend(train: pd.Series, steps: int) -> pd.Series:
        x = np.arange(len(train), dtype=float)
        y = train.values.astype(float)
        slope, intercept = np.polyfit(x, y, 1)
        x_future = np.arange(len(train), len(train) + steps, dtype=float)
        y_future = slope * x_future + intercept

        start = train.index[-1]
        idx = pd.date_range(start=start, periods=steps + 1, freq=train.index.freq)[1:]
        return pd.Series(y_future, index=idx)

    def run(self) -> ForecastResult:
        series = self._load_series()

        test_size = min(self.test_size, max(3, len(series) // 5))
        train, test = series.iloc[:-test_size], series.iloc[-test_size:]

        fallback_used = False
        model_used = "statsmodels_exponential_smoothing"
        message = "预测完成"

        try:
            pred_test = self._fit_with_statsmodels(train, test_size)
            pred_future = self._fit_with_statsmodels(series, self.horizon)
        except Exception as exc:
            fallback_used = True
            model_used = "linear_trend_fallback"
            message = (
                "statsmodels 不可用或拟合失败，已回退线性趋势模型。"
                f" 原因: {exc}"
            )
            pred_test = self._fit_with_linear_trend(train, test_size)
            pred_future = self._fit_with_linear_trend(series, self.horizon)

        pred_test = pred_test.reindex(test.index)
        metrics = self._calc_metrics(test, pred_test)

        history_tail = (
            series.tail(30)
            .reset_index()
            .rename(columns={self.date_col: "date", self.value_col: "value"})
            .assign(date=lambda d: d.iloc[:, 0].dt.strftime("%Y-%m-%d"))
            .to_dict(orient="records")
        )

        forecast = (
            pd.DataFrame({"date": pred_future.index, "prediction": pred_future.values})
            .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"), prediction=lambda d: d["prediction"].round(4))
            .to_dict(orient="records")
        )

        return ForecastResult(
            model_used=model_used,
            fallback_used=fallback_used,
            message=message,
            metrics=metrics,
            history_tail=history_tail,
            forecast=forecast,
        )


def run_skill(params: Dict[str, Any]) -> Dict[str, Any]:
    runner = TimeSeriesForecastSkill(
        data_path=params["data_path"],
        date_col=params["date_col"],
        value_col=params["value_col"],
        horizon=int(params.get("horizon", 14)),
        freq=str(params.get("freq", "D")),
        test_size=int(params.get("test_size", 14)),
    )
    result = runner.run()
    return {
        "model_used": result.model_used,
        "fallback_used": result.fallback_used,
        "message": result.message,
        "metrics": result.metrics,
        "history_tail": result.history_tail,
        "forecast": result.forecast,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Time Series Forecast Skill")
    parser.add_argument("--data-path", required=True, help="CSV 路径")
    parser.add_argument("--date-col", required=True, help="日期列名")
    parser.add_argument("--value-col", required=True, help="数值列名")
    parser.add_argument("--horizon", type=int, default=14, help="预测步数")
    parser.add_argument("--freq", default="D", help="时间频率，例如 D/W/M")
    parser.add_argument("--test-size", type=int, default=14, help="回测窗口大小")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_skill(
        {
            "data_path": args.data_path,
            "date_col": args.date_col,
            "value_col": args.value_col,
            "horizon": args.horizon,
            "freq": args.freq,
            "test_size": args.test_size,
        }
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
