from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.error import URLError

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, render_template, request
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout


app = Flask(__name__)
MARKET_SYMBOL = "^TWII"
DEBUG_LOG = False
PERIOD_OPTIONS = {
    "1y": "最近 1 年",
    "2y": "最近 2 年",
    "5y": "最近 5 年",
}


@dataclass
class IndicatorScore:
    name: str
    score: float
    weight: int
    status: str
    reason: str
    color_class: str


def normalize_stock_code(raw_code: str) -> str:
    code = raw_code.strip()
    if not code:
        raise ValueError("股票代號不可空白")
    if not code.isdigit():
        raise ValueError("股票代號只能輸入數字")

    return code


def normalize_period(raw_period: str | None) -> str:
    if raw_period in PERIOD_OPTIONS:
        return raw_period
    return "1y"


def fetch_stock_data(symbol: str, period: str = "1y") -> pd.DataFrame:
    safe_period = normalize_period(period)
    try:
        data = yf.download(
            symbol,
            period=safe_period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except (RequestsConnectionError, Timeout, URLError, OSError) as exc:
        raise ConnectionError("網路連線錯誤，請稍後再試") from exc
    except Exception as exc:
        raise ConnectionError("yfinance 資料抓取失敗，請稍後再試") from exc

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if data.empty:
        if DEBUG_LOG:
            print(f"{symbol} period={safe_period}, rows=0")
        raise LookupError("查無資料")

    required_price_columns = ["Close", "High", "Low"]
    missing_price_columns = [column for column in required_price_columns if column not in data.columns]
    if missing_price_columns:
        raise ValueError("資料欄位不足，無法完成技術分析")

    if "Open" not in data.columns:
        data["Open"] = data["Close"]

    if "Volume" not in data.columns:
        data["Volume"] = 0
    else:
        data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce").fillna(0)

    data = data.dropna(subset=required_price_columns)
    if data.empty:
        if DEBUG_LOG:
            print(f"{symbol} period={safe_period}, rows=0")
        raise LookupError("查無資料")

    if DEBUG_LOG:
        print(f"{symbol} period={safe_period}, rows={len(data)}, first={data.index[0]}, last={data.index[-1]}")

    if len(data) < 35:
        raise ValueError("資料筆數不足，無法完成技術分析")

    return data


def fetch_taiwan_stock_data(raw_code: str, period: str = "1y") -> tuple[str, pd.DataFrame]:
    code = normalize_stock_code(raw_code)
    last_error: Exception | None = None

    for suffix in (".TW", ".TWO"):
        symbol = f"{code}{suffix}"
        try:
            return symbol, fetch_stock_data(symbol, period=period)
        except LookupError as exc:
            last_error = exc
            continue
        except (ValueError, ConnectionError):
            raise

    raise LookupError(str(last_error) if last_error else "查無資料")


def calculate_indicators(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()

    df["MA5"] = df["Close"].rolling(window=5).mean()
    df["MA10"] = df["Close"].rolling(window=10).mean()
    df["MA20"] = df["Close"].rolling(window=20).mean()
    df["VOL_MA5"] = df["Volume"].rolling(window=5).mean()
    df["VOL_MA20"] = df["Volume"].rolling(window=20).mean()
    df["VOL_RATIO"] = (df["Volume"] / df["VOL_MA20"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0)
    df["HIGH_20"] = df["High"].rolling(window=20).max()
    df["LOW_20"] = df["Low"].rolling(window=20).min()
    if "Open" in df.columns:
        df["BODY_RATIO"] = ((df["Close"] - df["Open"]).abs() / df["Close"].replace(0, np.nan)).replace(
            [np.inf, -np.inf],
            np.nan,
        ).fillna(0)
    else:
        df["BODY_RATIO"] = 0

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = (100 - (100 / (1 + rs))).fillna(50)

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    low9 = df["Low"].rolling(window=9).min()
    high9 = df["High"].rolling(window=9).max()
    rsv = (df["Close"] - low9) / (high9 - low9).replace(0, np.nan) * 100
    df["K"] = rsv.ewm(alpha=1 / 3, adjust=False).mean().fillna(50)
    df["D"] = df["K"].ewm(alpha=1 / 3, adjust=False).mean().fillna(50)

    high_diff = df["High"].diff()
    low_diff = -df["Low"].diff()
    plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
    minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean() / atr
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    df["PLUS_DI"] = plus_di.fillna(0)
    df["MINUS_DI"] = minus_di.fillna(0)
    df["ADX"] = dx.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().fillna(0)

    return df


def build_chart_data(df: pd.DataFrame) -> dict[str, list[Any]]:
    chart_df = df.tail(90).copy()

    def values(column: str) -> list[float | None]:
        return [None if pd.isna(value) else round(float(value), 2) for value in chart_df[column]]

    return {
        "labels": [index.strftime("%Y-%m-%d") for index in chart_df.index],
        "close": values("Close"),
        "ma5": values("MA5"),
        "ma10": values("MA10"),
        "ma20": values("MA20"),
    }


def numeric_value(row, key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if value is None or pd.isna(value):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number):
        return default
    return number


def volume_price_analysis(df):
    latest = df.iloc[-1]
    previous = df.iloc[-2]

    close = numeric_value(latest, "Close")
    previous_close = numeric_value(previous, "Close")
    open_price = numeric_value(latest, "Open", close)
    volume = numeric_value(latest, "Volume")
    vol_ma20 = numeric_value(latest, "VOL_MA20")
    vol_ratio = numeric_value(latest, "VOL_RATIO")
    ma20 = numeric_value(latest, "MA20")
    previous_ma20 = numeric_value(previous, "MA20")
    high_20 = numeric_value(latest, "HIGH_20")
    body_ratio = numeric_value(latest, "BODY_RATIO")
    has_volume_average = vol_ma20 > 0

    if vol_ratio >= 2 and close < open_price and body_ratio >= 0.03:
        score = 25
        label = "爆大量長黑"
        reason = "成交量超過 20 日均量 2 倍，且收黑 K，賣壓明顯放大"
    elif vol_ratio >= 2 and close > open_price and body_ratio >= 0.03:
        score = 85
        label = "爆大量長紅"
        reason = "成交量超過 20 日均量 2 倍，且收紅 K，買盤攻擊明顯"
    elif high_20 > 0 and close >= high_20 and vol_ratio >= 1.3:
        score = 85
        label = "創 20 日新高放量"
        reason = "股價創近 20 日新高且成交量放大，趨勢延續力較強"
    elif ma20 > 0 and previous_ma20 > 0 and previous_close <= previous_ma20 and close > ma20 and vol_ratio >= 1.2:
        score = 80
        label = "突破 MA20 放量"
        reason = "股價放量站上 MA20，短中期趨勢有轉強跡象"
    elif ma20 > 0 and previous_ma20 > 0 and previous_close >= previous_ma20 and close < ma20 and vol_ratio >= 1.2:
        score = 30
        label = "跌破 MA20 放量"
        reason = "股價放量跌破 MA20，中期趨勢轉弱風險增加"
    elif close > previous_close and has_volume_average and volume > vol_ma20:
        score = 75
        label = "價漲量增"
        reason = "股價上漲且成交量高於 20 日均量，買盤動能較佳"
    elif close > previous_close and has_volume_average and volume < vol_ma20:
        score = 55
        label = "價漲量縮"
        reason = "股價上漲但成交量低於 20 日均量，追價動能尚未明確放大"
    elif close < previous_close and has_volume_average and volume > vol_ma20:
        score = 35
        label = "價跌量增"
        reason = "股價下跌且成交量放大，賣壓較明顯"
    elif close < previous_close and has_volume_average and volume < vol_ma20:
        score = 50
        label = "價跌量縮"
        reason = "股價下跌但成交量縮小，賣壓未明顯擴大"
    else:
        score = 55
        label = "量價中性"
        reason = "成交量與價格變化未出現明確方向"

    return {
        "volume_price_score": score,
        "volume_price_label": label,
        "volume_price_reason": reason,
        "volume_price_color_class": score_color_class(score),
        "vol_ratio": round(vol_ratio, 2),
    }


def empty_backtest_result(
    message,
    sample_warning="過去資料中未出現足夠有效 BUY 訊號，暫無法統計。",
    abnormal_count=0,
):
    return {
        "signal_count": 0,
        "avg_return_5d": None,
        "avg_return_10d": None,
        "avg_return_20d": None,
        "win_rate_5d": None,
        "win_rate_10d": None,
        "win_rate_20d": None,
        "max_loss_20d": None,
        "max_adverse_return_20d": None,
        "abnormal_count": abnormal_count,
        "sample_warning": sample_warning,
        "message": message,
    }


def backtest_signals(df):
    if len(df) < 80:
        return empty_backtest_result("資料不足，暫無法進行 BUY 訊號回測。")

    max_backtest_rows = 1250
    if len(df) > max_backtest_rows:
        df = df.tail(max_backtest_rows).copy()

    returns_5d: list[float] = []
    returns_10d: list[float] = []
    returns_20d: list[float] = []
    max_adverse_returns_20d: list[float] = []
    abnormal_count = 0
    next_allowed_index = 60
    cooldown_days = 5

    for i in range(60, len(df) - 20):
        if i < next_allowed_index:
            continue

        history = df.iloc[: i + 1]
        analysis = score_analysis(history)
        if analysis["total_score"] < 70:
            continue

        signal_close = numeric_value(df.iloc[i], "Close")
        future_5d_close = numeric_value(df.iloc[i + 5], "Close")
        future_10d_close = numeric_value(df.iloc[i + 10], "Close")
        future_20d_close = numeric_value(df.iloc[i + 20], "Close")
        future_20d_window = df["Close"].iloc[i + 1 : i + 21].dropna()
        if signal_close <= 0 or future_5d_close <= 0 or future_10d_close <= 0 or future_20d_close <= 0:
            continue
        if future_20d_window.empty:
            continue

        return_5d = (future_5d_close / signal_close - 1) * 100
        return_10d = (future_10d_close / signal_close - 1) * 100
        return_20d = (future_20d_close / signal_close - 1) * 100
        lowest_close_20d = float(future_20d_window.min())
        max_adverse_return_20d = (lowest_close_20d / signal_close - 1) * 100
        if any(
            pd.isna(value) or not np.isfinite(value)
            for value in (return_5d, return_10d, return_20d, max_adverse_return_20d)
        ):
            continue
        if (
            return_5d < -50
            or return_10d < -50
            or return_20d < -50
            or return_5d > 100
            or return_10d > 100
            or return_20d > 100
            or max_adverse_return_20d < -50
        ):
            abnormal_count += 1
            continue

        returns_5d.append(float(return_5d))
        returns_10d.append(float(return_10d))
        returns_20d.append(float(return_20d))
        max_adverse_returns_20d.append(float(max_adverse_return_20d))
        next_allowed_index = i + cooldown_days + 1

    signal_count = len(returns_20d)
    if signal_count == 0:
        return empty_backtest_result(
            "過去資料中未出現足夠有效 BUY 訊號，暫無法統計。",
            abnormal_count=abnormal_count,
        )

    def average(values: list[float]) -> float:
        return round(sum(values) / len(values), 2)

    def win_rate(values: list[float]) -> float:
        wins = sum(1 for value in values if value > 0)
        return round(wins / len(values) * 100, 2)

    if signal_count < 5:
        sample_warning = "BUY 訊號樣本數偏少，回測結果僅供初步參考。"
    elif signal_count < 15:
        sample_warning = "BUY 訊號樣本數中等，仍建議搭配更多股票與更長期間觀察。"
    else:
        sample_warning = "BUY 訊號樣本數較充足，可作為較有參考性的歷史統計。"

    return {
        "signal_count": signal_count,
        "avg_return_5d": average(returns_5d),
        "avg_return_10d": average(returns_10d),
        "avg_return_20d": average(returns_20d),
        "win_rate_5d": win_rate(returns_5d),
        "win_rate_10d": win_rate(returns_10d),
        "win_rate_20d": win_rate(returns_20d),
        "max_loss_20d": round(min(returns_20d), 2),
        "max_adverse_return_20d": round(min(max_adverse_returns_20d), 2),
        "abnormal_count": abnormal_count,
        "sample_warning": sample_warning,
        "message": "",
    }


def score_analysis(df: pd.DataFrame) -> dict[str, Any]:
    latest = df.iloc[-1]
    previous = df.iloc[-2]
    reasons: list[str] = []
    scores: list[IndicatorScore] = []

    close = latest["Close"]
    ma_score = 0
    if close > latest["MA5"]:
        ma_score += 25
    if latest["MA5"] > latest["MA10"]:
        ma_score += 25
    if latest["MA10"] > latest["MA20"]:
        ma_score += 25
    if close > latest["MA20"]:
        ma_score += 25

    if close > latest["MA5"] > latest["MA10"] > latest["MA20"]:
        ma_reason = "股價站上短中期均線，且 MA5 > MA10 > MA20，屬於多頭排列"
    elif close > latest["MA20"]:
        ma_reason = "股價站上 MA20，但均線排列尚未完全轉強"
    else:
        ma_reason = "股價低於 MA20，中期趨勢仍偏弱"
    reasons.append(ma_reason)
    scores.append(IndicatorScore("MA 趨勢", ma_score, 30, status_text(ma_score), ma_reason, score_color_class(ma_score)))

    if latest["MACD"] > latest["MACD_SIGNAL"] and latest["MACD"] > 0:
        macd_score = 75
        macd_reason = "MACD 位於訊號線上方且站上零軸，中期動能偏多"
    elif latest["MACD"] > latest["MACD_SIGNAL"] and latest["MACD"] < 0:
        macd_score = 60
        macd_reason = "MACD 位於訊號線上方，但仍在零軸下，屬於弱勢反彈"
    elif latest["MACD"] < latest["MACD_SIGNAL"] and latest["MACD"] > 0:
        macd_score = 50
        macd_reason = "MACD 雖在零軸上，但已跌破訊號線，動能轉弱"
    else:
        macd_score = 35
        macd_reason = "MACD 位於訊號線下方且低於零軸，空方動能較強"
    if latest["MACD_HIST"] > previous["MACD_HIST"]:
        macd_score += 5
    else:
        macd_score -= 5
    macd_score = clamp(macd_score)
    reasons.append(macd_reason)
    scores.append(IndicatorScore("MACD", macd_score, 20, status_text(macd_score), macd_reason, score_color_class(macd_score)))

    if latest["K"] > latest["D"] and latest["K"] < 50:
        kd_score = 80
        kd_reason = "KD 黃金交叉，且仍在相對低中檔，短線動能轉強"
    elif latest["K"] > latest["D"] and 50 <= latest["K"] <= 80:
        kd_score = 70
        kd_reason = "KD 黃金交叉，但已進入中高檔，追價需謹慎"
    elif latest["K"] > latest["D"] and latest["K"] > 80:
        kd_score = 55
        kd_reason = "KD 黃金交叉但已進入高檔區，短線留意過熱"
    elif latest["K"] < latest["D"] and latest["K"] > 80:
        kd_score = 40
        kd_reason = "KD 高檔死亡交叉，短線轉弱風險增加"
    elif latest["K"] < latest["D"] and latest["K"] < 30:
        kd_score = 45
        kd_reason = "KD 位於低檔但尚未翻多，仍需等待反彈確認"
    else:
        kd_score = 50
        kd_reason = "KD 動能中性"
    reasons.append(kd_reason)
    scores.append(IndicatorScore("KD", kd_score, 15, status_text(kd_score), kd_reason, score_color_class(kd_score)))

    rsi = latest["RSI"]
    if 45 <= rsi <= 60:
        rsi_score = 65
        rsi_reason = "RSI 位於中性偏穩區"
    elif 60 < rsi <= 75:
        rsi_score = 80
        rsi_reason = "RSI 顯示買盤動能"
    elif rsi > 75:
        rsi_score = 60
        rsi_reason = "RSI 偏高，短線留意過熱"
    elif 30 <= rsi < 45:
        rsi_score = 45
        rsi_reason = "RSI 偏弱"
    else:
        rsi_score = 35
        rsi_reason = "RSI 進入弱勢或超賣區"
    reasons.append(rsi_reason)
    scores.append(IndicatorScore("RSI", rsi_score, 15, status_text(rsi_score), rsi_reason, score_color_class(rsi_score)))

    if latest["PLUS_DI"] > latest["MINUS_DI"] and latest["ADX"] >= 20:
        dmi_score = 80
        dmi_reason = "多方趨勢較強"
    elif latest["PLUS_DI"] < latest["MINUS_DI"] and latest["ADX"] >= 20:
        dmi_score = 35
        dmi_reason = "空方趨勢較強"
    else:
        dmi_score = 55
        dmi_reason = "DMI 趨勢力道不明顯"
    reasons.append(dmi_reason)
    scores.append(IndicatorScore("DMI / ADX", dmi_score, 15, status_text(dmi_score), dmi_reason, score_color_class(dmi_score)))

    volume_result = volume_price_analysis(df)
    volume_score = volume_result["volume_price_score"]
    volume_reason = volume_result["volume_price_reason"]
    reasons.append(volume_reason)
    scores.append(
        IndicatorScore(
            "量價結構",
            volume_score,
            5,
            status_text(volume_score),
            volume_reason,
            volume_result["volume_price_color_class"],
        )
    )

    base_score = sum(item.score * item.weight / 100 for item in scores)
    risk_input = latest.copy()
    risk_input["PREVIOUS_CLOSE"] = previous["Close"]
    penalty_total, penalty_reasons = calculate_risk_penalties(risk_input)
    final_score = max(0, base_score - penalty_total)

    if final_score >= 70:
        signal = "BUY"
    elif final_score <= 45:
        signal = "SELL"
    else:
        signal = "HOLD"

    return {
        "latest": latest,
        "base_score": round(base_score, 1),
        "penalty_total": round(penalty_total, 1),
        "penalty_reasons": penalty_reasons,
        "total_score": round(final_score, 1),
        "total_label": total_score_label(final_score),
        "total_color_class": score_color_class(final_score),
        "signal": signal,
        "scores": scores,
        "reasons": reasons,
        "volume_price": volume_result,
    }


def calculate_risk_penalties(latest):
    penalty_total = 0
    penalty_reasons: list[str] = []
    close = numeric_value(latest, "Close")
    open_price = numeric_value(latest, "Open", close)
    volume = numeric_value(latest, "Volume")
    vol_ma20 = numeric_value(latest, "VOL_MA20")
    vol_ratio = numeric_value(latest, "VOL_RATIO")
    body_ratio = numeric_value(latest, "BODY_RATIO")
    ma20 = numeric_value(latest, "MA20")
    rsi = numeric_value(latest, "RSI")
    k_value = numeric_value(latest, "K")
    d_value = numeric_value(latest, "D")

    if rsi > 75:
        penalty_total += 8
        penalty_reasons.append("RSI 高於 75，短線有過熱風險")

    if k_value > 85:
        penalty_total += 6
        penalty_reasons.append("KD 高於 85，短線漲多震盪風險增加")

    if ma20 > 0:
        price_ma20_gap = (close - ma20) / ma20
        if price_ma20_gap > 0.25:
            penalty_total += 18
            penalty_reasons.append("股價高於 MA20 超過 25%，短線乖離過大，追高風險高")
        elif price_ma20_gap > 0.15:
            penalty_total += 10
            penalty_reasons.append("股價高於 MA20 超過 15%，短線乖離偏大")

    if vol_ratio >= 2 and close < open_price and body_ratio >= 0.03:
        penalty_total += 10
        penalty_reasons.append("爆大量長黑，短線賣壓與籌碼鬆動風險提高")

    if ma20 > 0 and vol_ma20 > 0 and close < ma20 and volume > vol_ma20:
        penalty_total += 8
        penalty_reasons.append("放量跌破 MA20，中期趨勢轉弱風險增加")

    previous_close = latest.get("PREVIOUS_CLOSE")
    if previous_close is not None and not pd.isna(previous_close) and vol_ma20 > 0 and close > previous_close and volume < vol_ma20:
        penalty_total += 5
        penalty_reasons.append("價漲量縮，攻擊量不足")

    if rsi > 70 and k_value < d_value:
        penalty_total += 8
        penalty_reasons.append("RSI 高檔但 KD 轉弱，短線可能進入震盪")

    return penalty_total, penalty_reasons


def total_score_label(score):
    if score >= 85:
        return "強勢多頭"
    if score >= 70:
        return "偏多"
    if score >= 55:
        return "中性偏多"
    if score >= 40:
        return "盤整"
    if score >= 25:
        return "偏弱"
    return "空方"


def market_environment_label(score):
    if score >= 85:
        return "大盤強勢多頭"
    if score >= 70:
        return "大盤偏多"
    if score >= 55:
        return "大盤中性偏多"
    if score >= 40:
        return "大盤盤整"
    if score >= 25:
        return "大盤偏弱"
    return "大盤空方"


def signal_confidence_note(stock_signal, market_score):
    if stock_signal == "BUY" and market_score >= 70:
        return "個股與大盤同向偏多，BUY 訊號參考性較高"
    if stock_signal == "BUY" and market_score < 55:
        return "個股偏多但大盤偏弱，屬於逆勢訊號，需降低信心並控制風險"
    if stock_signal == "BUY" and 55 <= market_score < 70:
        return "個股偏多，大盤中性偏多，可觀察量價是否續強"
    if stock_signal == "HOLD" and market_score >= 70:
        return "大盤偏多，但個股尚未明確轉強，可等待個股確認"
    if stock_signal == "HOLD" and market_score < 40:
        return "大盤偏弱，個股也未轉強，宜保守觀察"
    if stock_signal == "SELL" and market_score < 55:
        return "個股偏弱且大盤環境不佳，SELL 訊號風險提醒較強"
    if stock_signal == "SELL" and market_score >= 70:
        return "大盤偏多但個股偏弱，代表個股相對弱勢"
    return "個股與大盤訊號尚未形成明確共振"


def relative_strength_analysis(stock_df, market_df):
    if len(stock_df) < 21 or len(market_df) < 21:
        return {
            "stock_return_20d": None,
            "market_return_20d": None,
            "relative_strength": None,
            "relative_strength_label": "資料不足，無法計算相對強弱",
        }

    stock_start = stock_df["Close"].iloc[-21]
    market_start = market_df["Close"].iloc[-21]
    if pd.isna(stock_start) or pd.isna(market_start) or stock_start == 0 or market_start == 0:
        return {
            "stock_return_20d": None,
            "market_return_20d": None,
            "relative_strength": None,
            "relative_strength_label": "資料不足，無法計算相對強弱",
        }

    stock_return_20d = (stock_df["Close"].iloc[-1] / stock_start - 1) * 100
    market_return_20d = (market_df["Close"].iloc[-1] / market_start - 1) * 100
    relative_strength = stock_return_20d - market_return_20d

    if relative_strength >= 10:
        label = "明顯強於大盤"
    elif 3 <= relative_strength < 10:
        label = "略強於大盤"
    elif -3 < relative_strength < 3:
        label = "與大盤接近"
    elif -10 < relative_strength <= -3:
        label = "略弱於大盤"
    else:
        label = "明顯弱於大盤"

    return {
        "stock_return_20d": round(float(stock_return_20d), 2),
        "market_return_20d": round(float(market_return_20d), 2),
        "relative_strength": round(float(relative_strength), 2),
        "relative_strength_label": label,
    }


def relative_strength_color_class(label):
    if label == "明顯強於大盤":
        return "score-green"
    if label == "略強於大盤":
        return "score-blue"
    if label == "與大盤接近":
        return "score-gray"
    if label == "略弱於大盤":
        return "score-orange"
    if label == "明顯弱於大盤":
        return "score-red"
    return "score-gray"


def analyze_market_environment(stock_signal, stock_df, period="1y"):
    market_data = fetch_stock_data(MARKET_SYMBOL, period=period)
    market_indicators = calculate_indicators(market_data)
    market_analysis = score_analysis(market_indicators)
    market_score = market_analysis["total_score"]
    relative_strength = relative_strength_analysis(stock_df, market_indicators)

    market_result = {
        "symbol": MARKET_SYMBOL,
        "score": market_score,
        "score_color_class": score_color_class(market_score),
        "environment_label": market_environment_label(market_score),
        "latest_close": round(float(market_analysis["latest"]["Close"]), 2),
        "last_date": market_indicators.index[-1].strftime("%Y-%m-%d"),
        "confidence_note": signal_confidence_note(stock_signal, market_score),
        "relative_strength_color_class": relative_strength_color_class(relative_strength["relative_strength_label"]),
    }
    market_result.update(relative_strength)
    return market_result


def status_text(score: float) -> str:
    if score >= 70:
        return "偏多"
    if score <= 45:
        return "偏空"
    return "中性"


def score_color_class(score: float) -> str:
    if score >= 70:
        return "score-green"
    if score >= 55:
        return "score-blue"
    if score >= 40:
        return "score-gray"
    if score >= 25:
        return "score-orange"
    return "score-red"


def clamp(value: float, low: float = 0, high: float = 100) -> float:
    return max(low, min(high, value))


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    market_result = None
    market_error = None
    backtest_result = None
    backtest_error = None
    stock_code = ""
    selected_period = "1y"

    if request.method == "POST":
        stock_code = request.form.get("stock_code", "")
        selected_period = request.form.get("period", "1y")
        selected_period = normalize_period(selected_period)
        try:
            symbol, raw_data = fetch_taiwan_stock_data(stock_code, selected_period)
            analyzed_data = calculate_indicators(raw_data)
            result = score_analysis(analyzed_data)
            result["symbol"] = symbol
            result["last_date"] = analyzed_data.index[-1].strftime("%Y-%m-%d")
            result["chart_data"] = build_chart_data(analyzed_data)
            try:
                backtest_result = backtest_signals(analyzed_data)
            except Exception as exc:
                print("Backtest error:", exc)
                backtest_error = "回測資料暫時無法計算"
            try:
                market_result = analyze_market_environment(result["signal"], analyzed_data, selected_period)
            except Exception as exc:
                print("Market environment error:", exc)
                market_error = "大盤資料暫時無法取得，僅顯示個股分析"
        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        result=result,
        error=error,
        stock_code=stock_code,
        selected_period=selected_period,
        period_options=PERIOD_OPTIONS,
        market_result=market_result,
        market_error=market_error,
        backtest_result=backtest_result,
        backtest_error=backtest_error,
    )


if __name__ == "__main__":
    app.run(debug=True)
