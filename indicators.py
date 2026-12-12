"""
Vectorized technical & quantitative indicators for intraday NQ futures trading (v4 Quant Engine):
- 1D Constant-Velocity Kalman Filter (State-Space Position & Instantaneous Velocity Estimator)
- Rolling Variance Ratio (VR) & Implied Hurst Exponent (H) Regime Persistence Estimator
- Garman-Klass High-Efficiency OHLC Volatility Estimator
- Session-anchored VWAP & Volume-Weighted Standard Deviation Bands (VWAP Z-Score)
- Prior Day High (PDH) & Prior Day Low (PDL) structural levels
- Opening Range (09:30 - 09:59 ET) High & Low per session
- Exponential Moving Averages (Fast, Slow, Trend) & Normalized Slope
- Candle Body Ratio & Upper/Lower Wick Rejection Ratios
- Average True Range (Wilder's / EMA smoothing) & Wilder's RSI
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def round_to_tick(price: float, tick_size: float = 0.25) -> float:
    """Round a raw price to the nearest valid futures tick increment (0.25 for NQ/MNQ)."""
    return round(round(price / tick_size) * tick_size, 2)


def compute_kalman_state(
    series: pd.Series,
    q_pos: float = 0.05,
    q_vel: float = 0.01,
    r_meas: float = 1.0,
) -> tuple[pd.Series, pd.Series]:
    """
    1D Constant-Velocity Kalman Filter on close price:
      State vector: x_t = [position_t, velocity_t]^T
      State transition matrix: F = [[1, 1], [0, 1]]
      Measurement matrix: H = [1, 0]
    Returns (kalman_price, kalman_velocity).
    """
    y = series.to_numpy(dtype=float)
    n = len(y)
    if n == 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    k_price = np.zeros(n, dtype=float)
    k_vel = np.zeros(n, dtype=float)

    x0 = y[0]
    x1 = 0.0
    p00, p01, p10, p11 = 1.0, 0.0, 0.0, 1.0

    for i in range(n):
        # Prediction step
        x0_pred = x0 + x1
        x1_pred = x1

        p00_pred = p00 + p01 + p10 + p11 + q_pos
        p01_pred = p01 + p11
        p10_pred = p10 + p11
        p11_pred = p11 + q_vel

        # Innovation / Measurement update step
        err = y[i] - x0_pred
        s = p00_pred + r_meas
        k0 = p00_pred / s
        k1 = p10_pred / s

        x0 = x0_pred + k0 * err
        x1 = x1_pred + k1 * err

        p00 = (1.0 - k0) * p00_pred
        p01 = (1.0 - k0) * p01_pred
        p10 = p10_pred - k1 * p00_pred
        p11 = p11_pred - k1 * p01_pred

        k_price[i] = x0
        k_vel[i] = x1

    return pd.Series(k_price, index=series.index), pd.Series(k_vel, index=series.index)


def compute_variance_ratio_hurst(series: pd.Series, q: int = 4, window: int = 24) -> pd.Series:
    """
    Compute rolling Variance Ratio VR(q) and implied Hurst Exponent H:
      VR(q) = Var(r_t(q)) / (q * Var(r_t(1)))
      H = 0.5 * (1 + ln(VR(q)) / ln(q))
    H > 0.5 indicates positive autocorrelation (trending); H < 0.5 indicates mean reversion.
    """
    if series.empty:
        return pd.Series(dtype=float)

    r1 = series.diff(1)
    rq = series.diff(q)

    var1 = r1.rolling(window, min_periods=q + 2).var()
    varq = rq.rolling(window, min_periods=q + 2).var()

    vr = (varq / (q * var1.replace(0, np.nan))).clip(lower=0.1, upper=4.0).fillna(1.0)
    hurst = 0.5 * (1.0 + np.log(vr) / np.log(q))
    return hurst.clip(0.1, 0.9)


def compute_garman_klass_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Compute Garman-Klass high-efficiency OHLC volatility estimator scaled to index points.
    """
    if df.empty:
        return pd.Series(dtype=float)

    h = df["high"].clip(lower=1.0)
    l = df["low"].clip(lower=1.0)
    o = df["open"].clip(lower=1.0)
    c = df["close"].clip(lower=1.0)

    log_hl = np.log(h / l)
    log_co = np.log(c / o)
    gk_var = np.maximum(0.0, 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2))
    gk_sigma_pts = np.sqrt(gk_var.ewm(alpha=1.0 / period, adjust=False).mean()) * c
    return gk_sigma_pts * 1.35


def _session_vwap_groups(timestamps: pd.Series, timezone: str = "America/New_York") -> pd.Series:
    """
    Build session group keys in US Eastern Time so that:
    - Overnight / European Pre-Market (00:00 - 09:29 ET) accumulates its own ETH Session VWAP.
    - US Regular Trading Hours (09:30 - 16:59 ET) cleanly re-anchors VWAP at the 09:30 ET Cash Open.
    - Evening Globex (17:00 - 23:59 ET) anchors its own evening session.
    """
    ts_local = pd.to_datetime(timestamps, utc=True).dt.tz_convert(timezone)
    hhmm = ts_local.dt.strftime("%H:%M")
    phase = np.where(hhmm < "09:30", "ETH_AM", np.where(hhmm < "17:00", "RTH", "ETH_PM"))
    return pd.Series(ts_local.dt.strftime("%Y-%m-%d").to_numpy() + "_" + phase, index=timestamps.index)


def compute_session_vwap(df: pd.DataFrame, timezone: str = "America/New_York") -> pd.Series:
    """
    Calculate Dual-Session Anchored VWAP that resets at 00:00 ET for Pre-Market
    and re-anchors cleanly at 09:30 ET for the US Regular Trading Hours session.
    """
    if df.empty:
        return pd.Series(dtype=float)

    session_groups = _session_vwap_groups(df["timestamp"], timezone=timezone)

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    volume = df["volume"].replace(0, 1)
    tp_vol = typical_price * volume

    cum_tp_vol = tp_vol.groupby(session_groups).cumsum()
    cum_vol = volume.groupby(session_groups).cumsum()

    return cum_tp_vol / cum_vol


def compute_session_vwap_zscore(
    df: pd.DataFrame,
    vwap_series: pd.Series,
    timezone: str = "America/New_York",
) -> pd.Series:
    """
    Calculate how many volume-weighted standard deviations (Z-score) the current Close is
    from the active Session VWAP (Pre-Market or RTH).
    """
    if df.empty:
        return pd.Series(dtype=float)

    session_groups = _session_vwap_groups(df["timestamp"], timezone=timezone)

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    volume = df["volume"].replace(0, 1)

    cum_vol = volume.groupby(session_groups).cumsum()
    cum_tp2_vol = ((typical_price ** 2) * volume).groupby(session_groups).cumsum()

    vwap_var = (cum_tp2_vol / cum_vol) - (vwap_series ** 2)
    vwap_std = np.sqrt(np.maximum(0.0, vwap_var)).replace(0.0, 1.0)

    return (df["close"] - vwap_series) / vwap_std


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Compute standard Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range using Wilder's smoothing (alpha = 1/period)."""
    if df.empty:
        return pd.Series(dtype=float)

    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_daily_ema_regime(
    daily_closes: pd.Series,
    ema_period: int = 50,
) -> pd.DataFrame:
    """
    Compute causal daily macro trend regime (`prev_close > EMA_period_d`).
    Strictly shifted by 1 completed trading day so intraday bars never peek at today's close.
    """
    if daily_closes.empty:
        return pd.DataFrame(columns=["daily_prev_close", "daily_ema50", "daily_bull_50"])

    ordered = daily_closes.sort_index().astype(float)
    prev_close = ordered.shift(1)
    ema_d = ordered.ewm(span=ema_period, min_periods=ema_period, adjust=False).mean().shift(1)
    bull_50 = (prev_close > ema_d).fillna(False).astype(bool)
    return pd.DataFrame(
        {
            "daily_prev_close": prev_close,
            "daily_ema50": ema_d,
            "daily_bull_50": bull_50,
        },
        index=ordered.index,
    )


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (0 to 100)."""
    if series.empty:
        return pd.Series(dtype=float)

    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _enrich_single_stream(
    df: pd.DataFrame,
    fast_ema: int = 9,
    slow_ema: int = 21,
    trend_ema: int = 50,
    atr_period: int = 14,
    rsi_period: int = 14,
    timezone: str = "America/New_York",
) -> pd.DataFrame:
    """Compute all technical and quantitative v4 indicators on a homogeneous session stream."""
    out = df.copy()
    out["ema_fast"] = compute_ema(out["close"], fast_ema)
    out["ema_slow"] = compute_ema(out["close"], slow_ema)
    out["ema_trend"] = compute_ema(out["close"], trend_ema)
    out["vwap"] = compute_session_vwap(out, timezone=timezone)
    out["vwap_z"] = compute_session_vwap_zscore(out, out["vwap"], timezone=timezone)
    out["roll_vwap_z_max"] = out["vwap_z"].rolling(12, min_periods=1).max()
    out["roll_vwap_z_min"] = out["vwap_z"].rolling(12, min_periods=1).min()
    out["atr"] = compute_atr(out, period=atr_period)
    out["atr_pct"] = (out["atr"] / out["close"].replace(0.0, np.nan)) * 100.0
    out["gk_atr"] = compute_garman_klass_atr(out, period=atr_period)
    out["rsi"] = compute_rsi(out["close"], period=rsi_period)

    atr_safe = out["atr"].replace(0, 1.0)
    out["ema_spread_atr"] = (out["ema_fast"] - out["ema_slow"]).abs() / atr_safe
    out["slow_slope_atr"] = (out["ema_slow"] - out["ema_slow"].shift(3)).fillna(0.0) / atr_safe

    # v4 Quant State-Space Kalman Velocity & Variance-Ratio Hurst Exponent
    k_price, k_vel = compute_kalman_state(out["close"])
    out["kalman_price"] = k_price
    out["kalman_vel_atr"] = k_vel / atr_safe
    out["hurst"] = compute_variance_ratio_hurst(out["close"], q=4, window=24)

    bar_range = (out["high"] - out["low"]).replace(0, 0.25)
    out["body_ratio"] = (out["close"] - out["open"]).abs() / bar_range
    out["upper_wick_ratio"] = (out["high"] - np.maximum(out["open"], out["close"])) / bar_range
    out["lower_wick_ratio"] = (np.minimum(out["open"], out["close"]) - out["low"]) / bar_range

    vol_ma = out["volume"].rolling(window=20, min_periods=1).mean().replace(0, 1)
    out["vol_ratio"] = out["volume"] / vol_ma

    # Rolling 3-bar high/low for momentum continuation triggers
    out["prev_3_high"] = out["high"].shift(1).rolling(3, min_periods=1).max()
    out["prev_3_low"] = out["low"].shift(1).rolling(3, min_periods=1).min()

    # Opening Range (09:30 - 09:59 ET) High & Low + Prior Day High/Low (PDH/PDL) per trading day
    ts_et = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(timezone)
    dates = ts_et.dt.date
    hhmms = ts_et.dt.strftime("%H:%M")

    daily_highs = out["high"].groupby(dates).max().shift(1)
    daily_lows = out["low"].groupby(dates).min().shift(1)
    out["pdh"] = dates.map(daily_highs)
    out["pdl"] = dates.map(daily_lows)

    orb_mask = (hhmms >= "09:30") & (hhmms < "10:00")
    if orb_mask.any():
        orb_highs = out["high"][orb_mask].groupby(dates[orb_mask]).max()
        orb_lows = out["low"][orb_mask].groupby(dates[orb_mask]).min()
        out["orb_high"] = dates.map(orb_highs)
        out["orb_low"] = dates.map(orb_lows)
    else:
        out["orb_high"] = np.nan
        out["orb_low"] = np.nan

    return out


def enrich_indicators(
    df: pd.DataFrame,
    fast_ema: int = 9,
    slow_ema: int = 21,
    trend_ema: int = 50,
    atr_period: int = 14,
    rsi_period: int = 14,
    timezone: str = "America/New_York",
    mr_b_daily_ema_period: int = 50,
) -> pd.DataFrame:
    """
    Compute and attach all technical and quantitative v4 indicators to an OHLCV DataFrame.
    When both ETH/Pre-Market and US RTH bars are present, applies Dual-Session Regime Isolation:
    - Pre-Market bars (00:00 - 09:29 ET) are computed on the 00:00 - 16:00 ET session stream.
    - US RTH bars (09:30 - 16:00 ET) are computed strictly on the 09:30 - 16:00 ET RTH stream
      so 08:30 - 09:29 ET pre-open whipsaws do not distort RTH EMAs, ATR, Kalman velocity, or PDH/PDL.
    """
    if df.empty:
        return df.copy()

    ts_et = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(timezone)
    hhmms = ts_et.dt.strftime("%H:%M")
    has_eth = ((hhmms < "09:30") | (hhmms > "16:00")).any()
    has_rth = ((hhmms >= "09:30") & (hhmms <= "16:00")).any()

    if has_eth and has_rth:
        out = _enrich_single_stream(df, fast_ema, slow_ema, trend_ema, atr_period, rsi_period, timezone)

        eth_day_mask = (hhmms >= "00:00") & (hhmms <= "16:00")
        if eth_day_mask.any():
            eth_enriched = _enrich_single_stream(
                df.loc[eth_day_mask].copy(), fast_ema, slow_ema, trend_ema, atr_period, rsi_period, timezone
            )
            pm_mask = (hhmms >= "00:00") & (hhmms < "09:30")
            out.loc[pm_mask, eth_enriched.columns] = eth_enriched.loc[pm_mask]

        rth_mask = (hhmms >= "09:30") & (hhmms <= "16:00")
        rth_enriched = _enrich_single_stream(
            df.loc[rth_mask].copy(), fast_ema, slow_ema, trend_ema, atr_period, rsi_period, timezone
        )
        out.loc[rth_mask, rth_enriched.columns] = rth_enriched
    else:
        out = _enrich_single_stream(df, fast_ema, slow_ema, trend_ema, atr_period, rsi_period, timezone)

    # Attach causal daily EMA50_d regime (prev RTH close > EMA50_d, shifted by 1 completed day)
    dates = ts_et.dt.date
    rth_close_mask = (hhmms >= "09:30") & (hhmms < "16:00")
    if rth_close_mask.any():
        daily_closes = out.loc[rth_close_mask, "close"].groupby(dates.loc[rth_close_mask]).last()
    else:
        daily_closes = out["close"].groupby(dates).last()

    regime_df = compute_daily_ema_regime(daily_closes, ema_period=mr_b_daily_ema_period)
    out["daily_prev_close"] = dates.map(regime_df["daily_prev_close"])
    out["daily_ema50"] = dates.map(regime_df["daily_ema50"])
    out["daily_bull_50"] = dates.map(regime_df["daily_bull_50"]).eq(True).astype(bool)
    return out
