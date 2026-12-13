"""
Causal 3B-NA (Noise Area + RTH VWAP + IS-Frozen HAR-RV Stop) Strategy Engine.

Ported cleanly from ES 3B_NoiseArea and calibrated on 5Y NQ futures IS (< 2024-11-01):
- Evaluates only at 30-minute clock checkpoints (`09:58`, `10:28`, ..., `15:28` ET),
  which correspond to bar-close execution at `10:00`, `10:30`, ..., `15:30` ET.
- Strictly causal multi-session state:
  * `rv_history`: RTH 2-min realized volatility (%) appended only upon session close.
  * `noise_history[hhmm]`: |close / day_open - 1| at each 30m checkpoint over prior
    completed sessions (rolling mean of last `lookback_days=20` sessions).
  * `today_har_rv`: pre-open volatility forecast from prior 1d / 5d / 22d RVs using
    IS-frozen Corsi HAR-RV coefficients (`b0=-0.014047, b1=0.419486, b2=0.33848, b3=0.165588`).
- Band boundaries:
  * `ub = max(day_open, prev_rth_close) * (1 + band_mult * noise_t)`
  * `lb = min(day_open, prev_rth_close) * (1 - band_mult * noise_t)`
- Exit check on subsequent 30m checkpoints (`LONG`: `close < max(vwap, ub)`,
  `SHORT`: `close > min(vwap, lb)`), protected by a Market+StopOrder bracket
  with NO take-profit target (`sl_dist = max(15.0, 1.25 * har_pts)`).
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytz

from config import ContractConfig, StrategyConfig
from indicators import round_to_tick
from strategy import TradeSignal

DECISION_HHMM_SET = frozenset(
    {
        "09:58",
        "10:28",
        "10:58",
        "11:28",
        "11:58",
        "12:28",
        "12:58",
        "13:28",
        "13:58",
        "14:28",
        "14:58",
        "15:28",
    }
)


class NQHARRVForecaster:
    """IS-frozen Corsi (2009) HAR-RV daily volatility (%) forecaster for NQ / MNQ."""

    def __init__(self, strategy_cfg: StrategyConfig) -> None:
        self.b0 = float(getattr(strategy_cfg, "noise_area_har_b0", -0.014047))
        self.b1 = float(getattr(strategy_cfg, "noise_area_har_b1", 0.419486))
        self.b2 = float(getattr(strategy_cfg, "noise_area_har_b2", 0.338480))
        self.b3 = float(getattr(strategy_cfg, "noise_area_har_b3", 0.165588))
        self.default_rv_pct = float(getattr(strategy_cfg, "noise_area_har_default_rv", 0.9193))

    def predict_next_rv(self, prior_rvs: Sequence[float]) -> float:
        """Predict next session RTH RV (%) strictly from closed prior sessions."""
        if not prior_rvs:
            return self.default_rv_pct
        rv1 = max(0.05, float(prior_rvs[-1]))
        rv5 = max(0.05, float(np.mean(prior_rvs[-5:])))
        rv22 = max(0.05, float(np.mean(prior_rvs[-22:])))
        log_pred = (
            self.b0
            + self.b1 * math.log(rv1)
            + self.b2 * math.log(rv5)
            + self.b3 * math.log(rv22)
        )
        clipped = float(np.clip(log_pred, math.log(0.05), math.log(8.0)))
        return float(math.exp(clipped))


class NoiseAreaEngine:
    """Strictly causal bar-by-bar state engine for 3B-NA on NQ/MNQ."""

    def __init__(
        self,
        strategy_cfg: StrategyConfig,
        contract_cfg: ContractConfig,
        timezone: str = "America/New_York",
    ) -> None:
        self.s_cfg = strategy_cfg
        self.c_cfg = contract_cfg
        self.tz = pytz.timezone(timezone)
        self.har_calc = NQHARRVForecaster(strategy_cfg)

        self.lookback_days = int(getattr(strategy_cfg, "noise_area_lookback_days", 20))
        self.band_mult = float(getattr(strategy_cfg, "noise_area_band_mult", 1.25))
        self.min_history_days = int(getattr(strategy_cfg, "noise_area_min_history_days", 5))
        self.sl_har_mult = float(getattr(strategy_cfg, "noise_area_sl_har_mult", 1.25))
        self.sl_min_pts = float(getattr(strategy_cfg, "noise_area_sl_min_pts", 15.0))

        self.reset_state()

    def reset_state(self) -> None:
        """Reset both multi-session warmup memory and intraday RTH accumulators."""
        self.rv_history: Deque[float] = deque(maxlen=60)
        self.noise_history: Dict[str, Deque[float]] = {
            hm: deque(maxlen=max(30, self.lookback_days + 5)) for hm in DECISION_HHMM_SET
        }
        self.prev_rth_close: float = math.nan
        self.sessions_warmed: int = 0

        self.cur_date: str = ""
        self.last_bar_ts: Optional[pd.Timestamp] = None
        self.day_open: float = math.nan
        self.day_close: float = math.nan
        self.prev_bar_close: float = math.nan
        self.r2_sum: float = 0.0
        self.cum_tp_vol: float = 0.0
        self.cum_vol: float = 0.0
        self.today_dec_abs_ret: Dict[str, float] = {}
        self.today_har_rv: float = self.har_calc.default_rv_pct
        self.last_vwap: float = math.nan
        self.last_ub: float = math.nan
        self.last_lb: float = math.nan

    def _to_et(self, ts: Any) -> pd.Timestamp:
        t = pd.Timestamp(ts)
        if t.tzinfo is None:
            return t.tz_localize(self.tz)
        return t.tz_convert(self.tz)

    def _finalize_previous_session(self) -> None:
        if not self.cur_date or not np.isfinite(self.day_close):
            return
        self.prev_rth_close = float(self.day_close)
        rv_pct = float(max(0.05, math.sqrt(max(0.0, self.r2_sum)) * 100.0))
        self.rv_history.append(rv_pct)
        self.sessions_warmed += 1

        for hm, val in self.today_dec_abs_ret.items():
            if hm in self.noise_history and np.isfinite(val):
                self.noise_history[hm].append(float(val))

    def _start_new_session(self, date_str: str) -> None:
        self.cur_date = date_str
        self.day_open = math.nan
        self.day_close = math.nan
        self.prev_bar_close = math.nan
        self.r2_sum = 0.0
        self.cum_tp_vol = 0.0
        self.cum_vol = 0.0
        self.today_dec_abs_ret = {}
        self.today_har_rv = self.har_calc.predict_next_rv(list(self.rv_history))
        self.last_vwap = math.nan
        self.last_ub = math.nan
        self.last_lb = math.nan

    def finalize_open_session(self) -> None:
        """Explicitly close the current session after a historical warmup batch."""
        self._finalize_previous_session()
        self.cur_date = ""
        self.day_open = math.nan
        self.day_close = math.nan
        self.prev_bar_close = math.nan
        self.r2_sum = 0.0
        self.cum_tp_vol = 0.0
        self.cum_vol = 0.0
        self.today_dec_abs_ret = {}
        self.last_vwap = math.nan
        self.last_ub = math.nan
        self.last_lb = math.nan

    def process_bar(
        self,
        ts: Any,
        open_p: float,
        high_p: float,
        low_p: float,
        close_p: float,
        volume: float,
    ) -> Dict[str, Any]:
        """Update strictly causal RTH + multi-session state for one completed bar."""
        ts_et = self._to_et(ts)
        if self.last_bar_ts is not None and ts_et <= self.last_bar_ts:
            hm = ts_et.strftime("%H:%M")
            bands = self.get_bands(hm)
            return {
                "ts_et": ts_et,
                "hhmm": hm,
                "is_rth": "09:30" <= hm < "16:00",
                "vwap": self.last_vwap,
                "ub": bands[0] if bands else math.nan,
                "lb": bands[1] if bands else math.nan,
            }

        self.last_bar_ts = ts_et
        date_str = ts_et.strftime("%Y-%m-%d")
        hm = ts_et.strftime("%H:%M")

        if date_str != self.cur_date:
            self._finalize_previous_session()
            self._start_new_session(date_str)

        is_rth = "09:30" <= hm < "16:00"
        if is_rth:
            o = float(open_p)
            h = float(high_p)
            l = float(low_p)
            c = float(close_p)
            v = float(volume) if (np.isfinite(volume) and float(volume) > 0.0) else 1.0

            if not np.isfinite(self.day_open):
                self.day_open = o
            self.day_close = c
            if np.isfinite(self.prev_bar_close):
                lr = math.log(max(1.0, c) / max(1.0, self.prev_bar_close))
                self.r2_sum += lr * lr
            self.prev_bar_close = c

            tp = (h + l + c) / 3.0
            self.cum_tp_vol += tp * v
            self.cum_vol += v
            self.last_vwap = self.cum_tp_vol / max(1.0, self.cum_vol)

            if hm in DECISION_HHMM_SET and np.isfinite(self.day_open) and self.day_open > 0.0:
                self.today_dec_abs_ret[hm] = abs(c / self.day_open - 1.0)
        else:
            self.last_vwap = math.nan

        bands = self.get_bands(hm) if is_rth else None
        if bands is not None:
            self.last_ub, self.last_lb, _ = bands
        else:
            self.last_ub = math.nan
            self.last_lb = math.nan

        return {
            "ts_et": ts_et,
            "hhmm": hm,
            "is_rth": is_rth,
            "vwap": self.last_vwap,
            "ub": self.last_ub,
            "lb": self.last_lb,
        }

    def warmup_from_dataframe(
        self,
        df: pd.DataFrame,
        finalize_last_session: bool = False,
    ) -> int:
        """Warm up causal multi-session state chronologically from OHLCV bars."""
        self.reset_state()
        if df is None or df.empty:
            return 0

        work = df.copy()
        work["ts_et"] = pd.to_datetime(work["timestamp"])
        if work["ts_et"].dt.tz is None:
            work["ts_et"] = work["ts_et"].dt.tz_localize(self.tz)
        else:
            work["ts_et"] = work["ts_et"].dt.tz_convert(self.tz)
        work = work.drop_duplicates("ts_et").sort_values("ts_et").reset_index(drop=True)

        for row in work.itertuples(index=False):
            self.process_bar(
                ts=row.ts_et,
                open_p=float(row.open),
                high_p=float(row.high),
                low_p=float(row.low),
                close_p=float(row.close),
                volume=float(getattr(row, "volume", 1.0)),
            )

        if finalize_last_session:
            self.finalize_open_session()
        return len(work)

    def get_bands(self, hhmm: str) -> Optional[Tuple[float, float, float]]:
        """Return `(ub, lb, vwap)` if `hhmm` is a 30m checkpoint with sufficient history."""
        if hhmm not in DECISION_HHMM_SET:
            return None
        if not (np.isfinite(self.prev_rth_close) and self.prev_rth_close > 0.0):
            return None
        if not (np.isfinite(self.day_open) and self.day_open > 0.0):
            return None
        if not np.isfinite(self.last_vwap):
            return None

        hist = self.noise_history.get(hhmm)
        if hist is None or len(hist) < self.min_history_days:
            return None

        nt = float(np.mean(list(hist)[-self.lookback_days :]))
        if not (np.isfinite(nt) and nt > 1e-6):
            return None

        ub = max(self.day_open, self.prev_rth_close) * (1.0 + self.band_mult * nt)
        lb = min(self.day_open, self.prev_rth_close) * (1.0 - self.band_mult * nt)
        return float(ub), float(lb), float(self.last_vwap)

    def compute_stop_distance(self, tick_size: Optional[float] = None) -> float:
        """Causal HAR-RV protective stop distance in points."""
        t_sz = float(tick_size if tick_size is not None else self.c_cfg.tick_size)
        if not (np.isfinite(self.day_open) and self.day_open > 0.0):
            return round_to_tick(self.sl_min_pts, t_sz)
        har_pts = float(self.day_open) * float(self.today_har_rv) / 100.0
        return round_to_tick(max(self.sl_min_pts, self.sl_har_mult * har_pts), t_sz)

    def evaluate_exit(self, ts: Any, close_price: float, direction: str) -> bool:
        """Check whether an open 3B-NA trade should exit at the 30m checkpoint close."""
        ts_et = self._to_et(ts)
        hm = ts_et.strftime("%H:%M")
        bands = self.get_bands(hm)
        if bands is None:
            return False
        ub, lb, vwap = bands
        c = float(close_price)
        if direction == "LONG":
            return c < max(vwap, ub)
        if direction == "SHORT":
            return c > min(vwap, lb)
        return False

    def evaluate_entry(
        self,
        ts: Any,
        close_price: float,
        tick_size: Optional[float] = None,
    ) -> Optional[TradeSignal]:
        """Evaluate a 30m checkpoint close for a new 3B-NA LONG or SHORT breakout signal."""
        ts_et = self._to_et(ts)
        hm = ts_et.strftime("%H:%M")
        if hm > "15:28":
            return None
        bands = self.get_bands(hm)
        if bands is None:
            return None

        ub, lb, vwap = bands
        c = float(close_price)
        t_sz = float(tick_size if tick_size is not None else self.c_cfg.tick_size)
        sl_dist = self.compute_stop_distance(tick_size=t_sz)
        har_pts = (float(self.day_open) * float(self.today_har_rv) / 100.0) if np.isfinite(self.day_open) else 0.0
        entry_p = round_to_tick(c, t_sz)

        if c > ub and c > vwap:
            return TradeSignal(
                timestamp=ts_et,
                direction="LONG",
                reason="3B NoiseBand + VWAP 30m",
                entry_price=entry_p,
                stop_loss=round_to_tick(entry_p - sl_dist, t_sz),
                take_profit=0.0,
                stop_distance_points=sl_dist,
                atr=round(har_pts, 2),
                rsi=50.0,
                vwap=round(vwap, 2),
                ema_fast=round(ub, 2),
                ema_slow=round(lb, 2),
                meta_probability=1.0,
                kalman_vel_atr=0.0,
                hurst=0.5,
                strategy_id="3B-NA",
            )

        if c < lb and c < vwap:
            return TradeSignal(
                timestamp=ts_et,
                direction="SHORT",
                reason="3B NoiseBand + VWAP 30m",
                entry_price=entry_p,
                stop_loss=round_to_tick(entry_p + sl_dist, t_sz),
                take_profit=0.0,
                stop_distance_points=sl_dist,
                atr=round(har_pts, 2),
                rsi=50.0,
                vwap=round(vwap, 2),
                ema_fast=round(ub, 2),
                ema_slow=round(lb, 2),
                meta_probability=1.0,
                kalman_vel_atr=0.0,
                hurst=0.5,
                strategy_id="3B-NA",
            )

        return None
