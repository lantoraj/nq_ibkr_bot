"""
Unit and integration tests for the NQ / MNQ Futures IBKR Trading Bot.
Verifies:
- Tick rounding (0.25 increments) and Session-Anchored VWAP daily resets
- EMA + VWAP Crossover & Pullback signal generation
- Intraday Risk Manager guardrails (RTH window, EOD flatten, Max Daily Loss, Consecutive Losses)
- End-to-end Backtester simulation
"""
from __future__ import annotations

import pandas as pd

from backtest import Backtester, generate_synthetic_nq_data
from config import BotConfig
from indicators import compute_session_vwap, enrich_indicators, round_to_tick
from risk_manager import RiskManager
from strategy import NQIntradayStrategy


def test_round_to_tick() -> None:
    assert round_to_tick(20123.11, 0.25) == 20123.00
    assert round_to_tick(20123.14, 0.25) == 20123.25
    assert round_to_tick(20123.89, 0.25) == 20124.00


def test_session_vwap_resets_each_day() -> None:
    df = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-10-26 09:30:00", tz="America/New_York"),
                pd.Timestamp("2026-10-26 09:31:00", tz="America/New_York"),
                pd.Timestamp("2026-10-27 09:30:00", tz="America/New_York"),
            ],
            "high": [20010.0, 20030.0, 20510.0],
            "low": [19990.0, 20010.0, 20490.0],
            "close": [20000.0, 20020.0, 20500.0],
            "volume": [1000, 1000, 500],
        }
    )
    vwap = compute_session_vwap(df)
    assert vwap.iloc[0] == 20000.0
    assert vwap.iloc[1] == 20010.0
    # Second day first bar must reset strictly to its own typical price (20500.0)
    assert vwap.iloc[2] == 20500.0


def test_risk_manager_guardrails_and_eod_flatten() -> None:
    cfg = BotConfig()
    cfg.risk.max_daily_loss_usd = 200.0
    cfg.risk.max_consecutive_losses = 2
    cfg.risk.cooldown_bars_after_exit = 2
    rm = RiskManager(cfg.risk, cfg.contract)

    # 1. Pre-open (09:31 ET is before 09:35 entry_start_time)
    ts_early = pd.Timestamp("2026-10-27 09:31:00", tz="America/New_York")
    allowed, reason = rm.can_open_trade(ts_early, current_bar_index=1)
    assert not allowed
    assert "Outside allowed RTH" in reason

    # 2. Valid RTH entry window (10:15 ET)
    ts_valid = pd.Timestamp("2026-10-27 10:15:00", tz="America/New_York")
    allowed, _ = rm.can_open_trade(ts_valid, current_bar_index=10)
    assert allowed

    # 3. Record losing trade and test cooldown
    rm.record_trade_closed(-100.0, exit_bar_index=10)
    allowed_cd, reason_cd = rm.can_open_trade(ts_valid, current_bar_index=11)
    assert not allowed_cd
    assert "Cooldown" in reason_cd

    # 4. Second consecutive loss halts trading for the day
    rm.record_trade_closed(-50.0, exit_bar_index=15)
    allowed_halt, reason_halt = rm.can_open_trade(ts_valid, current_bar_index=20)
    assert not allowed_halt
    assert "halted" in reason_halt.lower()

    # 5. Next day automatically resets session state
    ts_next_day = pd.Timestamp("2026-10-28 10:15:00", tz="America/New_York")
    allowed_next, _ = rm.can_open_trade(ts_next_day, current_bar_index=25)
    assert allowed_next

    # 6. Check 15:55 ET End-of-Day auto-flatten trigger
    ts_eod = pd.Timestamp("2026-10-28 15:55:00", tz="America/New_York")
    assert rm.should_flatten_eod(ts_eod)


def test_strategy_and_backtester_end_to_end() -> None:
    cfg = BotConfig()
    cfg.strategy.min_atr_points = 3.0
    df = generate_synthetic_nq_data(num_days=5, seed=42)
    enriched = enrich_indicators(df)
    assert "vwap" in enriched.columns
    assert "ema_fast" in enriched.columns
    assert "atr" in enriched.columns

    bt = Backtester(cfg)
    result = bt.run(df)
    metrics = result["metrics"]
    trades = result["trades"]

    assert metrics["total_trades"] > 0
    for t in trades:
        # Verify tick alignment on stop loss & take profit
        assert round(t.stop_loss % 0.25, 5) == 0.0
        assert round(t.take_profit % 0.25, 5) == 0.0
        if t.direction == "LONG":
            assert t.take_profit > t.entry_price
        else:
            assert t.take_profit < t.entry_price


def test_trade_chart_generation_immediate_and_post_exit() -> None:
    from ibkr_execution import IBKRNQBotRunner
    from ib_async import BarData

    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")

    # Mock bar data list
    df = generate_synthetic_nq_data(num_days=1, seed=42)
    fake_bars = []
    for _, r in df.iterrows():
        fake_bars.append(
            BarData(
                date=r["timestamp"],
                open=r["open"],
                high=r["high"],
                low=r["low"],
                close=r["close"],
                volume=r["volume"],
            )
        )
    runner.bars = fake_bars
    runner.bar_count = len(df)
    runner._entry_submitted_bar = len(df) - 10

    # 1. Immediate trade exit chart
    img_bytes = runner._generate_trade_chart(
        entry_price=28648.25,
        exit_price=28535.75,
        sl_price=28685.75,
        tp_price=28535.75,
        direction="SHORT",
        pnl=223.28,
        entry_bar_offset=10,
        post_exit_bars=0,
        pre_entry_bars=15,
    )
    assert img_bytes is not None
    assert img_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # 2. Delayed post-trade review chart (+10 bars context)
    review_bytes = runner._generate_trade_chart(
        entry_price=28648.25,
        exit_price=28535.75,
        sl_price=28685.75,
        tp_price=28535.75,
        direction="SHORT",
        pnl=223.28,
        entry_bar_offset=10,
        post_exit_bars=10,
        pre_entry_bars=15,
    )
    assert review_bytes is not None
    assert review_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_dual_session_vwap_reanchoring_and_premarket_risk() -> None:
    # 1. Verify VWAP accumulates in Pre-Market (04:00 - 09:28 ET) and cleanly re-anchors at 09:30 ET RTH open
    df = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-11-04 04:00:00", tz="America/New_York"),
                pd.Timestamp("2026-11-04 04:02:00", tz="America/New_York"),
                pd.Timestamp("2026-11-04 09:30:00", tz="America/New_York"),
            ],
            "high": [28010.0, 28030.0, 28410.0],
            "low": [27990.0, 28010.0, 28390.0],
            "close": [28000.0, 28020.0, 28400.0],
            "volume": [1000, 1000, 500],
        }
    )
    vwap = compute_session_vwap(df)
    assert vwap.iloc[0] == 28000.0
    assert vwap.iloc[1] == 28010.0
    # At 09:30 ET Cash Open, VWAP must re-anchor strictly to the RTH opening bar (28400.0)
    assert vwap.iloc[2] == 28400.0

    # 2. Verify RTH-only default blocks Pre-Market, and opt-in Dual-Session enables isolated Pre-Market / RTH budgets
    default_cfg = BotConfig()
    assert default_cfg.risk.use_premarket_session is False
    rm_default = RiskManager(default_cfg.risk, default_cfg.contract)
    ts_pm = pd.Timestamp("2026-11-04 04:30:00", tz="America/New_York")
    allowed_pm_default, _ = rm_default.can_open_trade(ts_pm, 5)
    assert not allowed_pm_default

    cfg = BotConfig()
    cfg.risk.use_premarket_session = True
    rm = RiskManager(cfg.risk, cfg.contract)

    # 03:30 ET (Asian session) -> blocked
    allowed_asia, _ = rm.can_open_trade(pd.Timestamp("2026-11-04 03:30:00", tz="America/New_York"), 1)
    assert not allowed_asia

    # 04:30 ET (European Pre-Market, opt-in enabled) -> allowed
    allowed_pm, _ = rm.can_open_trade(ts_pm, 5)
    assert allowed_pm

    # Exhaust Pre-Market max trades (2 trades)
    rm.record_trade_closed(80.0, exit_bar_index=6)
    rm.record_trade_closed(60.0, exit_bar_index=10)
    allowed_pm_after, reason_pm = rm.can_open_trade(pd.Timestamp("2026-11-04 06:00:00", tz="America/New_York"), 15)
    assert not allowed_pm_after
    assert "pre-market trades reached" in reason_pm

    # 08:30 ET (US Macro News release window) -> blocked
    allowed_news, _ = rm.can_open_trade(pd.Timestamp("2026-11-04 08:30:00", tz="America/New_York"), 20)
    assert not allowed_news

    # 09:50 ET (US RTH Session) -> RTH trade budget is fresh even though 2 premarket trades were taken!
    allowed_rth, _ = rm.can_open_trade(pd.Timestamp("2026-11-04 09:50:00", tz="America/New_York"), 30)
    assert allowed_rth
    assert rm.state.trades_taken == 2
    assert rm.state.rth_trades_taken == 0


def test_delayed_paper_execution_collar_and_unset_double() -> None:
    """Verify StopLimitOrder collar, UNSET_DOUBLE (never NaN) on cashQty, and dynamic SL/TP re-anchoring."""
    from types import SimpleNamespace
    import math
    from ib_async import Future, StopLimitOrder
    from ib_async.util import UNSET_DOUBLE
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal

    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")

    placed_orders = []
    runner.ib.client.getReqId = lambda: len(placed_orders) + 100
    runner.ib.placeOrder = lambda contract, order: placed_orders.append(order) or SimpleNamespace(order=order)

    sig = TradeSignal(
        timestamp=pd.Timestamp("2026-11-06 15:30:00", tz="UTC"),
        direction="SHORT",
        reason="Bearish EMA(9/21) Crossover < VWAP",
        entry_price=27100.25,
        stop_loss=27140.25,
        take_profit=26980.25,
        stop_distance_points=40.0,
        atr=35.0,
        rsi=42.0,
        vwap=27150.0,
        ema_fast=27110.0,
        ema_slow=27120.0,
    )

    runner.place_bracket_order(sig, quantity=1)
    assert len(placed_orders) == 3
    parent, tp, sl = placed_orders
    assert isinstance(parent, StopLimitOrder)
    assert parent.action == "SELL"
    assert parent.lmtPrice == 27098.25  # 8 ticks (2.00 pts) marketable below 27100.25 signal
    assert parent.auxPrice == 27103.75  # +3.5 pt collar prevents filling at 27147.75 / 27252.00

    # Simulate fill within collar at 27104.25 (+4.0 pts above signal) and verify SL/TP re-anchor & UNSET_DOUBLE
    fake_fill = SimpleNamespace(
        contract=runner.contract,
        execution=SimpleNamespace(
            orderId=parent.orderId,
            price=27104.25,
            side="SLD",
            shares=1.0,
            time=pd.Timestamp("2026-11-06 15:42:50", tz="UTC").to_pydatetime(),
        ),
    )
    runner._on_exec_details(None, fake_fill)
    assert runner._active_stop_order.auxPrice == 27144.25
    assert runner._active_tp_order.lmtPrice == 26984.25
    assert runner._active_stop_order.cashQty == UNSET_DOUBLE
    assert not math.isnan(runner._active_stop_order.cashQty)


def test_tradingview_hybrid_feed_and_dataframe_bars() -> None:
    """Verify TradingView symbol resolution, 1m->2m resampling, basis stitching, and runner DataFrame ingestion."""
    from ibkr_execution import IBKRNQBotRunner
    from tv_data_feed import TradingViewDataFeed, ibkr_symbol_to_tv_cme_symbol, resample_1m_to_target

    assert ibkr_symbol_to_tv_cme_symbol("MNQZ6", "MNQ") == "CME_MINI:MNQZ2026"
    assert ibkr_symbol_to_tv_cme_symbol("NQH7", "NQ") == "CME_MINI:NQH2027"

    # 1m -> 2m resampling check
    df_1m = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-11-06 14:30:00", periods=4, freq="1min", tz="UTC"),
            "open": [27000.0, 27005.0, 27010.0, 27008.0],
            "high": [27006.0, 27012.0, 27015.0, 27014.0],
            "low": [26998.0, 27002.0, 27007.0, 27004.0],
            "close": [27005.0, 27010.0, 27008.0, 27012.0],
            "volume": [100.0, 150.0, 200.0, 120.0],
        }
    )
    df_2m = resample_1m_to_target(df_1m, target_minutes=2)
    assert len(df_2m) == 2
    assert df_2m.iloc[0]["open"] == 27000.0
    assert df_2m.iloc[0]["high"] == 27012.0
    assert df_2m.iloc[0]["low"] == 26998.0
    assert df_2m.iloc[0]["close"] == 27010.0
    assert df_2m.iloc[0]["volume"] == 250.0

    # Basis stitching check: CME delayed by 5 bars (10 mins), proxy up-to-date with +100.0 pt basis
    ts_all = pd.date_range("2026-11-06 14:00:00", periods=20, freq="2min", tz="UTC")
    prx_df = pd.DataFrame(
        {
            "timestamp": ts_all,
            "open": [26900.0 + i for i in range(20)],
            "high": [26905.0 + i for i in range(20)],
            "low": [26895.0 + i for i in range(20)],
            "close": [26902.0 + i for i in range(20)],
            "volume": [100.0] * 20,
        }
    )
    cme_df = prx_df.iloc[:15].copy()
    for col in ("open", "high", "low", "close"):
        cme_df[col] = cme_df[col] + 100.0
    cme_df["volume"] = 500.0

    tv = TradingViewDataFeed()
    tv._fetch_dual_series = lambda **kwargs: (cme_df, "delayed_streaming_600", prx_df, "streaming")
    combined = tv.fetch_bars("MNQZ6", "MNQ", "2 mins", 20)
    assert len(combined) == 20
    assert tv.last_basis_points == 100.0
    assert tv.last_stitched_bars_count == 6
    assert combined.iloc[-1]["close"] == 26902.0 + 19 + 100.0

    # Runner DataFrame bar ingestion check
    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")
    parsed_df = runner._bars_to_dataframe(combined)
    assert not parsed_df.empty
    assert list(parsed_df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_v41_adaptive_volatility_gate_and_premarket_cutoff() -> None:
    """Verify v4.2 2-setup engine defaults, London Open PM scalp settings, and RTH blackout windows."""
    cfg = BotConfig()
    assert cfg.strategy.max_crossover_atr == 0.0
    assert cfg.strategy.use_quant_meta_filter is False
    assert cfg.strategy.enable_v_reversal is False
    assert cfg.strategy.min_atr_points == 22.0
    assert cfg.strategy.premarket_min_atr_points == 16.0
    assert cfg.risk.breakeven_offset_points == 2.0
    assert cfg.risk.time_decay_stop_r == 0.40
    assert cfg.risk.premarket_trend_end_time == "05:00"
    assert cfg.risk.premarket_reward_risk_ratio == 2.0
    assert cfg.risk.premarket_breakeven_r == 0.80
    assert cfg.risk.entry_end_time == "14:58"
    assert cfg.risk.rth_blackout_windows == (("10:00", "10:14"), ("11:30", "11:58"))


def test_v42_blackouts_session_risk_isolation_and_marketable_be_guard(tmp_path) -> None:
    """Verify v4.2 blackouts, PM/RTH loss isolation, marketable BE stop guard, stale bar guard, and journal recovery."""
    from types import SimpleNamespace
    from ib_async import BarData, Future, StopOrder
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.risk.max_daily_loss_usd = 250.0
    rm = RiskManager(cfg.risk, cfg.contract)

    # 1. RTH Blackout windows & 14:58 cutoff
    allowed_macro, reason_macro = rm.can_open_trade(pd.Timestamp("2026-11-13 10:05:00", tz="America/New_York"), 10)
    assert not allowed_macro and "blackout" in reason_macro.lower()
    allowed_eu, reason_eu = rm.can_open_trade(pd.Timestamp("2026-11-13 11:50:00", tz="America/New_York"), 15)
    assert not allowed_eu and "blackout" in reason_eu.lower()
    allowed_moc, _ = rm.can_open_trade(pd.Timestamp("2026-11-13 15:00:00", tz="America/New_York"), 20)
    assert not allowed_moc
    allowed_ok, _ = rm.can_open_trade(pd.Timestamp("2026-11-13 10:30:00", tz="America/New_York"), 25)
    assert allowed_ok

    # 2. Default config blocks 04:20 ET pre-market; when PM is enabled, PM losses do NOT halt RTH after 09:30 ET
    assert not RiskManager(cfg.risk, cfg.contract).can_open_trade(pd.Timestamp("2026-11-13 04:20:00", tz="America/New_York"), 5)[0]
    cfg.risk.use_premarket_session = True
    rm_iso = RiskManager(cfg.risk, cfg.contract)
    rm_iso.can_open_trade(pd.Timestamp("2026-11-13 04:20:00", tz="America/New_York"), 5)
    rm_iso.record_trade_closed(-260.0, exit_bar_index=6)
    assert rm_iso.state.halted
    allowed_rth_fresh, _ = rm_iso.can_open_trade(pd.Timestamp("2026-11-13 09:46:00", tz="America/New_York"), 50)
    assert allowed_rth_fresh
    assert not rm_iso.state.halted
    assert rm_iso.state.rth_realized_pnl_usd == 0.0
    assert rm_iso.state.premarket_realized_pnl_usd == -260.0

    # 3. Bug #1 fix: Intra-bar +1R touch followed by reversal past BE stop must NOT submit marketable BUY STOP
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j"), timezone="America/New_York")
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")
    runner.strategy.prepare_dataframe = lambda d: pd.DataFrame(
        {
            "timestamp": d["timestamp"],
            "open": d["open"],
            "high": d["high"],
            "low": d["low"],
            "close": d["close"],
            "volume": d["volume"],
            "vwap": d["close"],
            "ema_fast": d["close"],
            "ema_slow": d["close"],
            "ema_trend": d["close"],
            "vwap_z": 0.5,
            "hurst": 0.5,
            "kalman_vel_atr": 0.0,
            "atr": 25.0,
            "rsi": 50.0,
            "vol_ratio": 1.0,
            "ema_spread_atr": 0.2,
            "slow_slope_atr": 0.05,
            "body_ratio": 0.5,
            "upper_wick_ratio": 0.1,
            "lower_wick_ratio": 0.1,
            "prev_3_high": d["high"],
            "prev_3_low": d["low"],
            "orb_high": float("nan"),
            "orb_low": float("nan"),
            "pdh": float("nan"),
            "pdl": float("nan"),
            "roll_vwap_z_max": 0.5,
            "roll_vwap_z_min": 0.5,
        }
    )

    placed = []
    runner.ib.placeOrder = lambda contract, order: placed.append(order) or SimpleNamespace(order=order)
    runner.ib.positions = lambda: [SimpleNamespace(contract=runner.contract, position=-1.0)]
    stp = StopOrder(action="BUY", totalQuantity=1, stopPrice=27776.25)
    runner.ib.openTrades = lambda: [
        SimpleNamespace(contract=runner.contract, order=stp, orderStatus=SimpleNamespace(status="Submitted"))
    ]
    runner._active_stop_order = stp
    runner._trade_entry_price = 27736.00
    runner._trade_direction = "SHORT"
    runner._trade_initial_sl = 27776.25
    runner._trade_filled_ts_utc = pd.Timestamp("2026-11-13 16:14:00", tz="UTC")
    runner._active_signal = TradeSignal(
        timestamp=pd.Timestamp("2026-11-13 16:14:00", tz="UTC"),
        direction="SHORT",
        reason="Bearish Pullback",
        entry_price=27736.00,
        stop_loss=27776.25,
        take_profit=27616.25,
        stop_distance_points=40.0,
        atr=35.0,
        rsi=45.0,
        vwap=27750.0,
        ema_fast=27740.0,
        ema_slow=27750.0,
    )

    # Wicked to 27695.75 (+1R touched) but closed at 27760.25 (> BE stop 27734.00) -> must defer BE!
    bar_df = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-11-13 16:20:00", tz="UTC"),
                pd.Timestamp("2026-11-13 16:22:00", tz="UTC"),
            ],
            "open": [27735.0, 27720.0],
            "high": [27740.0, 27762.0],
            "low": [27718.0, 27695.75],
            "close": [27720.0, 27760.25],
            "volume": [1000, 1500],
        }
    )
    # Note: _bars_to_dataframe treats DataFrame rows with ts + 2m <= now as closed (16:22 UTC is in the past)
    runner._on_bar_update(bar_df, has_new_bar=True)
    assert not runner._be_moved
    assert stp.auxPrice == 27776.25
    assert len(placed) == 0

    # Stale out-of-order bar check (older timestamp must be ignored)
    prev_count = runner.bar_count
    stale_df = bar_df.iloc[:1].copy()
    runner._on_bar_update(stale_df, has_new_bar=True)
    assert runner.bar_count == prev_count

    # 4. Journal state recovery across container restart
    now_utc = pd.Timestamp.now(tz="UTC")
    j_recover = TradeJournal(base_dir=str(tmp_path / "j_rec"), timezone="America/New_York")
    j_recover.log("trade_closed", bar_ts=now_utc, direction="LONG", net_pnl_usd=-120.0)
    runner2 = IBKRNQBotRunner(cfg, mode="paper")
    runner2.journal = j_recover
    runner2._restore_daily_risk_state()
    assert runner2.risk.state.trades_taken == 1
    assert runner2.risk.state.realized_pnl_usd == -120.0
    assert runner2.risk.state.consecutive_losses == 1


def test_trade_journal_and_reconcile(tmp_path) -> None:
    """Verify append-only JSONL TradeJournal and live-vs-backtest reconciliation."""
    from reconcile import reconcile_day
    from trade_journal import TradeJournal, load_journal

    jdir = str(tmp_path / "journal")
    j = TradeJournal(base_dir=jdir, timezone="America/New_York")
    ts = pd.Timestamp("2026-11-06 15:00:00", tz="UTC")
    j.log("bar", bar_ts=ts, open=27000.0, high=27010.0, low=26995.0, close=27005.0, volume=500.0)
    j.log("signal", bar_ts=ts, direction="LONG", reason="Bullish Pullback", entry_price=27005.0, atr=18.5)
    j.log("entry_filled", bar_ts=ts, direction="LONG", signal_price=27005.0, fill_price=27005.25, slippage_points=0.25, fill_delay_sec=1.4)
    j.log("trade_closed", bar_ts=ts, direction="LONG", signal_price=27005.0, entry_price=27005.25, exit_price=27050.25, net_pnl_usd=88.76)

    events = load_journal("2026-11-06", base_dir=jdir)
    assert len(events) == 4
    res = reconcile_day("2026-11-06", base_dir=jdir)
    assert res["bars_logged"] == 1
    assert res["live_signals"] == 1
    assert res["live_fills"] == 1
    assert res["live_closed"] == 1
    assert res["avg_slippage_pts"] == 0.25
    assert res["live_net_pnl_usd"] == 88.76





def test_economic_calendar_tier_classification_and_blackouts(tmp_path):
    from datetime import date
    import pandas as pd
    from economic_calendar import EconomicCalendar

    cal = EconomicCalendar(
        cache_path=str(tmp_path / "ff_cache.json"),
        report_path=str(tmp_path / "ff_report.json"),
    )
    assert (cal.tier1_pre_mins, cal.tier1_post_mins) == (10, 10)
    assert (cal.tier2_pre_mins, cal.tier2_post_mins) == (5, 5)

    count = cal.load_events_from_list(
        [
            {
                "title": "CPI m/m",
                "country": "USD",
                "date": "2026-11-10T08:30:00-05:00",
                "impact": "High",
                "forecast": "0.3%",
                "previous": "0.2%",
            },
            {
                "title": "FOMC Statement",
                "country": "USD",
                "date": "2026-11-11T14:00:00-05:00",
                "impact": "High",
                "forecast": "",
                "previous": "",
            },
            {
                "title": "Fed Chairman Warsh Speaks",
                "country": "USD",
                "date": "2026-11-13T14:00:00-05:00",
                "impact": "High",
                "forecast": "",
                "previous": "",
            },
            {
                "title": "Prelim UoM Consumer Sentiment",
                "country": "USD",
                "date": "2026-11-13T10:30:00-05:00",
                "impact": "High",
                "forecast": "71.0",
                "previous": "70.5",
            },
            {
                "title": "ECB President Lagarde Speaks",
                "country": "EUR",
                "date": "2026-11-13T10:15:00-05:00",
                "impact": "Medium",
                "forecast": "",
                "previous": "",
            },
        ]
    )
    assert count == 5
    tiers = {ev.title: ev.tier for ev in cal.events}
    assert tiers["CPI m/m"] == 1
    assert tiers["FOMC Statement"] == 1
    assert tiers["Fed Chairman Warsh Speaks"] == 1
    assert tiers["Prelim UoM Consumer Sentiment"] == 2
    assert tiers["ECB President Lagarde Speaks"] == 0

    # Tier-1 FOMC window: 13:50 - 14:10 ET (-10m / +10m)
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-11 13:49:00-05:00")) == (False, "")
    in_b, reason = cal.is_in_news_blackout(pd.Timestamp("2026-11-11 13:50:00-05:00"))
    assert in_b and "Tier-1" in reason and "FOMC Statement" in reason
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-11 14:10:00-05:00"))[0] is True
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-11 14:11:00-05:00")) == (False, "")

    # Tier-2 window: 10:25 - 10:35 ET (-5m / +5m)
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-13 10:24:00-05:00"))[0] is False
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-13 10:25:00-05:00"))[0] is True
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-13 10:35:00-05:00"))[0] is True
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-13 10:36:00-05:00"))[0] is False

    # Non-USD Medium does not block
    assert cal.is_in_news_blackout(pd.Timestamp("2026-11-13 10:15:00-05:00"))[0] is False

    # Daily CET schedule, Discord formatter, and ForexFactory-style PNG table renderer
    nov13_events = cal.get_events_for_cet_date(date(2026, 11, 13))
    assert len(nov13_events) == 3
    title, desc = cal.format_daily_discord_message(date(2026, 11, 13), nov13_events)
    assert "09:00 CET" in title
    assert "Prelim UoM Consumer Sentiment" in desc
    assert "Fed Chairman Warsh Speaks" in desc
    assert "Full Day Schedule" not in desc
    assert "ECB President Lagarde Speaks" not in desc
    img_bytes = cal.render_daily_calendar_image(date(2026, 11, 13), nov13_events)
    assert img_bytes is not None and img_bytes.startswith(b"\x89PNG")

    # Report export verification
    import json
    report_file = tmp_path / "ff_report.json"
    cal.export_report_json(str(report_file))
    exported = json.loads(report_file.read_text(encoding="utf-8"))
    assert len(exported["events"]) == 5
    assert exported["rules"] == {
        "tier1_pre_mins": 10,
        "tier1_post_mins": 10,
        "tier2_pre_mins": 5,
        "tier2_post_mins": 5,
    }
    assert exported["events"][0]["time_et"] == "08:30"
    assert exported["events"][0]["time_cet"] == "14:30"


def test_risk_manager_blocks_during_news_blackout(tmp_path):
    import pandas as pd
    from config import BotConfig
    from economic_calendar import EconomicCalendar
    from risk_manager import RiskManager

    cal = EconomicCalendar(cache_path=str(tmp_path / "ff_cache.json"), report_path=None)
    cal.load_events_from_list(
        [
            {
                "title": "FOMC Statement",
                "country": "USD",
                "date": "2026-11-11T14:00:00-05:00",
                "impact": "High",
            }
        ]
    )
    cfg = BotConfig()
    rm = RiskManager(cfg.risk, cfg.contract, calendar=cal)

    ok_block, reason_block = rm.can_open_trade(pd.Timestamp("2026-11-11 14:05:00-05:00"), 100)
    assert ok_block is False
    assert "FOMC Statement" in reason_block

    ok_after, _ = rm.can_open_trade(pd.Timestamp("2026-11-11 14:35:00-05:00"), 115)
    assert ok_after is True

    # Filter toggle disables news blocking cleanly
    cfg.risk.use_news_calendar_filter = False
    ok_disabled, _ = rm.can_open_trade(pd.Timestamp("2026-11-11 14:05:00-05:00"), 100)
    assert ok_disabled is True


def test_upcoming_event_within_and_pre_news_stop_tightening(tmp_path):
    import pandas as pd
    from economic_calendar import EconomicCalendar
    from ibkr_execution import compute_pre_news_tightened_stop

    cal = EconomicCalendar(cache_path=str(tmp_path / "ff_cache.json"), report_path=None)
    cal.load_events_from_list(
        [
            {
                "title": "FOMC Statement",
                "country": "USD",
                "date": "2026-11-11T14:00:00-05:00",
                "impact": "High",
            }
        ]
    )
    assert cal.upcoming_event_within(pd.Timestamp("2026-11-11 13:55:00-05:00"), minutes=4) is None
    ev = cal.upcoming_event_within(pd.Timestamp("2026-11-11 13:56:00-05:00"), minutes=4)
    assert ev is not None and ev.title == "FOMC Statement"
    assert cal.upcoming_event_within(pd.Timestamp("2026-11-11 14:01:00-05:00"), minutes=4) is None

    # LONG >= +0.30R moves SL to BE (+1.5 pts)
    sl_be, kind_be = compute_pre_news_tightened_stop(
        direction="LONG",
        entry_ref=25000.0,
        one_r=20.0,
        current_sl=24980.0,
        close_p=25008.0,
        be_offset_pts=1.5,
        decay_stop_r=0.40,
    )
    assert (sl_be, kind_be) == (25001.5, "pre_news_be")

    # LONG < +0.30R tightens SL to -0.40R (24992.0)
    sl_dec, kind_dec = compute_pre_news_tightened_stop(
        direction="LONG",
        entry_ref=25000.0,
        one_r=20.0,
        current_sl=24980.0,
        close_p=25002.0,
        be_offset_pts=1.5,
        decay_stop_r=0.40,
    )
    assert (sl_dec, kind_dec) == (24992.0, "pre_news_tighten")

    # Existing tighter stop is not loosened
    assert compute_pre_news_tightened_stop("LONG", 25000.0, 20.0, 25005.0, 25008.0, 1.5, 0.40) == (None, "")

    # SHORT cases
    assert compute_pre_news_tightened_stop("SHORT", 25000.0, 20.0, 25020.0, 24993.0, 1.5, 0.40) == (24998.5, "pre_news_be")
    assert compute_pre_news_tightened_stop("SHORT", 25000.0, 20.0, 25020.0, 25002.0, 1.5, 0.40) == (25008.0, "pre_news_tighten")


def test_backtester_2ct_partial_scale_out_rth_and_pm() -> None:
    """Verify 2-contract Backtester locks TP1 (+2R RTH / +1.4R PM), moves runner SL to BE (+2pt), and targets +5R / +2R."""
    from backtest import Backtester
    from strategy import TradeSignal

    cfg = BotConfig()
    cfg.risk.fixed_contracts = 2
    cfg.risk.max_daily_loss_usd = 500.0
    cfg.risk.enable_partial_tp = True
    cfg.risk.partial_tp1_r = 2.0
    cfg.risk.runner_reward_risk_ratio = 5.0
    cfg.risk.premarket_partial_tp1_r = 1.4
    cfg.risk.premarket_reward_risk_ratio = 2.0
    cfg.risk.breakeven_offset_points = 2.0

    # Construct 4 RTH 2-min bars on 2026-11-12 starting 10:20 ET (outside blackouts):
    # Bar 0: signal fires @ 25000.0 (slippage fill 25000.25), 1R=20 -> SL=24980, TP1=25040.25, TP2=25100
    # Bar 1: touches +2.0R (high=25042) and closes 25035 -> Leg 1 closes @ TP1 (+40 pts), SL moves to BE (25002.25)
    # Bar 2: spikes to 25102 -> Runner Leg 2 closes @ TP2 (+99.75 pts from 25000.25)
    ts = pd.date_range("2026-11-12 10:20:00", periods=3, freq="2min", tz="America/New_York").tz_convert("UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [24998.0, 25001.0, 25035.0],
            "high": [25002.0, 25042.0, 25102.0],
            "low": [24995.0, 25000.0, 25030.0],
            "close": [25000.0, 25035.0, 25098.0],
            "volume": [1000, 1200, 1400],
        }
    )

    bt = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1)
    bt.strategy.prepare_dataframe = lambda d: d
    bt.strategy.evaluate_bar = lambda d, idx=-1: (
        TradeSignal(
            timestamp=d.iloc[idx]["timestamp"],
            direction="LONG",
            reason="Test Scale-Out",
            entry_price=25000.0,
            stop_loss=24980.0,
            take_profit=25060.0,
            stop_distance_points=20.0,
            atr=25.0,
            rsi=55.0,
            vwap=24995.0,
            ema_fast=24998.0,
            ema_slow=24992.0,
        )
        if idx == 0
        else None
    )

    res = bt.run(df)
    assert len(res["trades"]) == 1
    t = res["trades"][0]
    assert t.contracts == 2
    assert t.take_profit == 25100.0  # +5.0R runner ceiling
    assert t.exit_reason == "TP1 (+2.0R) + Take Profit"
    # Leg 1: (25040.25 - 25000.25)*$2 - $1.24 = $80 - $1.24 = $78.76
    # Leg 2: (25100.00 - 25000.25)*$2 - $1.24 = $199.50 - $1.24 = $198.26
    assert abs(t.net_pnl_usd - 277.02) < 1e-2

    # Second scenario: Leg 1 fills @ +2R, Runner pulls back on Bar 2 to Break-Even (25002.25 - 0.25 slip = 25002.0)
    df_be = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [24998.0, 25001.0, 25035.0],
            "high": [25002.0, 25042.0, 25038.0],
            "low": [24995.0, 25000.0, 25000.0],
            "close": [25000.0, 25035.0, 25005.0],
            "volume": [1000, 1200, 1400],
        }
    )
    bt2 = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1)
    bt2.strategy.prepare_dataframe = lambda d: d
    bt2.strategy.evaluate_bar = bt.strategy.evaluate_bar
    res_be = bt2.run(df_be)
    assert len(res_be["trades"]) == 1
    t_be = res_be["trades"][0]
    assert t_be.exit_reason == "TP1 (+2.0R) + Break-Even Stop"
    # Leg 1 = $78.76; Leg 2 = (25002.00 - 25000.25)*$2 - $1.24 = $3.50 - $1.24 = $2.26 -> Total $81.02
    assert abs(t_be.net_pnl_usd - 81.02) < 1e-2


def test_runner_2ct_scale_out_brackets_and_commission_aggregation(tmp_path) -> None:
    """Verify IBKRNQBotRunner submits 2 independent brackets for 2 MNQ contracts and aggregates multi-leg PnL once."""
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.risk.fixed_contracts = 2
    cfg.risk.max_daily_loss_usd = 500.0
    cfg.risk.enable_partial_tp = True
    cfg.risk.partial_tp1_r = 2.0
    cfg.risk.runner_reward_risk_ratio = 5.0

    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j"), timezone="America/New_York")
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None

    req_counter = iter(range(1000, 1050))
    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_counter), isConnected=lambda: False)
    placed_orders = []
    runner.ib.placeOrder = lambda c, o: placed_orders.append(o) or SimpleNamespace(order=o)
    runner.ib.openTrades = lambda: []

    sig = TradeSignal(
        timestamp=pd.Timestamp("2026-11-12 10:20:00-05:00"),
        direction="LONG",
        reason="Bullish Pullback",
        entry_price=25000.0,
        stop_loss=24980.0,
        take_profit=25060.0,
        stop_distance_points=20.0,
        atr=25.0,
        rsi=55.0,
        vwap=24995.0,
        ema_fast=24998.0,
        ema_slow=24992.0,
    )
    runner.place_bracket_order(sig, quantity=2)

    # Expect 6 orders: p1, tp1 (+2R = 25040), sl1, p2, tp2 (+5R = 25100), sl2
    assert len(placed_orders) == 6
    assert len(runner._active_parent_orders) == 2
    assert runner._active_tp1_order.lmtPrice == 25040.0
    assert runner._active_tp_order.lmtPrice == 25100.0
    assert runner._active_tp1_order.totalQuantity == 1
    assert runner._active_tp_order.totalQuantity == 1

    # Simulate both parent entry legs filling @ 25000.25
    p1, p2 = runner._active_parent_orders
    fill_t = pd.Timestamp("2026-11-12 15:20:05", tz="UTC")
    for p_ord, ex_id in [(p1, "E1"), (p2, "E2")]:
        fill_obj = SimpleNamespace(
            contract=runner.contract,
            execution=SimpleNamespace(orderId=p_ord.orderId, execId=ex_id, side="BOT", shares=1, price=25000.25, time=fill_t),
        )
        runner._on_exec_details(SimpleNamespace(), fill_obj)

    assert runner._current_trade_filled_qty == 2
    # Both TPs & SLs re-anchored to fill 25000.25
    assert runner._active_tp1_order.lmtPrice == 25040.25
    assert runner._active_tp_order.lmtPrice == 25100.25
    assert runner._active_stop_orders[0].auxPrice == 24980.25
    assert runner._active_stop_orders[1].auxPrice == 24980.25

    # Simulate TP1 fill -> moves remaining runner stop immediately to BE (25002.25) and waits before closing trade
    tp1_exec = SimpleNamespace(orderId=runner._active_tp1_order.orderId, shares=1, price=25040.25, time=fill_t + pd.Timedelta(minutes=2))
    runner._on_exec_details(SimpleNamespace(), SimpleNamespace(contract=runner.contract, execution=tp1_exec))
    assert runner._tp1_filled is True
    assert runner._be_moved is True
    assert len(runner._active_stop_orders) == 1
    assert runner._active_stop_orders[0].auxPrice == 25002.25

    runner._on_commission_report(
        SimpleNamespace(),
        SimpleNamespace(execution=tp1_exec),
        SimpleNamespace(realizedPNL=78.76, commission=1.24),
    )
    assert runner.risk.state.trades_taken == 0  # Still open with Runner leg
    assert runner.risk.state.realized_pnl_usd == 0.0

    # Runner exits @ 25100.25 (+$198.76) -> finalizes trade ONCE with total $277.52
    tp2_exec = SimpleNamespace(orderId=runner._active_tp_order.orderId, shares=1, price=25100.25, time=fill_t + pd.Timedelta(minutes=6))
    runner._on_commission_report(
        SimpleNamespace(),
        SimpleNamespace(execution=tp2_exec),
        SimpleNamespace(realizedPNL=198.76, commission=1.24),
    )
    assert runner.risk.state.trades_taken == 1
    assert abs(runner.risk.state.realized_pnl_usd - 277.52) < 1e-6

    # Verify stop-out on both legs counts as 1 trade & 1 consecutive loss (not 2)
    req_counter2 = iter(range(2000, 2050))
    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_counter2), isConnected=lambda: False)
    placed_orders.clear()
    runner.place_bracket_order(sig, quantity=2)
    p1b, p2b = runner._active_parent_orders
    for p_ord in (p1b, p2b):
        runner._on_exec_details(
            SimpleNamespace(),
            SimpleNamespace(contract=runner.contract, execution=SimpleNamespace(orderId=p_ord.orderId, side="BOT", shares=1, price=25000.0, time=fill_t)),
        )
    sl1, sl2 = runner._active_stop_orders
    runner._on_commission_report(
        SimpleNamespace(),
        SimpleNamespace(execution=SimpleNamespace(orderId=sl1.orderId, shares=1, price=24980.0, time=fill_t)),
        SimpleNamespace(realizedPNL=-41.24, commission=1.24),
    )
    assert runner.risk.state.trades_taken == 1  # Still waiting for sl2 commission report
    runner._on_commission_report(
        SimpleNamespace(),
        SimpleNamespace(execution=SimpleNamespace(orderId=sl2.orderId, shares=1, price=24980.0, time=fill_t)),
        SimpleNamespace(realizedPNL=-41.24, commission=1.24),
    )
    assert runner.risk.state.trades_taken == 2
    assert runner.risk.state.consecutive_losses == 1  # 1 losing trade, NOT 2!
    assert abs(runner.risk.state.realized_pnl_usd - (277.52 - 82.48)) < 1e-6


def test_v42_execution_bugfixes_self_heal_race_and_tp_reanchor_transmit(tmp_path) -> None:
    """Verify max_atr_points=72.0, transmit=True & dead-order skipping on re-anchor, and TP fill self-heal race block."""
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    # 1. Config ATR cap tuned to 72.0 (2Y RTH-Only global optimum preserving [58-72] trend runners while blocking >=75 panic whipsaws)
    cfg = BotConfig()
    assert cfg.strategy.max_atr_points == 72.0

    # 2. Re-anchoring transmits TP orders (transmit=True) & skips terminal orders from ib.trades()
    cfg2 = BotConfig()
    cfg2.risk.fixed_contracts = 2
    cfg2.risk.max_daily_loss_usd = 500.0
    cfg2.risk.enable_partial_tp = True
    runner = IBKRNQBotRunner(cfg2, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_reanchor"), timezone="America/New_York")
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None

    req_counter = iter(range(3000, 3050))
    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_counter), isConnected=lambda: False)
    placed_orders = []
    runner.ib.placeOrder = lambda c, o: placed_orders.append(o) or SimpleNamespace(order=o)
    runner.ib.openTrades = lambda: []
    runner.ib.trades = lambda: []

    sig = TradeSignal(
        timestamp=pd.Timestamp("2026-11-18 11:00:00-05:00"),
        direction="LONG",
        reason="Bullish Pullback",
        entry_price=25000.0,
        stop_loss=24980.0,
        take_profit=25060.0,
        stop_distance_points=20.0,
        atr=30.0,
        rsi=55.0,
        vwap=24995.0,
        ema_fast=24998.0,
        ema_slow=24992.0,
    )
    runner.place_bracket_order(sig, quantity=2)
    sl1, sl2 = runner._active_stop_orders
    tp1 = runner._active_tp1_order
    tp2 = runner._active_tp_order
    p1 = runner._active_parent_orders[0]

    # Simulate Leg 2 stop sl2 already cancelled in IBKR trades() (absent from openTrades())
    runner.ib.trades = lambda: [
        SimpleNamespace(contract=runner.contract, order=sl2, orderStatus=SimpleNamespace(status="Cancelled")),
        SimpleNamespace(contract=runner.contract, order=sl1, orderStatus=SimpleNamespace(status="Submitted")),
    ]
    placed_orders.clear()
    fill_t = pd.Timestamp("2026-11-18 16:00:05", tz="UTC")
    runner._on_exec_details(
        SimpleNamespace(),
        SimpleNamespace(contract=runner.contract, execution=SimpleNamespace(orderId=p1.orderId, side="BOT", shares=1, price=25001.0, time=fill_t)),
    )
    assert tp1.transmit is True
    assert tp2.transmit is True
    assert sl1.transmit is True
    assert tp1 in placed_orders and tp2 in placed_orders and sl1 in placed_orders
    assert sl2.orderId not in [getattr(o, "orderId", None) for o in placed_orders]

    # 3. TP closing fill blocks orphan self-healing StopOrder even if ib.positions() is briefly stale
    cfg_d = BotConfig()
    cfg_d.contract.symbol = "NQ"
    cfg_d.risk.fixed_contracts = 1
    cfg_d.risk.enable_partial_tp = False
    cfg_d.risk.max_daily_loss_usd = 2500.0
    runner_d = IBKRNQBotRunner(cfg_d, mode="paper")
    runner_d.journal = TradeJournal(base_dir=str(tmp_path / "j_race"), timezone="America/New_York")
    runner_d.contract = Future(conId=563947726, symbol="NQ", localSymbol="NQZ6", multiplier="20", exchange="CME", currency="USD")
    runner_d._send_discord_alert = lambda *a, **k: None
    runner_d._generate_trade_chart = lambda *a, **k: None

    req_counter_d = iter(range(4000, 4050))
    runner_d.ib.client = SimpleNamespace(getReqId=lambda: next(req_counter_d), isConnected=lambda: False)
    placed_d = []
    cancelled_d = []
    lingering_ord = SimpleNamespace(orderId=4999, orderType="STP")
    open_trades_d = []
    runner_d.ib.placeOrder = lambda c, o: placed_d.append(o) or SimpleNamespace(order=o)
    runner_d.ib.cancelOrder = lambda o: cancelled_d.append(o)
    runner_d.ib.openTrades = lambda: open_trades_d
    runner_d.ib.trades = lambda: open_trades_d
    runner_d.ib.positions = lambda: []

    sig_d = TradeSignal(
        timestamp=pd.Timestamp("2026-11-18 12:18:00-05:00"),
        direction="LONG",
        reason="Bullish Pullback",
        entry_price=27143.5,
        stop_loss=27103.5,
        take_profit=27263.5,
        stop_distance_points=40.0,
        atr=50.2,
        rsi=62.4,
        vwap=27112.4,
        ema_fast=27135.0,
        ema_slow=27125.0,
    )
    runner_d.place_bracket_order(sig_d, quantity=1)
    p_d = runner_d._active_parent_orders[0]
    tp_d = runner_d._active_tp_order
    fill_d_t = pd.Timestamp("2026-11-18 17:18:07", tz="UTC")
    runner_d._on_exec_details(
        SimpleNamespace(),
        SimpleNamespace(contract=runner_d.contract, execution=SimpleNamespace(orderId=p_d.orderId, side="BOT", shares=1, price=27143.75, time=fill_d_t)),
    )

    # TP Limit fills via execDetails BEFORE commissionReport; positions() is momentarily stale at +1
    placed_d.clear()
    runner_d.ib.positions = lambda: [SimpleNamespace(contract=runner_d.contract, position=1.0)]
    tp_fill_t = pd.Timestamp("2026-11-18 17:26:04", tz="UTC")
    tp_exit_exec = SimpleNamespace(orderId=tp_d.orderId, side="SLD", shares=1, price=27263.50, time=tp_fill_t)
    runner_d._on_exec_details(SimpleNamespace(), SimpleNamespace(contract=runner_d.contract, execution=tp_exit_exec))

    ts_bars = pd.date_range("2026-11-18 15:30:00", periods=60, freq="2min", tz="UTC")
    bar_df = pd.DataFrame(
        {
            "timestamp": ts_bars,
            "open": [27200.0 + i * 0.5 for i in range(60)],
            "high": [27210.0 + i * 0.5 for i in range(60)],
            "low": [27190.0 + i * 0.5 for i in range(60)],
            "close": [27205.0 + i * 0.5 for i in range(60)],
            "volume": [1000] * 60,
        }
    )
    runner_d._on_bar_update(bar_df, has_new_bar=True)
    assert len(placed_d) == 0  # NO orphan self-healed StopOrder submitted!

    # Lingering open order on same contract is cancelled when full trade closes in _on_commission_report
    open_trades_d.append(
        SimpleNamespace(contract=runner_d.contract, order=lingering_ord, orderStatus=SimpleNamespace(status="Submitted"))
    )
    runner_d._on_commission_report(
        SimpleNamespace(),
        SimpleNamespace(execution=tp_exit_exec),
        SimpleNamespace(realizedPNL=2390.52, commission=2.24),
    )
    assert lingering_ord in cancelled_d
    assert runner_d.risk.state.trades_taken == 1
    assert abs(runner_d.risk.state.realized_pnl_usd - 2390.52) < 1e-6


def test_p1_entry_guards_and_p3_dynamic_sl_cap(tmp_path) -> None:
    """Verify P1 marketable-limit/fast-cancel/runaway-cancel/60s-timeout/fill-safety and P3_SL ATR>60 cap."""
    import json
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    # 1. Config defaults match P1 + P3_SL
    cfg = BotConfig()
    assert cfg.risk.entry_limit_slippage_ticks == 8
    assert cfg.risk.cancel_unfilled_entry_bars == 1
    assert cfg.risk.cancel_unfilled_entry_seconds == 60.0
    assert cfg.risk.runaway_cancel_points == 15.0
    assert cfg.risk.max_stop_points == 40.0
    assert cfg.risk.high_vol_atr_threshold == 60.0
    assert cfg.risk.high_vol_max_stop_points == 48.0

    # 2. P3_SL in NQIntradayStrategy.evaluate_bar: ATR=55 -> SL=40.0, ATR=65 -> SL=48.0
    strat = NQIntradayStrategy(cfg.strategy, cfg.risk, cfg.contract)
    n_bars = 70
    ts_rth = pd.date_range("2026-11-20 09:30:00", periods=n_bars, freq="2min", tz="America/New_York")
    base_df = pd.DataFrame(
        {
            "timestamp": ts_rth,
            "open": [25000.0 + i * 2.0 for i in range(n_bars)],
            "high": [25015.0 + i * 2.0 for i in range(n_bars)],
            "low": [24995.0 + i * 2.0 for i in range(n_bars)],
            "close": [25010.0 + i * 2.0 for i in range(n_bars)],
            "volume": [1500.0] * n_bars,
        }
    )
    enriched = strat.prepare_dataframe(base_df)
    idx = n_bars - 1
    prev_idx = idx - 1
    enriched.at[prev_idx, "high"] = 25140.0
    enriched.at[idx, "open"] = 25130.0
    enriched.at[idx, "low"] = 25128.0
    enriched.at[idx, "close"] = 25150.0
    enriched.at[idx, "high"] = 25152.0
    enriched.at[idx, "ema_fast"] = 25132.0
    enriched.at[idx, "ema_slow"] = 25120.0
    enriched.at[idx, "ema_trend"] = 25080.0
    enriched.at[idx, "vwap"] = 25090.0
    enriched.at[idx, "vwap_z"] = 1.10
    enriched.at[idx, "rsi"] = 58.0
    enriched.at[idx, "vol_ratio"] = 1.25
    enriched.at[idx, "ema_spread_atr"] = 0.25
    enriched.at[idx, "slow_slope_atr"] = 0.20
    enriched.at[idx, "body_ratio"] = 0.80
    enriched.at[idx, "upper_wick_ratio"] = 0.08
    enriched.at[idx, "lower_wick_ratio"] = 0.08
    enriched.at[idx, "pdh"] = 26000.0
    enriched.at[idx, "pdl"] = 24000.0
    enriched.at[idx, "orb_high"] = float("nan")
    enriched.at[idx, "orb_low"] = float("nan")

    enriched.at[idx, "atr"] = 55.0
    sig_normal = strat.evaluate_bar(enriched, idx=idx)
    assert sig_normal is not None
    assert sig_normal.stop_distance_points == 40.0

    enriched.at[idx, "atr"] = 65.0
    sig_high_vol = strat.evaluate_bar(enriched, idx=idx)
    assert sig_high_vol is not None
    assert sig_high_vol.stop_distance_points == 48.0

    # Helper to read logged entry_cancelled events from journal
    def _read_cancel_events(j_dir) -> list[dict]:
        evs = []
        for p in sorted((j_dir / "events").glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("event") == "entry_cancelled":
                        evs.append(rec)
        return evs

    # 3. P1 Marketable StopLimitOrder pricing + 4. Intra-bar Runaway Cancel (>=15 pts)
    j_dir = tmp_path / "j_p1"
    cfg_r = BotConfig()
    cfg_r.risk.fixed_contracts = 1
    cfg_r.risk.enable_partial_tp = False
    cfg_r.risk.max_daily_loss_usd = 2500.0
    runner = IBKRNQBotRunner(cfg_r, mode="paper")
    runner.journal = TradeJournal(base_dir=str(j_dir), timezone="America/New_York")
    runner.contract = Future(conId=563947726, symbol="NQ", localSymbol="NQZ6", multiplier="20", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None

    req_counter = iter(range(5000, 5200))
    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_counter), isConnected=lambda: False)
    placed_orders = []
    cancelled_orders = []
    open_trades = []

    def _fake_place_order(c, o):
        placed_orders.append(o)
        tr = SimpleNamespace(contract=c, order=o, orderStatus=SimpleNamespace(status="Submitted"))
        open_trades.append(tr)
        return tr

    runner.ib.placeOrder = _fake_place_order
    runner.ib.cancelOrder = lambda o: cancelled_orders.append(o)
    runner.ib.openTrades = lambda: list(open_trades)
    runner.ib.trades = lambda: list(open_trades)
    runner.ib.positions = lambda: []

    now_utc = pd.Timestamp.now(tz="UTC")
    curr_forming_ts = now_utc.floor("2min")
    sig_closed_ts = curr_forming_ts - pd.Timedelta(minutes=2)
    runner._last_processed_bar_time = sig_closed_ts
    runner.bar_count = 60

    sig_short = TradeSignal(
        timestamp=sig_closed_ts,
        direction="SHORT",
        reason="Bearish Pullback",
        entry_price=25616.25,
        stop_loss=25664.25,
        take_profit=25472.25,
        stop_distance_points=48.0,
        atr=62.5,
        rsi=38.0,
        vwap=25800.0,
        ema_fast=25620.0,
        ema_slow=25645.0,
    )
    runner.place_bracket_order(sig_short, quantity=1)
    p_short = runner._active_parent_order
    assert p_short.lmtPrice == 25614.25  # -2.00 pts marketable SHORT limit
    assert p_short.auxPrice == 25619.75  # +3.50 pts collar stop trigger

    # Check LONG limit/collar symmetry before testing runaway cancel
    placed_orders.clear()
    open_trades.clear()
    sig_long = TradeSignal(
        timestamp=sig_closed_ts,
        direction="LONG",
        reason="Bullish Pullback",
        entry_price=25000.00,
        stop_loss=24960.00,
        take_profit=25120.00,
        stop_distance_points=40.0,
        atr=45.0,
        rsi=58.0,
        vwap=24980.0,
        ema_fast=24998.0,
        ema_slow=24990.0,
    )
    runner.place_bracket_order(sig_long, quantity=1)
    p_long = runner._active_parent_order
    assert p_long.lmtPrice == 25002.00  # +2.00 pts marketable LONG limit
    assert p_long.auxPrice == 24996.50  # -3.50 pts collar stop trigger

    # Re-submit SHORT @ 25616.25 and feed forming bar where price runs -21.25 pts (low=25595.00) without fill
    placed_orders.clear()
    cancelled_orders.clear()
    open_trades.clear()
    runner.place_bracket_order(sig_short, quantity=1)
    placed_orders.clear()

    forming_df = pd.DataFrame(
        {
            "timestamp": [sig_closed_ts, curr_forming_ts],
            "open": [25650.0, 25613.0],
            "high": [25652.0, 25613.5],
            "low": [25614.0, 25595.0],   # 25616.25 - 25595.00 = +21.25 pts favorable move >= 15.0 pts!
            "close": [25616.25, 25598.0],
            "volume": [1200.0, 400.0],
        }
    )
    runner._on_bar_update(forming_df, has_new_bar=True)
    assert len(cancelled_orders) == 3  # parent, TP, SL cancelled via cancelOrder
    assert not any(getattr(o, "orderType", "") == "MKT" for o in placed_orders)  # ZERO MarketOrders!
    assert runner._active_parent_order is None
    cancels = _read_cancel_events(j_dir)
    assert len(cancels) == 1
    assert cancels[-1]["cancel_trigger"] == "runaway_price"

    # 5. P1 60-second Timeout Cancel (without runaway move)
    placed_orders.clear()
    cancelled_orders.clear()
    open_trades.clear()
    runner.place_bracket_order(sig_long, quantity=1)
    placed_orders.clear()
    runner._signal_submitted_utc = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=65)
    forming_flat_df = pd.DataFrame(
        {
            "timestamp": [sig_closed_ts, curr_forming_ts],
            "open": [24995.0, 24999.0],
            "high": [25001.0, 25001.0],   # only +1.0 pt favorable move < 15.0 pts
            "low": [24992.0, 24996.0],
            "close": [25000.0, 24998.0],
            "volume": [1000.0, 250.0],
        }
    )
    runner._on_bar_update(forming_flat_df, has_new_bar=True)
    assert len(cancelled_orders) == 3
    assert not any(getattr(o, "orderType", "") == "MKT" for o in placed_orders)
    assert runner._active_parent_order is None
    cancels = _read_cancel_events(j_dir)
    assert len(cancels) == 2
    assert cancels[-1]["cancel_trigger"] == "timeout_seconds"

    # 6. P1 Safety Guard on Filled Position: NEVER cancel when filled_qty > 0 or live position exists
    placed_orders.clear()
    cancelled_orders.clear()
    open_trades.clear()
    runner.place_bracket_order(sig_short, quantity=1)
    runner._signal_submitted_utc = pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=95)
    runner._current_trade_filled_qty = 1
    assert runner._check_pending_entry_guards(forming_df) is False
    assert cancelled_orders == []

    runner._current_trade_filled_qty = 0
    runner._entry_fill_handled = False
    runner.ib.positions = lambda: [SimpleNamespace(contract=runner.contract, position=-1.0)]
    assert runner._check_pending_entry_guards(forming_df) is False
    assert cancelled_orders == []


def test_backtester_realistic_limit_execution_p1() -> None:
    """Verify Backtester(use_limit_execution=True) models 2pt marketable fills, re-anchoring, and runaway cancel."""
    from backtest import Backtester
    from strategy import TradeSignal

    cfg = BotConfig()
    cfg.risk.fixed_contracts = 1
    cfg.risk.enable_partial_tp = False
    cfg.risk.max_daily_loss_usd = 500.0

    # Scenario 1: SHORT signal @ 25616.25 (lmt=25614.25), next bar opens -1.25 pts below at 25615.0 ->
    # fills at 25614.75 (25615.0 - 0.25 slippage), re-anchors SL to 25654.75 (+40) and TP to 25494.75 (-120).
    ts1 = pd.date_range("2026-11-20 12:00:00", periods=3, freq="2min", tz="America/New_York").tz_convert("UTC")
    df_gap = pd.DataFrame(
        {
            "timestamp": ts1,
            "open": [25660.0, 25615.0, 25550.0],
            "high": [25662.0, 25620.0, 25560.0],
            "low": [25614.0, 25548.0, 25490.0],
            "close": [25616.25, 25555.0, 25494.0],
            "volume": [1000, 1200, 1400],
        }
    )
    bt1 = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1, use_limit_execution=True)
    bt1.strategy.prepare_dataframe = lambda d: d
    bt1.strategy.evaluate_bar = lambda d, idx=-1: (
        TradeSignal(
            timestamp=d.iloc[idx]["timestamp"],
            direction="SHORT",
            reason="Bearish Pullback",
            entry_price=25616.25,
            stop_loss=25656.25,
            take_profit=25496.25,
            stop_distance_points=40.0,
            atr=50.0,
            rsi=40.0,
            vwap=25700.0,
            ema_fast=25625.0,
            ema_slow=25645.0,
        )
        if idx == 0
        else None
    )
    res1 = bt1.run(df_gap)
    assert len(res1["trades"]) == 1
    tr1 = res1["trades"][0]
    assert tr1.entry_price == 25614.75
    assert tr1.take_profit == 25494.75  # re-anchored -120.0 pts from exact fill 25614.75
    assert tr1.exit_reason == "Take Profit"
    assert tr1.exit_price == 25494.75

    # Scenario 2: SHORT @ 25616.25 (lmt=25614.25), Bar 1 gaps below limit (open=25613.0) and runs -21.25 pts
    # (low=25595.0) before bouncing back up through 25614.25 -> runaway >= 15pt cancels pending order cleanly!
    df_runaway = pd.DataFrame(
        {
            "timestamp": ts1,
            "open": [25660.0, 25613.0, 25610.0],
            "high": [25662.0, 25620.0, 25670.0],
            "low": [25614.0, 25595.0, 25605.0],
            "close": [25616.25, 25618.0, 25665.0],
            "volume": [1000, 1200, 1400],
        }
    )
    bt2 = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1, use_limit_execution=True)
    bt2.strategy.prepare_dataframe = lambda d: d
    bt2.strategy.evaluate_bar = bt1.strategy.evaluate_bar
    res2 = bt2.run(df_runaway)
    assert len(res2["trades"]) == 0


def test_mr_b_signal_filters_sl_cap_and_causal_daily_ema50() -> None:
    """Verify MR-B ATR% [0.050, 0.150) gate, causal daily EMA50_d regime, SL=min(2*ATR,45), and VWAP RR>=0.80."""
    from indicators import compute_daily_ema_regime

    # 1. Causal daily EMA50_d check (today's close must NEVER affect today's regime)
    dates = pd.bdate_range("2026-06-01", periods=60).date
    closes_up = pd.Series([19000.0 + i * 15.0 for i in range(60)], index=dates)
    reg1 = compute_daily_ema_regime(closes_up, ema_period=50)
    assert bool(reg1.iloc[-1]["daily_bull_50"]) is True
    assert reg1.iloc[-1]["daily_prev_close"] == closes_up.iloc[-2]

    # Crash last day's close far below EMA50 -> today's regime (-1) MUST stay unchanged!
    closes_crash_last = closes_up.copy()
    closes_crash_last.iloc[-1] = 15000.0
    reg2 = compute_daily_ema_regime(closes_crash_last, ema_period=50)
    assert bool(reg2.iloc[-1]["daily_bull_50"]) is True

    # Fail-closed check: < 50 prior days must NEVER enable daily_bull_50
    reg_short = compute_daily_ema_regime(closes_up.iloc[:30], ema_period=50)
    assert bool(reg_short["daily_bull_50"].any()) is False

    # 2. Signal filter checks (with >= 55-bar warmup + fail-closed <55-bar guard)
    cfg = BotConfig()
    cfg.strategy.enable_mr_b = True
    cfg.strategy.mr_b_max_sl_points = 45.0
    strat = NQIntradayStrategy(cfg.strategy, cfg.risk, cfg.contract)

    n_bars = 60
    ts = pd.date_range("2026-10-20 09:30:00", periods=n_bars, freq="2min", tz="America/New_York").tz_convert("UTC")
    opens = [25000.0] * (n_bars - 3) + [25010.0, 25005.0, 24992.0]
    highs = [25005.0] * (n_bars - 3) + [25012.0, 25006.0, 25004.0]
    lows = [24995.0] * (n_bars - 3) + [24998.0, 24990.0, 24991.0]
    closes = [25000.0] * (n_bars - 3) + [25000.0, 24994.0, 25000.0]
    vz = [0.0] * (n_bars - 3) + [-1.8, -2.2, -2.1]
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,  # final bar > open (24992) and > prev close (24994)
            "volume": [1000.0] * (n_bars - 3) + [1000.0, 1100.0, 1200.0],
            "vwap": [25050.0] * n_bars,
            "vwap_z": vz,
            "atr": [30.0] * n_bars,
            "atr_pct": [0.120] * n_bars,
            "rsi": [40.0] * (n_bars - 2) + [38.0, 42.0],
            "ema_fast": [25010.0] * (n_bars - 2) + [25005.0, 25003.0],
            "ema_slow": [25020.0] * (n_bars - 2) + [25015.0, 25012.0],
            "daily_bull_50": [True] * n_bars,
        }
    )

    # Insufficient warmup (< 55 bars) fails closed
    assert strat.evaluate_mr_b_bar(df.iloc[10:].reset_index(drop=True), idx=-1) is None

    # SL cap: 2 * 30 = 60 -> capped at 45.0 pts; fixed VWAP TP = 25050.0 (RR = 50/45 = 1.11 >= 0.80)
    sig = strat.evaluate_mr_b_bar(df, idx=-1)
    assert sig is not None
    assert sig.strategy_id == "MR-B"
    assert sig.direction == "LONG"
    assert sig.stop_distance_points == 45.0
    assert sig.stop_loss == 24955.0
    assert sig.take_profit == 25050.0

    last_i = n_bars - 1
    # Half-open ATR% bounds [0.050, 0.150)
    df_lo = df.copy()
    df_lo.at[last_i, "atr_pct"] = 0.049
    assert strat.evaluate_mr_b_bar(df_lo, idx=-1) is None

    df_exact_lo = df.copy()
    df_exact_lo.at[last_i, "atr_pct"] = 0.050
    df_exact_lo.at[last_i, "atr"] = 12.5
    sig_lo = strat.evaluate_mr_b_bar(df_exact_lo, idx=-1)
    assert sig_lo is not None and sig_lo.stop_distance_points == 25.0

    df_hi = df.copy()
    df_hi.at[last_i, "atr_pct"] = 0.150
    assert strat.evaluate_mr_b_bar(df_hi, idx=-1) is None

    # Bull50 False or override False blocks signal
    assert strat.evaluate_mr_b_bar(df, idx=-1, daily_bull_50=False) is None

    # Min RR < 0.80 blocks signal (sl_dist=45, VWAP distance=30 -> RR=0.67 < 0.80)
    df_rr = df.copy()
    df_rr.at[last_i, "vwap"] = 25030.0
    assert strat.evaluate_mr_b_bar(df_rr, idx=-1) is None

    # SL floor 8.0 pts
    df_floor = df.copy()
    df_floor.at[last_i, "atr"] = 3.0
    df_floor.at[last_i, "atr_pct"] = 0.060
    df_floor.at[last_i, "vwap"] = 25010.0  # RR = 10/8 = 1.25 >= 0.80
    sig_floor = strat.evaluate_mr_b_bar(df_floor, idx=-1)
    assert sig_floor is not None and sig_floor.stop_distance_points == 8.0


def test_mr_b_separate_risk_counters_and_shared_kill_switch(tmp_path) -> None:
    """Verify isolated MR-B daily counters, v4.2 independence, FOMC guards, and shared $1000 kill-switch."""
    from economic_calendar import EconomicCalendar

    cal = EconomicCalendar(cache_path=str(tmp_path / "ff.json"), report_path=None)
    cal.load_events_from_list(
        [
            {"title": "FOMC Statement", "country": "USD", "date": "2027-02-03T14:00:00-05:00", "impact": "High"},
            {"title": "FOMC Meeting Minutes", "country": "USD", "date": "2027-02-24T14:00:00-05:00", "impact": "High"},
        ]
    )
    cfg = BotConfig()
    cfg.strategy.enable_mr_b = True
    cfg.risk.fixed_contracts = 2
    cfg.risk.mr_b_contracts = 2
    cfg.risk.max_daily_loss_usd = 1000.0
    cfg.risk.max_consecutive_losses = 2
    rm = RiskManager(cfg.risk, cfg.contract, calendar=cal)

    # 1. FOMC blackout & flatten checks (static 2026-10-28 + live 2027-02-03, ignoring FOMC Minutes on 2027-02-24)
    assert rm.is_fomc_day(pd.Timestamp("2026-10-28 13:56:00-04:00")) is True
    assert rm.should_flatten_mr_b_fomc(pd.Timestamp("2026-10-28 13:56:00-04:00")) is True
    assert rm.can_open_mr_b_trade(pd.Timestamp("2026-10-28 13:52:00-04:00"), 10)[0] is False
    assert rm.is_fomc_day(pd.Timestamp("2027-02-03 13:56:00-05:00")) is True
    assert rm.is_fomc_day(pd.Timestamp("2027-02-24 13:56:00-05:00")) is False

    # 2. MR-B loss blocks MR-B (1/1) while leaving v4.2 counters completely clean
    ts_ok = pd.Timestamp("2026-10-20 11:45:00-04:00")  # inside EU Close blackout (blocks v4.2), valid for MR-B
    assert rm.can_open_trade(ts_ok, 20)[0] is False
    assert rm.can_open_mr_b_trade(ts_ok, 20)[0] is True

    rm.record_trade_closed(-182.48, exit_bar_index=25, strategy_id="MR-B")
    assert rm.state.mr_b_losses == 1
    assert rm.state.mr_b_trades_taken == 1
    assert rm.state.rth_trades_taken == 0
    assert rm.state.consecutive_losses == 0
    assert rm.state.last_exit_bar_index == -999
    assert rm.state.rth_realized_pnl_usd == -182.48
    assert rm.can_open_mr_b_trade(pd.Timestamp("2026-10-20 12:15:00-04:00"), 40)[0] is False
    assert rm.can_open_trade(pd.Timestamp("2026-10-20 12:00:00-04:00"), 26)[0] is True  # zero cooldown leak

    # 3. Next day: v4.2 hits 2 consecutive losses (-$300) -> halts v4.2 ONLY; MR-B stays active until -$1000 shared limit
    ts_d2 = pd.Timestamp("2026-10-21 10:30:00-04:00")
    assert rm.can_open_mr_b_trade(ts_d2, 50)[0] is True
    rm.record_trade_closed(-150.0, exit_bar_index=55, strategy_id="v4.2")
    rm.record_trade_closed(-150.0, exit_bar_index=65, strategy_id="v4.2")
    assert rm.state.halted is True
    assert rm.state.account_halted is False
    assert rm.can_open_trade(pd.Timestamp("2026-10-21 10:50:00-04:00"), 75)[0] is False
    assert rm.can_open_mr_b_trade(pd.Timestamp("2026-10-21 11:00:00-04:00"), 80)[0] is True

    # 4. Shared account daily kill-switch (-$1000) blocks BOTH strategies
    rm.record_trade_closed(-710.0, exit_bar_index=90, strategy_id="MR-B")
    assert rm.state.account_halted is True
    assert rm.can_open_trade(pd.Timestamp("2026-10-21 12:10:00-04:00"), 100)[0] is False
    assert rm.can_open_mr_b_trade(pd.Timestamp("2026-10-21 12:10:00-04:00"), 100)[0] is False


def test_backtester_dual_strategy_preempt_be_time_exit_and_fomc() -> None:
    """Verify Backtester unified v4.2 + MR-B execution: single 2ct VWAP TP, +0.6R BE, 45b TIME, PREEMPT_V42, FOMC_FLAT."""
    from backtest import Backtester
    from strategy import TradeSignal

    # Scenario A: MR-B 2 MNQ no scale-out, +0.6R -> +1.5b BE, skips 6-bar decay, exits at 45 bars (TIME)
    cfg = BotConfig()
    cfg.strategy.enable_mr_b = True
    cfg.risk.fixed_contracts = 2
    cfg.risk.mr_b_contracts = 2
    cfg.risk.enable_partial_tp = True
    cfg.risk.max_daily_loss_usd = 1000.0

    ts_a = pd.date_range("2026-10-20 10:20:00", periods=48, freq="2min", tz="America/New_York").tz_convert("UTC")
    closes_a = [25000.0] * 48
    closes_a[5] = 25026.0  # >= +0.6R (24 pts) on bar 5 close -> moves SL to 25000.25 + 1.5 = 25001.75
    for k in range(6, 48):
        closes_a[k] = 25015.0  # holds cleanly above BE (25001.75) and below fixed VWAP TP (25050.0)
    df_a = pd.DataFrame(
        {
            "timestamp": ts_a,
            "open": closes_a,
            "high": [c + 3.0 for c in closes_a],
            "low": [c - 3.0 for c in closes_a],
            "close": closes_a,
            "volume": [1000.0] * 48,
        }
    )
    bt_a = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1)
    bt_a.strategy.prepare_dataframe = lambda d: d
    bt_a.strategy.evaluate_bar = lambda d, idx=-1: None
    bt_a.strategy.evaluate_mr_b_bar = lambda d, idx=-1, daily_bull_50=None: (
        TradeSignal(
            timestamp=d.iloc[idx]["timestamp"],
            direction="LONG",
            reason="MR-B Test",
            entry_price=25000.0,
            stop_loss=24960.0,
            take_profit=25050.0,
            stop_distance_points=40.0,
            atr=25.0,
            rsi=40.0,
            vwap=25050.0,
            ema_fast=25010.0,
            ema_slow=25020.0,
            strategy_id="MR-B",
        )
        if idx == 0
        else None
    )
    res_a = bt_a.run(df_a)
    assert len(res_a["trades"]) == 1
    tr_a = res_a["trades"][0]
    assert tr_a.strategy_id == "MR-B"
    assert tr_a.contracts == 2
    assert tr_a.take_profit == 25050.0
    assert tr_a.stop_loss == 25001.75
    assert tr_a.exit_reason == "TIME"
    assert tr_a.exit_time == ts_a[45]

    # Scenario B: PREEMPT_V42 + 0 overlaps + v4.2 flat-bar priority
    # Bar 4 drops to hit both TP1 (+2R=24939.75) and Runner TP2 (+5R=24849.75); bar 10 test runs to EOD
    ts_b = list(pd.date_range("2026-10-20 10:20:00", periods=14, freq="2min", tz="America/New_York").tz_convert("UTC")) + [
        pd.Timestamp("2026-10-20 15:56:00", tz="America/New_York").tz_convert("UTC")
    ]
    df_b = pd.DataFrame(
        {
            "timestamp": ts_b,
            "open": [25000.0] * 15,
            "high": [25005.0] * 15,
            "low": [24995.0] * 15,
            "close": [25000.0] * 15,
            "volume": [1000.0] * 15,
        }
    )
    df_b.at[4, "low"] = 24845.0
    df_b.at[4, "close"] = 24850.0

    bt_b = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1)
    bt_b.strategy.prepare_dataframe = lambda d: d
    bt_b.strategy.evaluate_bar = lambda d, idx=-1: (
        TradeSignal(
            timestamp=d.iloc[idx]["timestamp"],
            direction="SHORT",
            reason="v4.2 Test",
            entry_price=25000.0,
            stop_loss=25030.0,
            take_profit=24990.0,
            stop_distance_points=30.0,
            atr=25.0,
            rsi=42.0,
            vwap=25010.0,
            ema_fast=24995.0,
            ema_slow=25005.0,
            strategy_id="v4.2",
        )
        if idx in (2, 10)
        else None
    )
    bt_b.strategy.evaluate_mr_b_bar = lambda d, idx=-1, daily_bull_50=None: (
        TradeSignal(
            timestamp=d.iloc[idx]["timestamp"],
            direction="LONG",
            reason="MR-B Test",
            entry_price=25000.0,
            stop_loss=24960.0,
            take_profit=25050.0,
            stop_distance_points=40.0,
            atr=25.0,
            rsi=40.0,
            vwap=25050.0,
            ema_fast=25010.0,
            ema_slow=25020.0,
            strategy_id="MR-B",
        )
        if idx in (0, 10)
        else None
    )
    res_b = bt_b.run(df_b)
    trades_b = res_b["trades"]
    assert trades_b[0].strategy_id == "MR-B" and trades_b[0].exit_reason == "PREEMPT_V42"
    assert trades_b[1].strategy_id == "v4.2"
    assert trades_b[0].exit_time <= trades_b[1].entry_time  # strict 0-overlap guarantee
    # Flat bar 10 where both v4.2 and MR-B signal: v4.2 takes strict priority
    assert trades_b[-1].strategy_id == "v4.2" and trades_b[-1].entry_time == ts_b[10]

    # Scenario C: Pre-FOMC 13:56 ET Flatten
    ts_fomc = pd.date_range("2026-10-28 13:44:00", periods=10, freq="2min", tz="America/New_York").tz_convert("UTC")
    df_c = pd.DataFrame(
        {
            "timestamp": ts_fomc,
            "open": [25000.0] * 10,
            "high": [25005.0] * 10,
            "low": [24995.0] * 10,
            "close": [25000.0] * 10,
            "volume": [1000.0] * 10,
        }
    )
    bt_c = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1)
    bt_c.strategy.prepare_dataframe = lambda d: d
    bt_c.strategy.evaluate_bar = lambda d, idx=-1: None
    bt_c.strategy.evaluate_mr_b_bar = lambda d, idx=-1, daily_bull_50=None: (
        TradeSignal(
            timestamp=d.iloc[idx]["timestamp"],
            direction="LONG",
            reason="MR-B FOMC Test",
            entry_price=25000.0,
            stop_loss=24960.0,
            take_profit=25050.0,
            stop_distance_points=40.0,
            atr=25.0,
            rsi=40.0,
            vwap=25050.0,
            ema_fast=25010.0,
            ema_slow=25020.0,
            strategy_id="MR-B",
        )
        if idx == 0
        else None
    )
    res_c = bt_c.run(df_c)
    assert len(res_c["trades"]) == 1
    assert res_c["trades"][0].exit_reason == "FOMC_FLAT"
    assert res_c["metrics"]["by_strategy"]["MR-B"]["trades"] == 1


def test_runner_mr_b_bracket_no_scaleout_reanchor_preempt_and_recovery(tmp_path) -> None:
    """Verify live runner MR-B single-bracket, fixed VWAP TP re-anchor, PREEMPT_V42 flatten/abort, and recovery."""
    from types import SimpleNamespace
    from ib_async import Future, LimitOrder, StopOrder
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.strategy.enable_mr_b = True
    cfg.risk.fixed_contracts = 2
    cfg.risk.mr_b_contracts = 2
    cfg.risk.enable_partial_tp = True
    cfg.risk.max_daily_loss_usd = 1000.0

    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_mrb"), timezone="America/New_York")
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None
    runner._generate_trade_chart = lambda *a, **k: None
    runner._daily_bull_50 = True
    runner._daily_regime_date = pd.Timestamp("2026-10-20").date()

    req_counter = iter(range(7000, 7200))
    placed_orders = []
    open_trades = []
    positions = []

    def _fake_place(c, o):
        placed_orders.append(o)
        if getattr(o, "orderType", "") == "MKT" and positions:
            positions.clear()
            open_trades.clear()
        else:
            open_trades.append(SimpleNamespace(contract=c, order=o, orderStatus=SimpleNamespace(status="Submitted")))
        return SimpleNamespace(contract=c, order=o)

    def _fake_cancel(o):
        open_trades[:] = [t for t in open_trades if getattr(t.order, "orderId", None) != getattr(o, "orderId", None)]

    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_counter), isConnected=lambda: False)
    runner.ib.placeOrder = _fake_place
    runner.ib.cancelOrder = _fake_cancel
    runner.ib.openTrades = lambda: list(open_trades)
    runner.ib.trades = lambda: list(open_trades)
    runner.ib.positions = lambda: list(positions)

    # 1. Single 3-order bracket for 2 MNQ MR-B + orderRef tag
    sig_mrb = TradeSignal(
        timestamp=pd.Timestamp("2026-10-20 10:20:00-04:00"),
        direction="LONG",
        reason="MR-B Dip",
        entry_price=25000.0,
        stop_loss=24955.0,
        take_profit=25050.0,
        stop_distance_points=45.0,
        atr=30.0,
        rsi=40.0,
        vwap=25050.0,
        ema_fast=25010.0,
        ema_slow=25020.0,
        strategy_id="MR-B",
    )
    runner.place_bracket_order(sig_mrb, quantity=2)
    assert len(placed_orders) == 3  # NO partial scale-out split!
    p_mrb, tp_mrb, sl_mrb = placed_orders
    assert p_mrb.totalQuantity == 2
    assert p_mrb.orderRef.startswith("MR-B:")
    assert tp_mrb.lmtPrice == 25050.0
    assert runner._active_tp1_order is None

    # 2. Entry fill @ 25001.00 re-anchors SL to 24956.00 while preserving fixed VWAP TP = 25050.00!
    positions.append(SimpleNamespace(contract=runner.contract, position=2.0, avgCost=25001.0 * 2.0))
    fill_t = pd.Timestamp("2026-10-20 14:20:05", tz="UTC")
    runner._on_exec_details(
        SimpleNamespace(),
        SimpleNamespace(contract=runner.contract, execution=SimpleNamespace(orderId=p_mrb.orderId, side="BOT", shares=2, price=25001.0, time=fill_t)),
    )
    assert sl_mrb.auxPrice == 24956.0
    assert tp_mrb.lmtPrice == 25050.0  # Fixed VWAP TP MUST stay intact!
    assert sig_mrb.take_profit == 25050.0

    # 3. PREEMPT_V42 happy path + delayed MR-B commissionReport must not corrupt active v4.2 trade
    placed_orders.clear()
    v42_sig = TradeSignal(
        timestamp=pd.Timestamp("2026-10-20 10:24:00-04:00"),
        direction="SHORT",
        reason="Bearish Pullback",
        entry_price=24990.0,
        stop_loss=25020.0,
        take_profit=24900.0,
        stop_distance_points=30.0,
        atr=28.0,
        rsi=42.0,
        vwap=25010.0,
        ema_fast=24995.0,
        ema_slow=25005.0,
        strategy_id="v4.2",
    )
    runner.strategy.prepare_dataframe = lambda d: pd.DataFrame(
        {
            "timestamp": d["timestamp"],
            "open": d["open"],
            "high": d["high"],
            "low": d["low"],
            "close": d["close"],
            "volume": d["volume"],
            "vwap": 25010.0,
            "ema_fast": 24995.0,
            "ema_slow": 25005.0,
            "vwap_z": -0.5,
            "hurst": 0.55,
            "kalman_vel_atr": -0.2,
        }
    )
    runner.strategy.evaluate_bar = lambda d, idx=-1: v42_sig
    runner._is_signal_bar_stale = lambda lag: (False, "")
    bar_df = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-10-20 14:22:00", tz="UTC"),
                pd.Timestamp("2026-10-20 14:24:00", tz="UTC"),
            ],
            "open": [25001.0, 24998.0],
            "high": [25003.0, 24999.0],
            "low": [24995.0, 24989.0],
            "close": [24998.0, 24990.0],
            "volume": [1000.0, 1200.0],
        }
    )
    runner._on_bar_update(bar_df, has_new_bar=True)

    # First placed order is MarketOrder flatten for MR-B, followed by 6 orders for 2-ct v4.2 bracket!
    assert placed_orders[0].orderType == "MKT" and placed_orders[0].orderRef == "MR-B:PREEMPT_V42"
    mkt_close_oid = placed_orders[0].orderId
    assert len(placed_orders) == 7
    assert runner._active_strategy_id == "v4.2"
    assert runner._active_signal is v42_sig

    # Now delayed commissionReport arrives for the preempted MR-B MKT order -> goes ONLY to MR-B counters!
    runner._on_commission_report(
        SimpleNamespace(order=placed_orders[0]),
        SimpleNamespace(execution=SimpleNamespace(orderId=mkt_close_oid, shares=2, price=24990.0, time=pd.Timestamp("2026-10-20 14:24:01", tz="UTC"))),
        SimpleNamespace(realizedPNL=-46.48, commission=2.48),
    )
    assert runner.risk.state.mr_b_trades_taken == 1
    assert runner.risk.state.mr_b_losses == 1
    assert runner.risk.state.rth_trades_taken == 0
    assert abs(runner.risk.state.mr_b_realized_pnl_usd - (-46.48)) < 1e-6
    assert runner._active_signal is v42_sig  # Live v4.2 state untouched!

    # 4. PREEMPT_V42 fail-safe abort when IBKR refuses to confirm flat
    runner_abort = IBKRNQBotRunner(cfg, mode="paper")
    runner_abort.contract = runner.contract
    runner_abort._send_discord_alert = lambda *a, **k: None
    runner_abort._active_signal = sig_mrb
    runner_abort._active_strategy_id = "MR-B"
    runner_abort._active_parent_order = p_mrb
    sticky_positions = [SimpleNamespace(contract=runner.contract, position=2.0)]
    abort_placed = []
    runner_abort.ib.positions = lambda: list(sticky_positions)
    runner_abort.ib.openTrades = lambda: []
    runner_abort.ib.client = SimpleNamespace(getReqId=lambda: 8801, isConnected=lambda: False)
    runner_abort.ib.placeOrder = lambda c, o: abort_placed.append(o) or SimpleNamespace(order=o)
    ok_preempt = runner_abort._preempt_mr_b_for_v42(v42_sig, pd.Timestamp("2026-10-20 14:26:00", tz="UTC"), 24990.0, has_pos=True)
    assert ok_preempt is False
    assert len(abort_placed) == 1  # Flatten MarketOrder attempted, ZERO v4.2 brackets submitted!

    # 5. Restart recovery (_recover_active_trade & _restore_daily_risk_state)
    runner_rec = IBKRNQBotRunner(cfg, mode="paper")
    runner_rec.contract = runner.contract
    runner_rec.ib.positions = lambda: [SimpleNamespace(contract=runner.contract, position=2.0, avgCost=25000.0 * 2.0)]
    stp_rec = StopOrder(action="SELL", totalQuantity=2, stopPrice=24955.0)
    stp_rec.orderRef = "MR-B:9001"
    tp_rec = LimitOrder(action="BUY", totalQuantity=2, lmtPrice=25050.0)
    tp_rec.parentId = 9001
    tp_rec.orderRef = "MR-B:9001"
    runner_rec.ib.reqAllOpenOrders = lambda: [
        SimpleNamespace(contract=runner.contract, order=stp_rec),
        SimpleNamespace(contract=runner.contract, order=tp_rec),
    ]
    runner_rec._recover_active_trade()
    assert runner_rec._active_strategy_id == "MR-B"
    assert runner_rec._active_signal.strategy_id == "MR-B"
    assert runner_rec._tp1_filled is False

    now_rth_utc = pd.Timestamp.now(tz="America/New_York").replace(hour=11, minute=0, second=0, microsecond=0).tz_convert("UTC")
    j_rec = TradeJournal(base_dir=str(tmp_path / "j_rec_dual"), timezone="America/New_York")
    j_rec.log("trade_closed", bar_ts=now_rth_utc, strategy_id="MR-B", direction="LONG", net_pnl_usd=-120.0)
    j_rec.log("trade_closed", bar_ts=now_rth_utc, strategy_id="v4.2", direction="SHORT", net_pnl_usd=-90.0)
    runner_state = IBKRNQBotRunner(cfg, mode="paper")
    runner_state.journal = j_rec
    runner_state._restore_daily_risk_state()
    assert runner_state.risk.state.mr_b_trades_taken == 1
    assert runner_state.risk.state.mr_b_losses == 1
    assert runner_state.risk.state.trades_taken == 1
    assert runner_state.risk.state.consecutive_losses == 1
    assert abs(runner_state.risk.state.rth_realized_pnl_usd - (-210.0)) < 1e-6

    # 6. Daily EMA50_d TradingView fallback + fail-closed <50 days check
    hist_dates = pd.bdate_range(end="2026-10-19", periods=60)
    tv_daily_ok = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp(d, tz="America/New_York").tz_convert("UTC") for d in hist_dates]
            + [pd.Timestamp("2026-10-20 09:30:00", tz="America/New_York").tz_convert("UTC")],
            "open": [20000.0 + i * 10.0 for i in range(61)],
            "high": [20010.0 + i * 10.0 for i in range(61)],
            "low": [19990.0 + i * 10.0 for i in range(61)],
            "close": [20000.0 + i * 10.0 for i in range(60)] + [15000.0],  # today's uncompleted bar ignored
            "volume": [1000.0] * 61,
        }
    )
    runner_tv = IBKRNQBotRunner(cfg, mode="paper")
    runner_tv.tv_feed = SimpleNamespace(fetch_daily_bars=lambda base_symbol="MNQ", n_bars=150: tv_daily_ok)
    ok_reg = runner_tv._refresh_daily_regime(pd.Timestamp("2026-10-20 10:00:00-04:00"))
    assert ok_reg is True
    assert runner_tv._daily_bull_50 is True

    runner_short = IBKRNQBotRunner(cfg, mode="paper")
    runner_short.tv_feed = SimpleNamespace(fetch_daily_bars=lambda base_symbol="MNQ", n_bars=150: tv_daily_ok.iloc[:10])
    ok_short = runner_short._refresh_daily_regime(pd.Timestamp("2026-10-20 10:00:00-04:00"))
    assert ok_short is False
    assert runner_short._daily_bull_50 is False


def test_collar_35_stale_lag_guard_and_immediate_close_cleanup(tmp_path) -> None:
    """Verify 3.5pt collar, 20s stale-bar guard, immediate exit sibling cancel, and full state reset."""
    import json
    from types import SimpleNamespace
    from ib_async import Future, LimitOrder, StopOrder
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    assert cfg.risk.entry_collar_points == 3.5
    assert cfg.risk.max_signal_bar_lag_sec == 20.0
    cfg.risk.fixed_contracts = 2
    cfg.risk.enable_partial_tp = True
    cfg.risk.max_daily_loss_usd = 1000.0

    # Verify _is_signal_bar_stale blocks all lags > 20s (no 300s bypass)
    runner = IBKRNQBotRunner(cfg, mode="paper")
    assert runner._is_signal_bar_stale(4.0)[0] is False
    stale, reason = runner._is_signal_bar_stale(35.0)
    assert stale is True and "Stale signal bar lag" in reason
    assert runner._is_signal_bar_stale(300.0)[0] is True
    assert runner._is_signal_bar_stale(600.0)[0] is True

    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_lag"), timezone="America/New_York")
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None
    runner._daily_regime_date = pd.Timestamp.now(tz="America/New_York").date()
    runner._daily_bull_50 = False

    req_ids = iter(range(7000, 7200))
    placed_orders = []
    cancelled_orders = []
    open_trades = []
    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_ids), isConnected=lambda: False)
    runner.ib.placeOrder = lambda c, o: placed_orders.append(o) or open_trades.append(
        SimpleNamespace(contract=c, order=o, orderStatus=SimpleNamespace(status="Submitted"))
    )
    runner.ib.cancelOrder = lambda o: cancelled_orders.append(o)
    runner.ib.openTrades = lambda: list(open_trades)
    runner.ib.trades = lambda: list(open_trades)
    runner.ib.positions = lambda: []

    # Prepare two signals matching LONG / SHORT 3.5pt collar
    now_utc = pd.Timestamp.now(tz="UTC")
    stale_closed_ts = now_utc - pd.Timedelta(seconds=155)  # bar end = now - 35s => lag ~35s
    fresh_closed_ts = now_utc - pd.Timedelta(seconds=124)  # bar end = now - 4s  => lag ~4s

    sig_l = TradeSignal(
        timestamp=fresh_closed_ts, direction="LONG", reason="Bullish Pullback",
        entry_price=26300.0, stop_loss=26260.0, take_profit=26500.0,
        stop_distance_points=40.0, atr=45.0, rsi=55.0, vwap=26250.0, ema_fast=26295.0, ema_slow=26280.0,
    )
    sig_s = TradeSignal(
        timestamp=fresh_closed_ts, direction="SHORT", reason="Bearish Pullback",
        entry_price=26300.0, stop_loss=26340.0, take_profit=26100.0,
        stop_distance_points=40.0, atr=45.0, rsi=42.0, vwap=26350.0, ema_fast=26305.0, ema_slow=26320.0,
    )
    runner.place_bracket_order(sig_l, quantity=2)
    assert runner._active_parent_orders[0].auxPrice == 26296.5  # -3.50 pt LONG collar
    runner._reset_active_trade_state()
    placed_orders.clear()
    open_trades.clear()

    runner.place_bracket_order(sig_s, quantity=2)
    assert runner._active_parent_orders[0].auxPrice == 26303.5  # +3.50 pt SHORT collar
    runner._reset_active_trade_state()
    placed_orders.clear()
    open_trades.clear()

    # Stale bar (~35s lag) must block v4.2 signal and log signal_blocked with 0 orders
    runner.risk.should_flatten_eod = lambda ts: False
    runner.risk.can_open_trade = lambda ts, idx=None: (True, "OK")
    runner.strategy.prepare_dataframe = lambda d: d.assign(
        atr=45.0, vwap=26250.0, vwap_z=1.1, ema_fast=26295.0, ema_slow=26280.0,
        hurst_vr=0.55, kalman_vel_atr=0.2,
    )
    runner.strategy.evaluate_bar = lambda d, idx=-1: TradeSignal(
        timestamp=d.iloc[-1]["timestamp"], direction="LONG", reason="Bullish Pullback",
        entry_price=26300.0, stop_loss=26260.0, take_profit=26500.0,
        stop_distance_points=40.0, atr=45.0, rsi=55.0, vwap=26250.0, ema_fast=26295.0, ema_slow=26280.0,
    )

    def _two_bar_df(closed_ts):
        return pd.DataFrame(
            {
                "timestamp": [closed_ts - pd.Timedelta(minutes=2), closed_ts],
                "open": [26290.0, 26295.0],
                "high": [26298.0, 26302.0],
                "low": [26288.0, 26292.0],
                "close": [26295.0, 26300.0],
                "volume": [1000.0, 1200.0],
            }
        )

    runner._on_bar_update(_two_bar_df(stale_closed_ts), has_new_bar=True)
    assert len(placed_orders) == 0
    evs = [
        json.loads(line)
        for p in sorted((tmp_path / "j_lag" / "events").glob("*.jsonl"))
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    blocked = [e for e in evs if e.get("event") == "signal_blocked"]
    assert len(blocked) == 1 and "Stale signal bar lag" in blocked[0]["block_reason"]

    # Fresh bar (~4s lag) executes normally, and closing fill immediately cancels orphan sibling + resets full state
    runner._on_bar_update(_two_bar_df(fresh_closed_ts), has_new_bar=True)
    assert len(placed_orders) == 6  # 2 legs x (parent + TP + SL)
    p1 = runner._active_parent_orders[0]
    tp1 = runner._active_tp1_order
    orphan_stp = StopOrder(action="SELL", totalQuantity=2, stopPrice=26260.0)
    orphan_stp.orderId = 9999
    open_trades.append(SimpleNamespace(contract=runner.contract, order=orphan_stp, orderStatus=SimpleNamespace(status="Submitted")))

    runner._on_exec_details(
        SimpleNamespace(),
        SimpleNamespace(contract=runner.contract, execution=SimpleNamespace(orderId=p1.orderId, side="BOT", shares=2, price=26300.0, time=now_utc)),
    )
    runner._be_moved = True
    # Simulated 2-contract closing fill (not matching tp1_order.orderId -> exercises closing-leg branch)
    close_exec = SimpleNamespace(orderId=8888, side="SLD", shares=2, price=26260.0, time=now_utc)
    runner._on_exec_details(SimpleNamespace(), SimpleNamespace(contract=runner.contract, execution=close_exec))
    assert orphan_stp in cancelled_orders

    runner._on_commission_report(
        SimpleNamespace(),
        SimpleNamespace(execution=close_exec),
        SimpleNamespace(realizedPNL=-162.48, commission=2.48),
    )
    assert runner._signal_bar_ts is None
    assert runner._trade_entry_price is None
    assert runner._be_moved is False


def test_tier1_tv_refuses_unadjusted_cfd_fallback() -> None:
    """TradingViewDataFeed must fail closed when CME futures bars are empty instead of returning unadjusted CFDs."""
    import pytest
    from tv_data_feed import TradingViewDataFeed

    prx_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-12-08 14:30:00", periods=5, freq="2min", tz="UTC"),
            "open": [22000.0] * 5,
            "high": [22010.0] * 5,
            "low": [21995.0] * 5,
            "close": [22005.0] * 5,
            "volume": [100.0] * 5,
        }
    )
    tv = TradingViewDataFeed()
    tv._fetch_dual_series = lambda **kwargs: (
        pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"]),
        "delayed",
        prx_df,
        "streaming",
    )
    with pytest.raises(RuntimeError, match="refusing unadjusted CFD proxy"):
        tv.fetch_bars("MNQZ6", "MNQ", "2 mins", 50)


def test_tier1_stale_bar_no_upper_bypass_and_bar_size_seconds() -> None:
    """Verify stale-bar guard has no >=300s bypass and bar_size parser handles all timeframes."""
    from ibkr_execution import IBKRNQBotRunner

    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")
    assert runner._bar_size_seconds() == 120.0
    cfg.strategy.bar_size = "1 min"
    assert runner._bar_size_seconds() == 60.0
    cfg.strategy.bar_size = "5 mins"
    assert runner._bar_size_seconds() == 300.0
    cfg.strategy.bar_size = "30 secs"
    assert runner._bar_size_seconds() == 30.0
    cfg.strategy.bar_size = "2 mins"

    assert runner._is_signal_bar_stale(4.0)[0] is False
    assert runner._is_signal_bar_stale(20.0)[0] is False
    assert runner._is_signal_bar_stale(21.0)[0] is True
    assert runner._is_signal_bar_stale(300.0)[0] is True
    assert runner._is_signal_bar_stale(350.0)[0] is True
    assert runner._is_signal_bar_stale(600.0)[0] is True


def test_tier1_preempt_v42_fomc_ordering_and_deferred_kill_switch(tmp_path) -> None:
    """Verify FOMC 13:56 ET flatten beats PREEMPT_V42 and deferred MR-B loss enforces RTH kill-switch."""
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.strategy.enable_mr_b = True
    cfg.risk.fixed_contracts = 2
    cfg.risk.mr_b_contracts = 2
    cfg.risk.max_daily_loss_usd = 1000.0

    # 1. On FOMC day at 13:56 ET, FOMC_FLAT must run BEFORE PREEMPT_V42
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_fomc_preempt"), timezone="America/New_York")
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None
    runner._is_signal_bar_stale = lambda lag: (False, "")

    req_ids = iter(range(9000, 9100))
    placed_orders = []
    positions = [SimpleNamespace(contract=runner.contract, position=2.0, avgCost=25000.0 * 2.0)]
    open_trades = []
    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_ids), isConnected=lambda: False)
    runner.ib.placeOrder = lambda c, o: placed_orders.append(o) or SimpleNamespace(contract=c, order=o)
    runner.ib.cancelOrder = lambda o: None
    runner.ib.openTrades = lambda: list(open_trades)
    runner.ib.trades = lambda: list(open_trades)
    runner.ib.positions = lambda: list(positions)

    mr_sig = TradeSignal(
        timestamp=pd.Timestamp("2026-10-28 13:40:00-04:00"),
        direction="LONG", reason="MR-B Dip", entry_price=25000.0, stop_loss=24960.0,
        take_profit=25050.0, stop_distance_points=40.0, atr=30.0, rsi=40.0,
        vwap=25050.0, ema_fast=25010.0, ema_slow=25020.0, strategy_id="MR-B",
    )
    v42_sig = TradeSignal(
        timestamp=pd.Timestamp("2026-10-28 13:56:00-04:00"),
        direction="SHORT", reason="Bearish Pullback", entry_price=24990.0, stop_loss=25020.0,
        take_profit=24900.0, stop_distance_points=30.0, atr=30.0, rsi=42.0,
        vwap=25010.0, ema_fast=24995.0, ema_slow=25005.0, strategy_id="v4.2",
    )
    runner._active_signal = mr_sig
    runner._active_strategy_id = "MR-B"
    runner.strategy.prepare_dataframe = lambda d: d.assign(
        vwap=25010.0, ema_fast=24995.0, ema_slow=25005.0, vwap_z=-0.5, hurst=0.55, kalman_vel_atr=-0.2,
    )
    runner.strategy.evaluate_bar = lambda d, idx=-1: v42_sig

    fomc_bars = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-10-28 13:54:00-04:00").tz_convert("UTC"),
                pd.Timestamp("2026-10-28 13:56:00-04:00").tz_convert("UTC"),
            ],
            "open": [25000.0, 24995.0],
            "high": [25005.0, 24996.0],
            "low": [24992.0, 24988.0],
            "close": [24995.0, 24990.0],
            "volume": [1000.0, 1200.0],
        }
    )
    runner._on_bar_update(fomc_bars, has_new_bar=True)
    assert len(placed_orders) == 1
    assert placed_orders[0].orderType == "MKT"
    assert placed_orders[0].orderRef == "MR-B:FOMC_FLAT"

    # 2. Deferred commissionReport kill-switch check inside _preempt_mr_b_for_v42
    runner2 = IBKRNQBotRunner(cfg, mode="paper")
    runner2.journal = TradeJournal(base_dir=str(tmp_path / "j_def_kill"), timezone="America/New_York")
    runner2.contract = runner.contract
    runner2._send_discord_alert = lambda *a, **k: None
    runner2.risk.check_and_reset_session(pd.Timestamp("2026-10-20 11:00:00-04:00"))
    runner2.risk.state.rth_realized_pnl_usd = -960.0  # $40 buffer left under -$1000 limit
    runner2._active_signal = mr_sig
    runner2._active_strategy_id = "MR-B"
    runner2._trade_entry_price = 25000.0
    runner2._trade_direction = "LONG"
    runner2._current_trade_filled_qty = 2

    placed2 = []
    pos2 = [SimpleNamespace(contract=runner.contract, position=2.0, avgCost=25000.0 * 2.0)]

    def _flat_place(c, o):
        placed2.append(o)
        if getattr(o, "orderType", "") == "MKT":
            pos2.clear()
        return SimpleNamespace(contract=c, order=o)

    req2 = iter(range(9200, 9300))
    runner2.ib.client = SimpleNamespace(getReqId=lambda: next(req2), isConnected=lambda: False)
    runner2.ib.placeOrder = _flat_place
    runner2.ib.openTrades = lambda: []
    runner2.ib.positions = lambda: list(pos2)

    # Flattening 2 MNQ LONG @ 24985 = -$60 gross (-$62.48 net) -> projected -$1022.48 <= -$1000!
    ok_preempt = runner2._preempt_mr_b_for_v42(v42_sig, pd.Timestamp("2026-10-20 11:00:00-04:00"), 24985.0, has_pos=True)
    assert ok_preempt is False
    assert len(placed2) == 1 and placed2[0].orderType == "MKT"  # ZERO v4.2 orders submitted
    # No double-counting: rth_realized_pnl_usd waits cleanly for real _on_commission_report
    assert runner2.risk.state.rth_realized_pnl_usd == -960.0


def test_tier1_restart_recovery_preserves_1r_timer_and_cancels_orphans(tmp_path) -> None:
    """Verify _recover_active_trade restores original 1R + hold timer from journal and cancels orphans when flat."""
    from types import SimpleNamespace
    from ib_async import Future, LimitOrder, StopOrder
    from ibkr_execution import IBKRNQBotRunner
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.risk.fixed_contracts = 2
    cfg.risk.max_daily_loss_usd = 1000.0

    runner = IBKRNQBotRunner(cfg, mode="paper")
    j = TradeJournal(base_dir=str(tmp_path / "j_recover_1r"), timezone="America/New_York")
    runner.journal = j
    runner.contract = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", multiplier="2", exchange="CME", currency="USD")
    runner.bar_count = 100

    now_utc = pd.Timestamp("2026-12-14 15:30:00", tz="UTC")  # 10:30 ET
    runner._now_utc = lambda: now_utc
    fill_ts = now_utc - pd.Timedelta(minutes=30)
    j.log(
        "entry_filled",
        bar_ts=fill_ts - pd.Timedelta(minutes=2),
        strategy_id="v4.2",
        direction="LONG",
        quantity=2,
        signal_price=25000.0,
        fill_price=25000.0,
        stop_loss=24960.0,  # true 1R = 40.0 pts
        take_profit=25200.0,
        take_profit_1=25080.0,
        filled_at_utc=fill_ts,
    )
    j.log(
        "stop_moved",
        bar_ts=fill_ts + pd.Timedelta(minutes=12),
        kind="time_decay",
        direction="LONG",
        new_stop=24984.0,  # -0.40R stop (16 pts away)
        entry_price=25000.0,
    )

    stp = StopOrder(action="SELL", totalQuantity=2, stopPrice=24984.0)
    stp.orderRef = "v4.2:101"
    tp1 = LimitOrder(action="SELL", totalQuantity=1, lmtPrice=25080.0)
    tp1.parentId = 101
    tp2 = LimitOrder(action="SELL", totalQuantity=1, lmtPrice=25200.0)
    tp2.parentId = 101

    runner.ib.positions = lambda: [SimpleNamespace(contract=runner.contract, position=2.0, avgCost=25000.0 * 2.0)]
    runner.ib.reqAllOpenOrders = lambda: [
        SimpleNamespace(contract=runner.contract, order=stp, orderStatus=SimpleNamespace(status="Submitted")),
        SimpleNamespace(contract=runner.contract, order=tp1, orderStatus=SimpleNamespace(status="Submitted")),
        SimpleNamespace(contract=runner.contract, order=tp2, orderStatus=SimpleNamespace(status="Submitted")),
    ]
    runner._recover_active_trade()

    assert runner._active_signal is not None
    assert runner._active_signal.stop_distance_points == 40.0  # Original 1R preserved, NOT 16.0!
    assert runner._trade_initial_sl == 24960.0
    assert runner._decay_moved is True
    assert runner._be_moved is False
    assert runner._post_fill_bars >= 14
    assert runner._trade_filled_ts_utc == fill_ts

    # When flat on restart, orphaned working entry orders must be cancelled
    orphan_ord = LimitOrder(action="BUY", totalQuantity=1, lmtPrice=25002.0)
    orphan_ord.orderId = 5555
    cancelled = []
    runner_flat = IBKRNQBotRunner(cfg, mode="paper")
    runner_flat.journal = j
    runner_flat.contract = runner.contract
    runner_flat.ib.positions = lambda: []
    runner_flat.ib.reqAllOpenOrders = lambda: [
        SimpleNamespace(contract=runner.contract, order=orphan_ord, orderStatus=SimpleNamespace(status="Submitted")),
    ]
    runner_flat.ib.cancelOrder = lambda o: cancelled.append(o)
    runner_flat._recover_active_trade()
    assert orphan_ord in cancelled


def test_tier1_us_holidays_and_early_close_half_days() -> None:
    """Verify full US market holidays stay flat and 13:00 ET half-days cut off entries at 12:30 ET & flatten 12:55 ET."""
    cfg = BotConfig()
    cfg.strategy.enable_mr_b = True
    rm = RiskManager(cfg.risk, cfg.contract)

    # Full-day NYSE/CME equity holidays block both v4.2 and MR-B
    for hol_ts_str in (
        "2026-01-01 11:00:00-05:00",  # New Year's Day
        "2026-04-03 11:00:00-04:00",  # Good Friday
        "2026-07-03 11:00:00-04:00",  # Independence Day (Observed Friday)
        "2026-11-26 11:00:00-05:00",  # Thanksgiving Day
        "2026-12-25 11:00:00-05:00",  # Christmas Day
    ):
        ts_hol = pd.Timestamp(hol_ts_str)
        ok_v, reason_v = rm.can_open_trade(ts_hol, 100)
        ok_m, reason_m = rm.can_open_mr_b_trade(ts_hol, 100)
        assert ok_v is False and "Holiday" in reason_v
        assert ok_m is False and "Holiday" in reason_m

    # 13:00 ET half-day early-close days
    for half_day in ("2025-07-03", "2026-11-27", "2026-12-24"):
        ts_ok = pd.Timestamp(f"{half_day} 11:00:00", tz="America/New_York")
        ts_cutoff = pd.Timestamp(f"{half_day} 12:32:00", tz="America/New_York")
        ts_pre_flat = pd.Timestamp(f"{half_day} 12:50:00", tz="America/New_York")
        ts_flat = pd.Timestamp(f"{half_day} 12:55:00", tz="America/New_York")

        assert rm.is_early_close_day(ts_ok)[0] is True
        assert rm.can_open_trade(ts_ok, 10)[0] is True
        assert rm.can_open_mr_b_trade(ts_ok, 10)[0] is True

        assert rm.can_open_trade(ts_cutoff, 20)[0] is False
        assert rm.can_open_mr_b_trade(ts_cutoff, 20)[0] is False

        assert rm.should_flatten_eod(ts_pre_flat) is False
        assert rm.should_flatten_eod(ts_flat) is True

    # Regular trading day (2026-12-08) is neither holiday nor early close
    ts_reg = pd.Timestamp("2026-12-08 13:00:00", tz="America/New_York")
    assert rm.is_market_holiday(ts_reg)[0] is False
    assert rm.is_early_close_day(ts_reg)[0] is False
    assert rm.can_open_trade(ts_reg, 50)[0] is True
    assert rm.should_flatten_eod(ts_reg) is False


def test_resolve_front_month_contract_auto_rolls_before_expiry(monkeypatch) -> None:
    """Verify resolve_front_month_contract holds Z6 on Dec 11 and auto-rolls to H7 on Dec 12 (roll_days=6)."""
    from datetime import datetime as real_datetime
    from types import SimpleNamespace
    from ib_async import Future
    import ibkr_execution
    from ibkr_execution import IBKRNQBotRunner

    z6 = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", lastTradeDateOrContractMonth="20261218", exchange="CME", currency="USD")
    h7 = Future(conId=849301111, symbol="MNQ", localSymbol="MNQH7", lastTradeDateOrContractMonth="20270319", exchange="CME", currency="USD")
    details = [SimpleNamespace(contract=h7), SimpleNamespace(contract=z6)]

    # 1. Friday before expiry week (2026-12-11, 7 days out): stay on MNQZ6
    cfg1 = BotConfig()
    cfg1.contract.roll_days_before_expiry = 6
    r1 = IBKRNQBotRunner(cfg1, mode="paper")
    r1.ib.reqContractDetails = lambda probe: details
    monkeypatch.setattr(ibkr_execution, "datetime", SimpleNamespace(now=lambda: real_datetime(2026, 12, 11, 10, 0)))
    c1 = r1.resolve_front_month_contract()
    assert c1.localSymbol == "MNQZ6"

    # 2. Saturday before expiry week (2026-12-12, 6 days out): roll to MNQH7
    monkeypatch.setattr(ibkr_execution, "datetime", SimpleNamespace(now=lambda: real_datetime(2026, 12, 12, 8, 0)))
    c2 = r1.resolve_front_month_contract()
    assert c2.localSymbol == "MNQH7"

    # 3. roll_days=0 keeps Z6 even on expiry day (2026-12-18)
    cfg0 = BotConfig()
    cfg0.contract.roll_days_before_expiry = 0
    r0 = IBKRNQBotRunner(cfg0, mode="paper")
    r0.ib.reqContractDetails = lambda probe: details
    monkeypatch.setattr(ibkr_execution, "datetime", SimpleNamespace(now=lambda: real_datetime(2026, 12, 18, 8, 0)))
    c3 = r0.resolve_front_month_contract()
    assert c3.localSymbol == "MNQZ6"


def test_tier15_dynamic_sizing_returns_zero_when_budget_below_one_contract(tmp_path) -> None:
    """Verify dynamic sizing returns 0 contracts (never max(1,...)) when stop risk > risk budget."""
    import json
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.contract.symbol = "NQ"
    cfg.risk.risk_per_trade_usd = 100.0
    rm = RiskManager(cfg.risk, cfg.contract)
    # 40 pt * $20/pt = $800 > $100 budget -> 0 contracts!
    assert rm.calculate_contracts(40.0) == 0
    # 5 pt * $20/pt = $100 -> 1 contract
    assert rm.calculate_contracts(5.0) == 1

    # Runner must refuse to submit order and journal signal_blocked when qty == 0
    runner = IBKRNQBotRunner(cfg, mode="paper")
    j_dir = tmp_path / "j_zero_qty"
    runner.journal = TradeJournal(base_dir=str(j_dir), timezone="America/New_York")
    runner.contract = Future(conId=815824270, symbol="NQ", localSymbol="NQH7", multiplier="20", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None
    runner._is_signal_bar_stale = lambda lag: (False, "")
    runner.risk.can_open_trade = lambda ts, idx=None: (True, "OK")
    runner.risk.should_flatten_eod = lambda ts: False
    runner.ib.positions = lambda: []
    runner.ib.openTrades = lambda: []
    placed = []
    runner.ib.placeOrder = lambda c, o: placed.append(o) or SimpleNamespace(order=o)

    sig = TradeSignal(
        timestamp=pd.Timestamp("2026-12-08 11:00:00-05:00"),
        direction="LONG", reason="Bullish Pullback", entry_price=26500.0,
        stop_loss=26460.0, take_profit=26620.0, stop_distance_points=40.0,
        atr=35.0, rsi=55.0, vwap=26480.0, ema_fast=26495.0, ema_slow=26485.0,
    )
    runner.strategy.prepare_dataframe = lambda d: d.assign(atr=35.0, vwap=26480.0, vwap_z=1.0, ema_fast=26495.0, ema_slow=26485.0, hurst=0.55, kalman_vel_atr=0.2)
    runner.strategy.evaluate_bar = lambda d, idx=-1: sig
    bars = pd.DataFrame({
        "timestamp": [
            pd.Timestamp("2026-12-08 15:56:00", tz="UTC"),
            pd.Timestamp("2026-12-08 15:58:00", tz="UTC"),
        ],
        "open": [26495.0, 26498.0], "high": [26500.0, 26502.0],
        "low": [26490.0, 26494.0], "close": [26498.0, 26500.0], "volume": [1000.0, 1200.0],
    })
    runner._on_bar_update(bars, has_new_bar=True)
    assert placed == []
    evs = [json.loads(line) for p in (j_dir / "events").glob("*.jsonl") for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e.get("event") == "signal_blocked" and "Risk budget" in e.get("block_reason", "") for e in evs)


def test_tier15_frozen_feed_clock_watchdog_flattens_eod(tmp_path) -> None:
    """Verify wall-clock watchdog flattens open position past 15:55 ET even when feed returns frozen duplicate bars."""
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from trade_journal import TradeJournal

    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_wdog"), timezone="America/New_York")
    runner.contract = Future(conId=840227399, symbol="MNQ", localSymbol="MNQH7", multiplier="2", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None
    runner._last_processed_bar_time = pd.Timestamp("2026-12-08 20:52:00", tz="UTC")  # 15:52 ET

    # Simulate open position and frozen identical 15:52 ET bar arriving when wall clock hits 15:56 ET
    runner.ib.positions = lambda: [SimpleNamespace(contract=runner.contract, position=2.0, avgCost=26500.0 * 2.0)]
    runner.ib.openTrades = lambda: []
    placed = []
    runner.ib.client = SimpleNamespace(getReqId=lambda: 7777, isConnected=lambda: False)
    runner.ib.placeOrder = lambda c, o: placed.append(o) or SimpleNamespace(order=o)
    runner._now_utc = lambda: pd.Timestamp("2026-12-08 20:56:00", tz="UTC")  # 15:56 ET

    frozen_df = pd.DataFrame({
        "timestamp": [
            pd.Timestamp("2026-12-08 20:50:00", tz="UTC"),
            pd.Timestamp("2026-12-08 20:52:00", tz="UTC"),
        ],
        "open": [26500.0, 26502.0], "high": [26505.0, 26508.0],
        "low": [26498.0, 26500.0], "close": [26502.0, 26505.0], "volume": [1000.0, 1000.0],
    })
    runner._on_bar_update(frozen_df, has_new_bar=True)
    assert len(placed) == 1
    assert placed[0].orderType == "MKT" and placed[0].action == "SELL" and placed[0].totalQuantity == 2


def test_inactive_ghost_order_ignored_and_clock_watchdog_silent_on_discord(tmp_path) -> None:
    """Verify terminal/Inactive IBKR orders are ignored by has_open_position_or_orders and watchdog stays silent on Discord + throttled."""
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from trade_journal import TradeJournal

    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_ghost"), timezone="America/New_York")
    runner.contract = Future(conId=815824270, symbol="NQ", localSymbol="NQH7", multiplier="20", exchange="CME", currency="USD")
    alerts = []
    runner._send_discord_alert = lambda *a, **k: alerts.append((a, k))
    runner.ib.positions = lambda: []

    for status in ("Inactive", "Cancelled", "ApiCancelled", "Filled"):
        runner.ib.openTrades = lambda s=status: [
            SimpleNamespace(
                contract=runner.contract,
                order=SimpleNamespace(orderId=318),
                orderStatus=SimpleNamespace(status=s),
            )
        ]
        assert runner.has_open_position_or_orders() is False
        assert runner._check_clock_watchdog(now_utc=pd.Timestamp("2026-12-14 20:56:00", tz="UTC")) is False

    # Live open position: watchdog flattens cleanly once within 60s cooldown and sends 0 Discord alerts
    runner.ib.positions = lambda: [SimpleNamespace(contract=runner.contract, position=1.0, avgCost=26800.0 * 20.0)]
    runner.ib.openTrades = lambda: []
    placed = []
    runner.ib.client = SimpleNamespace(getReqId=lambda: 8888, isConnected=lambda: False)
    runner.ib.placeOrder = lambda c, o: placed.append(o) or SimpleNamespace(order=o)

    t0 = pd.Timestamp("2026-12-14 20:56:00", tz="UTC")
    t1 = pd.Timestamp("2026-12-14 20:56:10", tz="UTC")
    assert runner._check_clock_watchdog(now_utc=t0) is True
    assert runner._check_clock_watchdog(now_utc=t1) is True
    assert len(placed) == 1
    assert placed[0].orderType == "MKT" and placed[0].action == "SELL" and placed[0].totalQuantity == 1
    assert len(alerts) == 0


def test_connect_error_discord_alert_throttled_across_restarts(tmp_path) -> None:
    """Verify repeated IBKR connect failures across restarts send only 1 Discord alert per cooldown until connect succeeds."""
    import pytest
    from ibkr_execution import IBKRNQBotRunner
    from trade_journal import TradeJournal

    cfg = BotConfig()
    alerts = []

    def _make_runner():
        r = IBKRNQBotRunner(cfg, mode="paper")
        r.journal = TradeJournal(base_dir=str(tmp_path / "j_conn"), timezone="America/New_York")
        r._send_discord_alert = lambda *a, **k: alerts.append((a, k))
        return r

    r1 = _make_runner()
    r1.ib.connect = lambda **kw: (_ for _ in ()).throw(ConnectionRefusedError(111, "Connect call failed"))
    with pytest.raises(ConnectionRefusedError):
        r1.connect(max_retries=1, retry_wait_sec=0)
    assert len(alerts) == 1

    # Second restarted runner process fails within cooldown -> alert suppressed
    r2 = _make_runner()
    r2.ib.connect = lambda **kw: (_ for _ in ()).throw(ConnectionRefusedError(111, "Connect call failed"))
    with pytest.raises(ConnectionRefusedError):
        r2.connect(max_retries=1, retry_wait_sec=0)
    assert len(alerts) == 1

    # Subsequent successful login clears marker so a later outage alerts again
    r3 = _make_runner()
    r3.ib.connect = lambda **kw: None
    r3.ib.managedAccounts = lambda: ["DUA502317"]
    r3.connect(max_retries=1, retry_wait_sec=0)

    r4 = _make_runner()
    r4.ib.connect = lambda **kw: (_ for _ in ()).throw(ConnectionRefusedError(111, "Connect call failed"))
    with pytest.raises(ConnectionRefusedError):
        r4.connect(max_retries=1, retry_wait_sec=0)
    assert len(alerts) == 2


def test_tier15_corrupted_journal_fails_closed_on_risk_restore(tmp_path, monkeypatch) -> None:
    """Corrupted/unreadable risk journal on startup must fail closed (halt new entries)."""
    import ibkr_execution
    from ibkr_execution import IBKRNQBotRunner
    from trade_journal import TradeJournal

    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_bad"), timezone="America/New_York")
    runner._send_discord_alert = lambda *a, **k: None

    def _boom(*a, **k):
        raise OSError("corrupt jsonl disk error")

    monkeypatch.setattr(ibkr_execution, "load_journal", _boom)
    runner._restore_daily_risk_state()
    assert runner.risk.state.halted is True
    assert runner.risk.state.account_halted is True
    assert "Daily risk restoration failed" in runner.risk.state.halt_reason


def test_tier15_backtest_gap_through_stop_and_annualized_daily_sharpe() -> None:
    """Verify stop gaps fill at open (not stop price) and metrics report annualized daily Sharpe + trade_t_stat."""
    from backtest import Backtester
    from strategy import TradeSignal

    cfg = BotConfig()
    cfg.risk.fixed_contracts = 1
    cfg.risk.enable_partial_tp = False
    cfg.risk.max_daily_loss_usd = 5000.0

    # Day 1 bar 0: LONG @ 25000, SL = 24980; Day 1 bar 1 gaps DOWN at open = 24960 (-20 pts through stop!)
    # Day 2 has 0 trades -> daily Sharpe includes the zero-trade day.
    ts = [
        pd.Timestamp("2026-10-20 10:20:00-04:00").tz_convert("UTC"),
        pd.Timestamp("2026-10-20 10:22:00-04:00").tz_convert("UTC"),
        pd.Timestamp("2026-10-21 10:20:00-04:00").tz_convert("UTC"),
    ]
    df = pd.DataFrame({
        "timestamp": ts,
        "open": [25000.0, 24960.0, 25010.0],
        "high": [25002.0, 24970.0, 25015.0],
        "low": [24995.0, 24955.0, 25005.0],
        "close": [25000.0, 24965.0, 25012.0],
        "volume": [1000.0, 1200.0, 800.0],
    })
    bt = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1, use_limit_execution=False)
    bt.strategy.prepare_dataframe = lambda d: d
    bt.strategy.evaluate_bar = lambda d, idx=-1: (
        TradeSignal(
            timestamp=d.iloc[idx]["timestamp"], direction="LONG", reason="Gap Test",
            entry_price=25000.0, stop_loss=24980.0, take_profit=25060.0,
            stop_distance_points=20.0, atr=25.0, rsi=55.0, vwap=24995.0, ema_fast=24998.0, ema_slow=24992.0,
        )
        if idx == 0 else None
    )
    res = bt.run(df)
    assert len(res["trades"]) == 1
    tr = res["trades"][0]
    # Must fill at 24960.0 - 0.25 = 24959.75 (NOT 24980.0 - 0.25 = 24979.75!)
    assert tr.exit_price == 24959.75
    assert "trade_t_stat" in res["metrics"]
    assert "calmar_ratio" in res["metrics"]
    assert res["metrics"]["sharpe_ratio"] < 0.0  # losing day + zero day => negative daily Sharpe


def test_tier15_journal_stamps_git_commit_and_daily_roll_check(tmp_path, monkeypatch) -> None:
    """Verify non-bar journal events carry git_commit and _maybe_roll_contract rolls flat bots past cutoff."""
    import json
    from datetime import datetime as real_datetime
    from types import SimpleNamespace
    from ib_async import Future
    import ibkr_execution
    from ibkr_execution import IBKRNQBotRunner
    from trade_journal import TradeJournal

    j_dir = tmp_path / "j_sha"
    j = TradeJournal(base_dir=str(j_dir), timezone="America/New_York")
    ts_now = pd.Timestamp("2026-12-12 10:00:00-05:00")
    j.log("bar", bar_ts=ts_now, close=26500.0)
    j.log("signal", bar_ts=ts_now, direction="LONG", entry_price=26500.0)
    lines = [json.loads(l) for p in (j_dir / "events").glob("*.jsonl") for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert "git_commit" not in lines[0]
    assert lines[1]["git_commit"] == j.git_commit and len(j.git_commit) >= 4

    cfg = BotConfig()
    runner = IBKRNQBotRunner(cfg, mode="paper")
    z6 = Future(conId=815824267, symbol="MNQ", localSymbol="MNQZ6", lastTradeDateOrContractMonth="20261218", exchange="CME", currency="USD")
    h7 = Future(conId=840227399, symbol="MNQ", localSymbol="MNQH7", lastTradeDateOrContractMonth="20270319", exchange="CME", currency="USD")
    runner.contract = z6
    runner.ib.positions = lambda: []
    runner.ib.openTrades = lambda: []
    runner.ib.reqContractDetails = lambda probe: [SimpleNamespace(contract=z6), SimpleNamespace(contract=h7)]
    monkeypatch.setattr(ibkr_execution, "datetime", SimpleNamespace(now=lambda: real_datetime(2026, 12, 12, 8, 0)))
    rolled = runner._maybe_roll_contract(now_dt=real_datetime(2026, 12, 12, 8, 0))
    assert rolled is True
    assert runner.contract.localSymbol == "MNQH7"


def test_validation_gate_metrics_and_pass_fail() -> None:
    """Verify Ulcer/Martin, PSR/DSR, CPCV/PBO, Hansen SPA, MCPT and deploy gate."""
    import numpy as np
    from validation_gate import (
        compute_psr_dsr,
        compute_ulcer_and_martin,
        evaluate_deployment_gate,
        run_cpcv_pbo,
        run_hansen_spa,
        run_mcpt_sign_perm,
    )

    rng = np.random.default_rng(123)
    good_daily = rng.normal(85.0, 210.0, size=252)
    flat_daily = rng.normal(-2.0, 210.0, size=252)
    trials = np.column_stack([good_daily, rng.normal(5.0, 210.0, size=252), flat_daily])

    um = compute_ulcer_and_martin(good_daily)
    assert um["sh_daily"] > 1.0 and um["martin_ratio"] > 0.0

    psr_dsr = compute_psr_dsr(good_daily, n_trials=3, sr_std_trials=1.5)
    assert psr_dsr["psr"] > 0.99 and psr_dsr["dsr"] > 0.95

    cpcv = run_cpcv_pbo(trials, n_blocks=10, k_test=2, embargo_days=2)
    assert cpcv["applicable"] is True and cpcv["n_splits"] == 45 and cpcv["pbo"] < 0.25

    spa = run_hansen_spa(trials, n_boot=300, seed=42)
    assert spa["p_spa_consistent"] < 0.05

    mcpt = run_mcpt_sign_perm(good_daily, n_perm=400, seed=42)
    assert mcpt["p_mcpt"] < 0.05

    pass_gate = evaluate_deployment_gate(good_daily, n_trials=3, trial_daily_matrix=trials, n_perm=400, n_boot=300)
    assert pass_gate["passed"] is True and pass_gate["failed_reasons"] == []

    fail_gate = evaluate_deployment_gate(flat_daily, n_trials=5, n_perm=400, n_boot=300)
    assert fail_gate["passed"] is False and len(fail_gate["failed_reasons"]) >= 1


def test_noise_area_engine_causal_bands_and_exit() -> None:
    """Verify 3B-NA causal 20-day history warmup, band bounds, breakout entry & 30m exit."""
    from noise_area import NoiseAreaEngine

    cfg = BotConfig()
    cfg.strategy.enable_noise_area = True
    cfg.strategy.noise_area_min_history_days = 5
    engine = NoiseAreaEngine(cfg.strategy, cfg.contract, timezone="America/New_York")

    # Build 6 prior closed sessions with mild oscillation (~0.10% move by 09:58) + 1 live session
    prior_days = pd.bdate_range("2026-11-16", periods=7)
    for d_idx, bd in enumerate(prior_days[:-1]):
        d_str = bd.strftime("%Y-%m-%d")
        for hm, px in [("09:30", 25000.0), ("09:58", 25025.0), ("10:28", 25030.0), ("15:58", 25010.0 + d_idx)]:
            ts = pd.Timestamp(f"{d_str} {hm}:00-05:00")
            info = engine.process_bar(ts, px, px + 3.0, px - 3.0, px, 1000.0)
            # Before day 5 completes, bands must remain strictly None (no lookahead)
            if d_idx < 5:
                assert engine.get_bands("09:58") is None
            assert info["is_rth"] is True

    # Day 7 opens @ 25020; by 09:58 closes strongly above VWAP and upper noise band (~25055)
    d7 = prior_days[-1].strftime("%Y-%m-%d")
    engine.process_bar(pd.Timestamp(f"{d7} 09:30:00-05:00"), 25020.0, 25025.0, 25015.0, 25020.0, 1200.0)
    assert engine.sessions_warmed == 6

    ts_0958 = pd.Timestamp(f"{d7} 09:58:00-05:00")
    engine.process_bar(ts_0958, 25025.0, 25140.0, 25020.0, 25135.0, 2500.0)
    bands = engine.get_bands("09:58")
    assert bands is not None
    ub, lb, vwap = bands
    assert ub > 25020.0 and lb < 25015.0 and vwap > 25020.0

    sig = engine.evaluate_entry(ts_0958, 25135.0, tick_size=0.25)
    assert sig is not None
    assert sig.strategy_id == "3B-NA"
    assert sig.direction == "LONG"
    assert sig.take_profit == 0.0
    assert sig.stop_distance_points >= cfg.strategy.noise_area_sl_min_pts

    # Next 30m checkpoint (10:28) collapses below VWAP & UB -> 30m exit triggers
    ts_1028 = pd.Timestamp(f"{d7} 10:28:00-05:00")
    engine.process_bar(ts_1028, 25010.0, 25015.0, 24980.0, 24985.0, 2000.0)
    assert engine.evaluate_exit(ts_1028, 24985.0, "LONG") is True
    assert engine.evaluate_exit(pd.Timestamp(f"{d7} 10:30:00-05:00"), 24985.0, "LONG") is False


def test_risk_manager_noise_area_isolation_and_shared_kill_switch() -> None:
    """Verify 3B-NA enforces 2/day cap, 12:28 early-close, v4.2 counter isolation & shared $1k kill-switch."""
    from risk_manager import RiskManager

    cfg = BotConfig()
    cfg.contract.symbol = "MNQ"
    cfg.risk.fixed_contracts = 2
    cfg.risk.max_daily_loss_usd = 1000.0
    cfg.risk.noise_area_max_daily_trades = 2
    cfg.strategy.enable_noise_area = True

    rm = RiskManager(cfg.risk, cfg.contract)
    ts_rth = pd.Timestamp("2026-12-14 09:58:00-05:00")
    assert rm.calculate_noise_area_contracts() == 2
    ok, _ = rm.can_open_noise_area_trade(ts_rth)
    assert ok is True

    # Two 3B-NA wins must NOT increment v4.2 rth_trades_taken or consecutive_losses
    rm.record_trade_closed(150.0, exit_bar_index=10, strategy_id="3B-NA")
    rm.record_trade_closed(-120.0, exit_bar_index=25, strategy_id="3B-NA")
    assert rm.state.noise_area_trades_taken == 2
    assert rm.state.rth_trades_taken == 0
    assert rm.state.consecutive_losses == 0

    ok_3rd, reason_3rd = rm.can_open_noise_area_trade(pd.Timestamp("2026-12-14 13:58:00-05:00"))
    assert ok_3rd is False and "max daily trades" in reason_3rd.lower()

    # Early-close day (Nov 27, 2026 Day After Thanksgiving): blocks after 12:28 ET
    ok_ec_ok, _ = rm.can_open_noise_area_trade(pd.Timestamp("2026-11-27 12:28:00-05:00"))
    assert ok_ec_ok is True
    ok_ec_late, _ = rm.can_open_noise_area_trade(pd.Timestamp("2026-11-27 12:30:00-05:00"))
    assert ok_ec_late is False

    # Holiday blocks 3B-NA
    ok_hol, _ = rm.can_open_noise_area_trade(pd.Timestamp("2026-12-25 10:28:00-05:00"))
    assert ok_hol is False

    # Shared RTH daily loss kill-switch halts all sleeves when breached
    rm.check_and_reset_session(pd.Timestamp("2026-12-15 09:58:00-05:00"))
    rm.record_trade_closed(-1050.0, exit_bar_index=5, strategy_id="3B-NA")
    assert rm.state.account_halted is True
    assert rm.can_open_noise_area_trade(pd.Timestamp("2026-12-15 10:28:00-05:00"))[0] is False
    assert rm.can_open_trade(pd.Timestamp("2026-12-15 10:30:00-05:00"), current_bar_index=6)[0] is False


def test_backtester_3sleeve_hold_3b_policy() -> None:
    """Verify Backtester runs 3B-NA with 15:28->15:30 fill and HOLD 3B (v4.2 never preempts 3B-NA)."""
    from backtest import Backtester
    from strategy import TradeSignal

    cfg = BotConfig()
    cfg.contract.symbol = "MNQ"
    cfg.risk.fixed_contracts = 2
    cfg.risk.max_daily_loss_usd = 5000.0
    cfg.strategy.enable_noise_area = True
    cfg.strategy.noise_area_min_history_days = 5

    # Build 6 warmup days + 1 target day with bars at key 2m slots
    days = pd.bdate_range("2026-11-16", periods=7)
    rows = []
    for bd in days[:-1]:
        d_str = bd.strftime("%Y-%m-%d")
        for hm, px in [("09:30", 25000.0), ("09:58", 25020.0), ("15:28", 25025.0), ("15:30", 25025.0), ("15:58", 25010.0)]:
            rows.append({
                "timestamp": pd.Timestamp(f"{d_str} {hm}:00-05:00").tz_convert("UTC"),
                "open": px, "high": px + 3.0, "low": px - 3.0, "close": px, "volume": 1000.0,
            })

    d7 = days[-1].strftime("%Y-%m-%d")
    # Day 7: 09:30 baseline, 15:28 breakout entry -> fills @ 15:30 open, then 15:32 v4.2 fires (must NOT preempt), EOD @ 15:56
    day7_bars = [
        ("09:30", 25015.0, 25018.0, 25012.0, 25015.0),
        ("15:28", 25020.0, 25140.0, 25018.0, 25135.0),
        ("15:30", 25136.0, 25142.0, 25130.0, 25140.0),
        ("15:32", 25140.0, 25148.0, 25136.0, 25145.0),
        ("15:56", 25150.0, 25155.0, 25145.0, 25152.0),
    ]
    for hm, o, h, l, c in day7_bars:
        rows.append({
            "timestamp": pd.Timestamp(f"{d7} {hm}:00-05:00").tz_convert("UTC"),
            "open": o, "high": h, "low": l, "close": c, "volume": 2000.0,
        })
    df = pd.DataFrame(rows)

    bt = Backtester(cfg, commission_per_side_usd=0.62, slippage_ticks=1, use_limit_execution=True)
    bt.strategy.prepare_dataframe = lambda d: d

    # Fire a conflicting v4.2 signal strictly on the 15:32 bar while 3B-NA is open
    def _v42_only_1532(d, idx=-1):
        ts_et = pd.Timestamp(d.iloc[idx]["timestamp"]).tz_convert("America/New_York")
        if ts_et.strftime("%Y-%m-%d %H:%M") == f"{d7} 15:32":
            return TradeSignal(
                timestamp=ts_et, direction="SHORT", reason="Conflicting v4.2",
                entry_price=25145.0, stop_loss=25175.0, take_profit=25085.0,
                stop_distance_points=30.0, atr=30.0, rsi=50.0, vwap=25100.0, ema_fast=25140.0, ema_slow=25130.0,
            )
        return None

    bt.strategy.evaluate_bar = _v42_only_1532
    res = bt.run(df)
    na_trades = [t for t in res["trades"] if t.strategy_id == "3B-NA"]
    v42_trades = [t for t in res["trades"] if t.strategy_id == "v4.2"]
    assert len(na_trades) == 1
    assert na_trades[0].exit_reason == "EOD Flatten"
    assert len(v42_trades) == 0  # HOLD 3B kept 3B-NA open without preemption
    assert res["metrics"]["by_strategy"]["3B-NA"]["trades"] == 1


def test_ibkr_runner_3b_na_two_order_bracket_exit_and_recovery(tmp_path) -> None:
    """Verify 3B-NA submits 2-order Market+Stop bracket, re-anchors SL only, exits at 30m, and recovers without TP."""
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.contract.symbol = "MNQ"
    cfg.risk.fixed_contracts = 2
    cfg.strategy.enable_noise_area = True
    cfg.strategy.enable_mr_b = False
    cfg.strategy.noise_area_min_history_days = 5

    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_na"), timezone="America/New_York")
    runner._send_discord_alert = lambda *a, **k: None
    runner.contract = Future(conId=840227399, symbol="MNQ", localSymbol="MNQH7", exchange="CME", currency="USD")
    runner.contract.multiplier = "2"

    next_id = [400]
    placed_orders = []
    cancelled_orders = []
    runner.ib.client.getReqId = lambda: (next_id.__setitem__(0, next_id[0] + 1) or next_id[0])
    runner.ib.isConnected = lambda: False

    def _place_order(contract, order):
        placed_orders.append(order)
        return SimpleNamespace(order=order, contract=contract, orderStatus=SimpleNamespace(status="PreSubmitted"))

    runner.ib.placeOrder = _place_order
    runner.ib.cancelOrder = lambda order: cancelled_orders.append(order)
    runner.ib.trades = lambda: []
    runner.ib.openTrades = lambda: [
        SimpleNamespace(contract=runner.contract, order=o, orderStatus=SimpleNamespace(status="Submitted"))
        for o in placed_orders if o not in cancelled_orders
    ]

    ts_sig = pd.Timestamp("2026-12-14 09:58:00-05:00")
    na_sig = TradeSignal(
        timestamp=ts_sig, direction="LONG", reason="3B NoiseBand + VWAP 30m",
        entry_price=25100.0, stop_loss=25070.0, take_profit=0.0, stop_distance_points=30.0,
        atr=24.0, rsi=50.0, vwap=25040.0, ema_fast=25055.0, ema_slow=24945.0, strategy_id="3B-NA",
    )
    runner.place_bracket_order(na_sig, quantity=2)
    assert len(placed_orders) == 2
    assert placed_orders[0].orderType == "MKT"
    assert placed_orders[1].orderType == "STP"
    assert runner._active_tp_order is None
    assert runner._trade_initial_tp is None

    # Entry fills 1.5 pts above signal -> SL re-anchors without any TP order error
    fill_ts = pd.Timestamp("2026-12-14 09:59:55-05:00").tz_convert("UTC")
    entry_trade = SimpleNamespace(order=placed_orders[0])
    entry_fill = SimpleNamespace(
        contract=runner.contract,
        execution=SimpleNamespace(
            orderId=placed_orders[0].orderId, side="BOT", shares=2, price=25101.5, time=fill_ts, orderRef="3B-NA:401"
        ),
    )
    runner.ib.positions = lambda: [SimpleNamespace(contract=runner.contract, position=2, avgCost=25101.5 * 2)]
    runner._on_exec_details(entry_trade, entry_fill)
    assert runner._trade_initial_sl == 25071.5
    assert runner._active_stop_order.auxPrice == 25071.5

    # Recover active trade after simulated restart with NO TP LimitOrder on IBKR
    live_sl_order = runner._active_stop_order
    runner._active_signal = None
    runner._active_stop_order = None
    runner._active_stop_orders = []
    runner.ib.reqAllOpenOrders = lambda: [
        SimpleNamespace(contract=runner.contract, order=live_sl_order, orderStatus=SimpleNamespace(status="Submitted"))
    ]
    runner._recover_active_trade()
    assert runner._active_strategy_id == "3B-NA"
    assert runner._active_tp_order is None
    assert runner._active_stop_order is not None and runner._active_stop_order.auxPrice == 25071.5

    # Warm NoiseAreaEngine and feed 10:28 exit bar -> must flatten cleanly on 30m exit
    days = pd.bdate_range("2026-12-03", periods=7)
    hist_rows = []
    for bd in days[:-1]:
        d_s = bd.strftime("%Y-%m-%d")
        for hm, px in [("09:30", 25000.0), ("09:58", 25020.0), ("10:28", 25025.0), ("15:58", 25010.0)]:
            hist_rows.append({
                "timestamp": pd.Timestamp(f"{d_s} {hm}:00-05:00").tz_convert("UTC"),
                "open": px, "high": px + 2.0, "low": px - 2.0, "close": px, "volume": 1000.0,
            })
    runner.noise_area.warmup_from_dataframe(pd.DataFrame(hist_rows), finalize_last_session=True)
    runner._noise_area_warmed_date = pd.Timestamp("2026-12-14").date()
    runner.noise_area.process_bar(pd.Timestamp("2026-12-14 09:30:00-05:00"), 25015.0, 25020.0, 25010.0, 25015.0, 1200.0)

    flattened_reasons = []
    runner.flatten_all = lambda reason="", order_ref="": flattened_reasons.append((reason, order_ref))
    runner._post_fill_bars = 1
    runner._trade_filled_ts_utc = pd.Timestamp("2026-12-14 10:00:00-05:00").tz_convert("UTC")
    bar_df = pd.DataFrame([
        {"timestamp": pd.Timestamp("2026-12-14 10:26:00-05:00").tz_convert("UTC"), "open": 25010.0, "high": 25015.0, "low": 25005.0, "close": 25012.0, "volume": 1000.0},
        {"timestamp": pd.Timestamp("2026-12-14 10:28:00-05:00").tz_convert("UTC"), "open": 25005.0, "high": 25008.0, "low": 24970.0, "close": 24975.0, "volume": 1500.0},
        {"timestamp": pd.Timestamp("2026-12-14 10:30:00-05:00").tz_convert("UTC"), "open": 24975.0, "high": 24980.0, "low": 24970.0, "close": 24978.0, "volume": 500.0},
    ])
    runner.strategy.prepare_dataframe = lambda d: d.assign(vwap=25010.0, ema_fast=25000.0, ema_slow=25015.0, vwap_z=-1.0, hurst=0.5, kalman_vel_atr=0.0)
    runner._now_utc = lambda: pd.Timestamp("2026-12-14 10:30:00-05:00").tz_convert("UTC")
    runner._on_bar_update(bar_df, has_new_bar=True)
    assert any(ref == "3B-NA:30M_EXIT" for _, ref in flattened_reasons)


def test_ibkr_cme_tv_proxy_hybrid_stitch_and_cache() -> None:
    """
    When TradingView returns `endofday` (0 intraday CME bars), TradingViewDataFeed must:
      1. Mark `tv_cme_unavailable = True` and still raise on unadjusted CFD-only `fetch_bars()`.
      2. Refuse empty CME or <3 overlap bars in `stitch_cme_with_proxy()`.
      3. Allow `IBKRNQBotRunner._fetch_latest_bars()` to stitch genuine `useRTH=False` IBKR CME
         bars (`T-10m`) with live 0s TradingView proxy bars using 30-bar median basis while caching
         IBKR `reqHistoricalData` calls across subsequent 10s polls.
    """
    from types import SimpleNamespace
    import pytest
    from ibkr_execution import IBKRNQBotRunner
    from tv_data_feed import TradingViewDataFeed

    ts_proxy = pd.date_range("2026-12-18 14:30:00", periods=20, freq="2min", tz="UTC")
    prx_df = pd.DataFrame(
        {
            "timestamp": ts_proxy,
            "open": [25000.0 + i for i in range(20)],
            "high": [25005.0 + i for i in range(20)],
            "low": [24998.0 + i for i in range(20)],
            "close": [25002.0 + i for i in range(20)],
            "volume": [100.0] * 20,
        }
    )

    tv = TradingViewDataFeed()
    dual_calls = []
    tv._fetch_dual_series = lambda **kwargs: (
        dual_calls.append(kwargs) or pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"]),
        "endofday",
        prx_df,
        "streaming",
    )

    with pytest.raises(RuntimeError, match="refusing unadjusted CFD proxy"):
        tv.fetch_bars("MNQH7", "MNQ", "2 mins", 50)
    assert tv.tv_cme_unavailable is True
    assert len(dual_calls) == 1  # No redundant 1! retry after `endofday`

    with pytest.raises(RuntimeError, match="without genuine CME futures bars"):
        tv.stitch_cme_with_proxy(pd.DataFrame(), prx_df, cme_mode="ibkr_cme_hybrid")

    # < 3 overlapping bars must refuse to fabricate a basis
    short_cme = pd.DataFrame(
        {
            "timestamp": ts_proxy[:3],  # drop_last_cme=True leaves 2 bars -> overlap=2 < 3
            "open": [25280.0 + i for i in range(3)],
            "high": [25285.0 + i for i in range(3)],
            "low": [25278.0 + i for i in range(3)],
            "close": [25282.0 + i for i in range(3)],
            "volume": [400.0] * 3,
        }
    )
    unstitched = tv.stitch_cme_with_proxy(short_cme, prx_df, cme_mode="ibkr_cme_hybrid")
    assert tv.last_stitched_bars_count == 0
    assert len(unstitched) == 3

    # Full IBKR (T-10m) + TV proxy (0s) hybrid via IBKRNQBotRunner
    cfg = BotConfig()
    cfg.ibkr.use_tradingview_data = True
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.contract = SimpleNamespace(symbol="MNQ", localSymbol="MNQH7", conId=77001)
    runner.tv_feed = tv

    # Delayed IBKR CME ends 5 bars earlier (T-10m), so 14 closed bars overlap + 1 dropped incomplete bar
    ibkr_bars = [
        SimpleNamespace(
            date=ts.to_pydatetime(),
            open=25280.0 + i,
            high=25285.0 + i,
            low=25278.0 + i,
            close=25282.0 + i,
            volume=400.0,
        )
        for i, ts in enumerate(ts_proxy[:15])
    ]
    ib_calls = []

    def _mock_req_hist(contract, endDateTime="", durationStr="", barSizeSetting="", whatToShow="", useRTH=True, formatDate=1, keepUpToDate=False):
        ib_calls.append({"durationStr": durationStr, "useRTH": useRTH, "formatDate": formatDate})
        return ibkr_bars

    runner.ib.reqHistoricalData = _mock_req_hist
    tv.fetch_proxy_bars = lambda bar_size="2 mins", n_bars=120: (prx_df.copy(), "streaming")

    out1 = runner._fetch_latest_bars()
    assert isinstance(out1, pd.DataFrame)
    assert len(ib_calls) == 1
    assert ib_calls[0]["useRTH"] is False
    assert ib_calls[0]["formatDate"] == 2
    assert tv.last_cme_update_mode == "ibkr_cme_hybrid"
    assert tv.last_basis_points == 280.0
    assert tv.last_stitched_bars_count == 6
    assert float(out1.iloc[-1]["close"]) == pytest.approx(25002.0 + 19 + 280.0)

    # Second 10s poll must hit 90s IBKR CME cache (0 extra reqHistoricalData calls)
    out2 = runner._fetch_latest_bars()
    assert len(ib_calls) == 1
    assert len(out2) == 20


def test_candidate_b1_max_short_atr_pct_filter(monkeypatch) -> None:
    """Verify Candidate B1 scale-invariant SHORT ATR% ceiling leaves LONG untouched and parses CLI flag."""
    import sys
    import main as bot_main

    def _make_trend_df(direction: str, atr_val: float, close_val: float = 25000.0, include_atr_pct: bool = True) -> pd.DataFrame:
        n_bars = 60
        ts = pd.date_range("2026-10-20 09:30:00", periods=n_bars, freq="2min", tz="America/New_York").tz_convert("UTC")
        if direction == "SHORT":
            opens = [close_val + 10.0] * (n_bars - 1) + [close_val + 12.0]
            highs = [close_val + 15.0] * (n_bars - 1) + [close_val + 20.0]
            lows = [close_val + 5.0] * (n_bars - 1) + [close_val - 2.0]
            closes = [close_val + 8.0] * (n_bars - 1) + [close_val]
            ema_f = [close_val + 14.0] * n_bars
            ema_s = [close_val + 28.0] * n_bars
            ema_t = [close_val + 80.0] * n_bars
            vwap = [close_val + 60.0] * n_bars
            vwap_z = [-1.10] * n_bars
            slope_atr = [-0.25] * n_bars
            rsi = [42.0] * n_bars
            pdh = [close_val + 300.0] * n_bars
            pdl = [close_val - 300.0] * n_bars
        else:
            opens = [close_val - 10.0] * (n_bars - 1) + [close_val - 12.0]
            highs = [close_val - 5.0] * (n_bars - 1) + [close_val + 2.0]
            lows = [close_val - 15.0] * (n_bars - 1) + [close_val - 20.0]
            closes = [close_val - 8.0] * (n_bars - 1) + [close_val]
            ema_f = [close_val - 14.0] * n_bars
            ema_s = [close_val - 28.0] * n_bars
            ema_t = [close_val - 80.0] * n_bars
            vwap = [close_val - 60.0] * n_bars
            vwap_z = [1.10] * n_bars
            slope_atr = [0.25] * n_bars
            rsi = [58.0] * n_bars
            pdh = [close_val + 300.0] * n_bars
            pdl = [close_val - 300.0] * n_bars

        data = {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1200.0] * n_bars,
            "atr": [atr_val] * n_bars,
            "rsi": rsi,
            "vol_ratio": [1.2] * n_bars,
            "ema_spread_atr": [0.25] * n_bars,
            "slow_slope_atr": slope_atr,
            "body_ratio": [0.60] * n_bars,
            "upper_wick_ratio": [0.15] * n_bars,
            "lower_wick_ratio": [0.15] * n_bars,
            "vwap": vwap,
            "vwap_z": vwap_z,
            "kalman_vel_atr": [-0.30 if direction == "SHORT" else 0.30] * n_bars,
            "hurst": [0.58] * n_bars,
            "prev_3_high": highs,
            "prev_3_low": lows,
            "orb_high": [float("nan")] * n_bars,
            "orb_low": [float("nan")] * n_bars,
            "pdh": pdh,
            "pdl": pdl,
            "ema_fast": ema_f,
            "ema_slow": ema_s,
            "ema_trend": ema_t,
        }
        if include_atr_pct:
            data["atr_pct"] = [(atr_val / close_val) * 100.0] * n_bars
        return pd.DataFrame(data)

    # 1. Default max_short_atr_pct == 0.0 allows SHORT at ATR% = 0.20% (50 / 25000)
    cfg_off = BotConfig()
    assert cfg_off.strategy.max_short_atr_pct == 0.0
    strat_off = NQIntradayStrategy(cfg_off.strategy, cfg_off.risk, cfg_off.contract)
    sig_off = strat_off.evaluate_bar(_make_trend_df("SHORT", atr_val=50.0), idx=-1)
    assert sig_off is not None and sig_off.direction == "SHORT"

    # 2. Enabled max_short_atr_pct = 0.16 blocks exact boundary 0.160% (40 / 25000) and 0.200% (50 / 25000)
    cfg_b1 = BotConfig()
    cfg_b1.strategy.max_short_atr_pct = 0.16
    strat_b1 = NQIntradayStrategy(cfg_b1.strategy, cfg_b1.risk, cfg_b1.contract)
    assert strat_b1.evaluate_bar(_make_trend_df("SHORT", atr_val=40.0), idx=-1) is None
    assert strat_b1.evaluate_bar(_make_trend_df("SHORT", atr_val=50.0), idx=-1) is None

    # 3. Fallback when atr_pct column is absent computes atr / close * 100 dynamically
    assert strat_b1.evaluate_bar(_make_trend_df("SHORT", atr_val=40.0, include_atr_pct=False), idx=-1) is None
    sig_ok_no_col = strat_b1.evaluate_bar(_make_trend_df("SHORT", atr_val=39.75, include_atr_pct=False), idx=-1)
    assert sig_ok_no_col is not None and sig_ok_no_col.direction == "SHORT"  # 0.159% < 0.16%

    # 4. ATR% = 0.159% (39.75 / 25000) passes
    sig_ok = strat_b1.evaluate_bar(_make_trend_df("SHORT", atr_val=39.75), idx=-1)
    assert sig_ok is not None and sig_ok.direction == "SHORT"

    # 5. LONG is completely untouched even at ATR% = 0.220% (55 / 25000)
    sig_long = strat_b1.evaluate_bar(_make_trend_df("LONG", atr_val=55.0), idx=-1)
    assert sig_long is not None and sig_long.direction == "LONG"

    # 6. CLI flag parsing via main.parse_args()
    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "paper", "--max-short-atr-pct", "0.16"])
    parsed = bot_main.parse_args()
    assert parsed.max_short_atr_pct == 0.16


def test_partial_entry_stop_qty_preservation_and_immediate_partial_exit_self_heal(tmp_path) -> None:
    """Verify unified 2-lot stop qty is preserved on partial-entry re-anchor, expanded on bar close, and healed immediately on partial exit."""
    from types import SimpleNamespace
    from ib_async import Future
    from ibkr_execution import IBKRNQBotRunner
    from strategy import TradeSignal
    from trade_journal import TradeJournal

    cfg = BotConfig()
    cfg.risk.fixed_contracts = 2
    cfg.risk.enable_partial_tp = False
    cfg.risk.max_daily_loss_usd = 1000.0
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_partial"), timezone="America/New_York")
    runner.contract = Future(conId=840227399, symbol="MNQ", localSymbol="MNQH7", multiplier="2", exchange="CME", currency="USD")
    runner._send_discord_alert = lambda *a, **k: None

    req_counter = iter(range(5000, 5050))
    runner.ib.client = SimpleNamespace(getReqId=lambda: next(req_counter), isConnected=lambda: False)
    placed: list = []
    open_trades: list = []
    positions: list = []
    runner.ib.placeOrder = lambda c, o: placed.append(o) or SimpleNamespace(order=o)
    runner.ib.cancelOrder = lambda o: None
    runner.ib.openTrades = lambda: open_trades
    runner.ib.trades = lambda: open_trades
    runner.ib.positions = lambda: positions

    sig = TradeSignal(
        timestamp=pd.Timestamp("2026-12-29 12:14:00-05:00"),
        strategy_id="MR-B",
        direction="LONG",
        reason="MR-B Low-Vol Bull VWAP Dip",
        entry_price=28061.5,
        stop_loss=28033.0,
        take_profit=28141.5,
        stop_distance_points=28.5,
        atr=14.31,
        rsi=40.6,
        vwap=28141.41,
        ema_fast=28070.0,
        ema_slow=28078.0,
    )
    runner.place_bracket_order(sig, quantity=2)
    parent = runner._active_parent_order
    tp_ord = runner._active_tp_order
    sl_ord = runner._active_stop_order
    assert runner._order_planned_qty[sl_ord.orderId] == 2

    # 1. Simulate IBKR shrinking unified stop & TP to 1 lot during partial entry Fill #1 (1/2 filled)
    sl_ord.totalQuantity = 1
    tp_ord.totalQuantity = 1
    placed.clear()
    fill_t1 = pd.Timestamp("2026-12-29 18:16:09", tz="UTC")
    runner._on_exec_details(
        SimpleNamespace(),
        SimpleNamespace(contract=runner.contract, execution=SimpleNamespace(orderId=parent.orderId, side="BOT", shares=1, price=28062.5, time=fill_t1)),
    )
    assert sl_ord.totalQuantity == 2
    assert sl_ord.auxPrice == 28034.0
    assert sl_ord in placed

    # Partial entry Fill #2 (2/2 filled) restores TP qty to 2 and verifies stop coverage
    positions[:] = [SimpleNamespace(contract=runner.contract, position=2)]
    open_trades[:] = [
        SimpleNamespace(contract=runner.contract, order=tp_ord, orderStatus=SimpleNamespace(status="Submitted", remaining=1, filled=0)),
        SimpleNamespace(contract=runner.contract, order=sl_ord, orderStatus=SimpleNamespace(status="Submitted", remaining=1, filled=0)),
    ]
    placed.clear()
    runner._on_exec_details(
        SimpleNamespace(),
        SimpleNamespace(contract=runner.contract, execution=SimpleNamespace(orderId=parent.orderId, side="BOT", shares=1, price=28062.5, time=fill_t1)),
    )
    assert tp_ord.totalQuantity == 2
    assert sl_ord.totalQuantity == 2
    assert tp_ord in placed and sl_ord in placed

    # 2. Bar-close self-heal expands under-sized 1-lot stop to cover 2 open contracts
    sl_ord.totalQuantity = 1
    open_trades[:] = [
        SimpleNamespace(contract=runner.contract, order=sl_ord, orderStatus=SimpleNamespace(status="Submitted", remaining=1, filled=0)),
    ]
    placed.clear()
    healed = runner._ensure_protective_stop_coverage(fallback_price=28050.0, trigger="bar_close")
    assert healed is True
    assert sl_ord.totalQuantity == 2
    assert sl_ord in placed

    # 3. Partial stop fill (1/2 closed, stop order Filled / remaining=0) immediately submits SELL 1 STP HEAL without _on_bar_update
    open_trades[:] = [
        SimpleNamespace(contract=runner.contract, order=sl_ord, orderStatus=SimpleNamespace(status="Filled", remaining=0, filled=1)),
    ]
    positions[:] = [SimpleNamespace(contract=runner.contract, position=2)]  # briefly stale broker cache
    placed.clear()
    runner._on_exec_details(
        SimpleNamespace(order=SimpleNamespace(orderId=sl_ord.orderId, orderType="STP", totalQuantity=1), orderStatus=SimpleNamespace(status="Filled", remaining=0)),
        SimpleNamespace(contract=runner.contract, execution=SimpleNamespace(orderId=sl_ord.orderId, side="SLD", shares=1, price=28034.75, time=pd.Timestamp("2026-12-29 18:30:09", tz="UTC"))),
    )
    assert len(placed) == 1
    heal_ord = placed[0]
    assert heal_ord.orderType == "STP"
    assert heal_ord.action == "SELL"
    assert heal_ord.totalQuantity == 1
    assert heal_ord.auxPrice == 28034.0
    assert heal_ord.orderRef == "MR-B:HEAL"


def test_tastytrade_dxlink_symbol_mapping_and_compact_parser():
    from tastytrade_data_feed import (
        TastytradeDXLinkFeed,
        ibkr_symbol_to_dxlink_symbol,
        parse_dxlink_compact_events,
    )

    assert ibkr_symbol_to_dxlink_symbol("MNQH7", "MNQ", ref_year=2026) == "/MNQH27:XCME"
    assert ibkr_symbol_to_dxlink_symbol("NQH7", "NQ", ref_year=2026) == "/NQH27:XCME"
    assert ibkr_symbol_to_dxlink_symbol("MESH7", "MES", ref_year=2026) == "/MESH27:XCME"
    assert ibkr_symbol_to_dxlink_symbol("ESH7", "ES", ref_year=2026) == "/ESH27:XCME"
    assert ibkr_symbol_to_dxlink_symbol("MNQZ26", "MNQ", ref_year=2026) == "/MNQZ26:XCME"
    assert ibkr_symbol_to_dxlink_symbol("/MNQH27:XCME", "MNQ", ref_year=2026) == "/MNQH27:XCME"
    # Decade roll: 2029 seeing H0 -> 2030
    assert ibkr_symbol_to_dxlink_symbol("MNQH0", "MNQ", ref_year=2029) == "/MNQH30:XCME"

    ts1 = 1798749600000
    ts2 = ts1 + 120000
    compact_candles = [
        "Candle",
        [
            "/MNQH27:XCME{=2m}", 0, ts1, 27480.0, 27490.0, 27475.0, 27485.0, 1200.0, 27482.5, 550.0, 650.0,
            "/MNQH27:XCME{=2m}", 0, ts2, 27485.0, 27488.0, 27480.0, "NaN", 100.0, "NaN", None, None,
            "/MNQH27:XCME{=2m}", 0x02, ts1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    ]
    events = parse_dxlink_compact_events(compact_candles)
    assert len(events) == 3
    assert events[0][0] == "Candle"
    assert events[0][1]["vwap"] == 27482.5
    assert events[0][1]["bidVolume"] == 550.0
    assert events[0][1]["askVolume"] == 650.0

    feed = TastytradeDXLinkFeed(client_secret="s", refresh_token="r", tick_size=0.25)
    # Ingest first two only -> ts1 stored, ts2 (NaN close) skipped
    feed._ingest_events(events[:2], "/MNQH27:XCME")
    assert len(feed._candles) == 1
    assert feed._candles[ts1]["bar_vwap"] == 27482.5
    # Ingest REMOVE_EVENT -> ts1 removed
    feed._ingest_events(events[2:], "/MNQH27:XCME")
    assert len(feed._candles) == 0

    quote_ev = parse_dxlink_compact_events(["Quote", ["/MNQH27:XCME", 27484.75, 27485.25, 4.0, 6.0]])
    feed._ingest_events(quote_ev, "/MNQH27:XCME")
    q = feed.get_latest_quote()
    assert q is not None
    assert q["bid_price"] == 27484.75
    assert q["ask_price"] == 27485.25
    assert q["bid_size"] == 4.0
    assert q["ask_size"] == 6.0


def test_nq_runner_feed_priority_fallback_and_microstructure_journal(tmp_path):
    import json
    from types import SimpleNamespace
    from ib_async import Future
    from config import BotConfig
    from ibkr_execution import IBKRNQBotRunner
    from trade_journal import TradeJournal

    ts = pd.date_range("2026-12-31 15:00:00", periods=5, freq="2min", tz="UTC")
    tt_df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [27480.0 + i for i in range(5)],
            "high": [27485.0 + i for i in range(5)],
            "low": [27478.0 + i for i in range(5)],
            "close": [27482.0 + i for i in range(5)],
            "volume": [1000.0] * 5,
            "bar_vwap": [27481.5 + i for i in range(5)],
            "bid_volume": [420.0] * 5,
            "ask_volume": [580.0] * 5,
        }
    )
    tv_df = tt_df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    tv_df["close"] = tv_df["close"] - 2.0

    # 1. Auto mode with TT credentials -> Tastytrade primary, journal logs microstructure fields
    cfg = BotConfig()
    cfg.ibkr.data_feed_provider = "auto"
    cfg.ibkr.tastytrade_client_secret = "dummy_secret"
    cfg.ibkr.tastytrade_refresh_token = "dummy_refresh"
    cfg.ibkr.use_tradingview_data = True
    runner = IBKRNQBotRunner(cfg, mode="paper")
    runner.journal = TradeJournal(base_dir=str(tmp_path / "j_tt"), timezone="America/New_York")
    runner.contract = Future(conId=840227399, symbol="MNQ", localSymbol="MNQH7", multiplier="2", exchange="CME", currency="USD")
    assert runner.tt_feed is not None and runner.tv_feed is not None

    runner.tt_feed.fetch_bars = lambda **kw: tt_df.copy()
    runner.tt_feed.get_latest_quote = lambda: {"bid_price": 27485.75, "ask_price": 27486.0, "bid_size": 2.0, "ask_size": 3.0, "age_sec": 0.2}
    runner.tv_feed.fetch_bars = lambda **kw: tv_df.copy()

    got = runner._fetch_latest_bars()
    assert runner._last_active_feed == "tastytrade_dxlink"
    assert float(got["close"].iloc[-1]) == 27486.0

    # Preserve extra cols through _bars_to_dataframe and journal via _on_bar_update
    runner._check_pending_entry_guards = lambda bars: False
    runner._check_clock_watchdog = lambda: False
    runner._on_bar_update(got, True)
    evs = []
    for p in sorted((tmp_path / "j_tt" / "events").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                evs.append(json.loads(line))
    bar_evs = [e for e in evs if e.get("event") == "bar"]
    assert len(bar_evs) == 1
    assert bar_evs[0]["feed"] == "tastytrade_dxlink"
    assert bar_evs[0]["bar_vwap"] == 27485.5
    assert bar_evs[0]["bid_volume"] == 420.0
    assert bar_evs[0]["ask_volume"] == 580.0
    assert bar_evs[0]["bar_delta"] == 160.0
    assert bar_evs[0]["quote_bid"] == 27485.75
    assert bar_evs[0]["quote_ask"] == 27486.0

    # 2. Automatic fallback to TV / hybrid when Tastytrade raises
    def _boom(**kw):
        raise RuntimeError("stale")

    runner.tt_feed.fetch_bars = _boom
    got_fb = runner._fetch_latest_bars()
    assert runner._last_active_feed == "tradingview"
    assert float(got_fb["close"].iloc[-1]) == 27484.0

    # 3. DATA_FEED_PROVIDER=ibkr disables both external feeds
    cfg_ib = BotConfig()
    cfg_ib.ibkr.data_feed_provider = "ibkr"
    cfg_ib.ibkr.tastytrade_client_secret = "dummy_secret"
    cfg_ib.ibkr.tastytrade_refresh_token = "dummy_refresh"
    cfg_ib.ibkr.use_tradingview_data = True
    runner_ib = IBKRNQBotRunner(cfg_ib, mode="paper")
    assert runner_ib.tt_feed is None
    assert runner_ib.tv_feed is None





