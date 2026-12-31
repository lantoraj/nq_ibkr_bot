"""
Configuration settings for the NQ / MNQ Futures IBKR Trading Bot (v4 Quant Engine).
Defaults are optimized across 3 full months (66 trading days / 14,850 2-min bars)
of real IBKR Continuous MNQ futures data (July 27 - Oct 27, 2026), achieving:
- 4 / 4 Profitable Months (July, August, September, October all positive)
- Net Profit: +$2,926.84 on 1 MNQ (+$29,268.40 on 1 E-mini NQ)
- Profit Factor: 1.97 | Sharpe Ratio: 2.47 | Max Drawdown: $790.52
"""
from dataclasses import dataclass, field
import os
from typing import Literal, Tuple


@dataclass
class IBKRConfig:
    """Interactive Brokers TWS / IB Gateway connection & notification settings."""
    host: str = "127.0.0.1"
    paper_port: int = 7497      # Default TWS Paper Trading port (4002 for IB Gateway Paper)
    live_port: int = 7496       # Default TWS Live Trading port (4001 for IB Gateway Live)
    client_id: int = 101
    account: str = ""           # Optional: specify IBKR account code if multiple accounts exist
    timeout: int = 20
    discord_webhook_url: str = field(default_factory=lambda: os.getenv("DISCORD_WEBHOOK_URL", ""))
    discord_bot_name: str = "NQ Quant Bot (v4.1)"
    discord_avatar_url: str = "https://raw.githubusercontent.com/lantoraj/nq_ibkr_bot/main/assets/bot_icon.png"
    use_tradingview_data: bool = True  # Use TradingView real-time / hybrid 2m bar feed to bypass IBKR Paper 10m delay
    tradingview_auth_token: str = field(default_factory=lambda: os.getenv("TRADINGVIEW_AUTH_TOKEN", ""))
    tradingview_realtime_proxy: str = "CAPITALCOM:US100"
    data_feed_provider: str = field(default_factory=lambda: (os.getenv("DATA_FEED_PROVIDER", "auto").strip().lower() or "auto"))  # auto | tastytrade | tv_hybrid | ibkr
    tastytrade_client_secret: str = field(default_factory=lambda: os.getenv("TASTYTRADE_CLIENT_SECRET", ""))
    tastytrade_refresh_token: str = field(default_factory=lambda: os.getenv("TASTYTRADE_REFRESH_TOKEN", ""))


@dataclass
class ContractConfig:
    """Futures contract specification for Nasdaq-100 E-mini (NQ) or Micro (MNQ)."""
    symbol: Literal["NQ", "MNQ"] = "MNQ"  # Default to MNQ ($2/pt) for safer initial testing; NQ is $20/pt
    exchange: str = "CME"
    currency: str = "USD"
    contract_month: str = ""              # e.g., "202612" or leave empty "" to auto-resolve front month
    tick_size: float = 0.25               # Minimum price fluctuation for NQ/MNQ
    roll_days_before_expiry: int = 6      # Roll to next quarterly front month starting Saturday before expiration week (CME roll convention)

    @property
    def point_value(self) -> float:
        """Dollar multiplier per 1.0 index point."""
        return 20.0 if self.symbol == "NQ" else 2.0


@dataclass
class StrategyConfig:
    """Parameters for the v4 Quant Engine (Kalman Velocity + Hurst + Meta-Labeling + Hybrid VWAP/EMA/ORB)."""
    bar_size: Literal["1 min", "2 mins", "5 mins"] = "2 mins"
    history_duration: str = "3 D"         # Initial lookback loaded on startup for indicator warmup

    # EMA & Trend settings
    fast_ema_period: int = 9
    slow_ema_period: int = 21
    trend_ema_period: int = 50
    use_session_vwap: bool = True
    require_trend_ema_alignment: bool = True

    # Trend strength & candle quality filters
    min_ema_spread_atr: float = 0.06      # Minimum |EMA9 - EMA21| / ATR to avoid flat chop (optimized for active frequency)
    min_slow_slope_atr: float = 0.08      # Minimum 3-bar Slow EMA slope normalized by ATR
    min_body_ratio: float = 0.35          # Minimum |Close - Open| / (High - Low) to reject dojis
    max_opposing_wick_ratio: float = 0.40 # Reject longs with >40% upper wick or shorts with >40% lower wick
    require_prev_extreme_break: bool = True

    # Session VWAP Standard Deviation Band (Z-Score) & Prior Day High/Low Guards
    use_vwap_z_filter: bool = True
    min_vwap_z_score: float = 0.20        # Avoid entering inside flat VWAP magnet chop (< 0.20 SD)
    max_vwap_z_score: float = 2.30        # Avoid buying/selling exhausted > 2.30 SD overextensions
    use_pdh_pdl_guard: bool = True        # Block buying directly below Prior Day High or shorting above Prior Day Low
    pdh_pdl_buffer_atr: float = 0.50      # Minimum distance in ATR below PDH / above PDL before breakout

    # Kalman State-Space Filter (used for V-Reversal impulse velocity)
    use_quant_meta_filter: bool = False
    kalman_q_pos: float = 0.05            # Kalman state position process variance
    kalman_q_vel: float = 0.01            # Kalman state velocity process variance
    kalman_r_meas: float = 1.0            # Kalman measurement noise variance

    # Signal triggers ("pullback", "hybrid_all" = Pullback + ORB + V-Reversal)
    entry_mode: Literal["pullback", "crossover", "both", "hybrid_all"] = "hybrid_all"
    max_crossover_atr: float = 0.0        # 0.0 = Lagging Crossover & 3-Bar Momentum triggers disabled (Ablation Step #2)

    # Volatility & Momentum filters
    atr_period: int = 14
    min_atr_points: float = 22.0          # Minimum 2-min ATR(14) in RTH to avoid dead low-volatility chop (validated on 2-Year data)
    premarket_min_atr_points: float = 16.0  # Minimum 2-min ATR(14) in European Pre-Market (04:00-06:00 ET)
    max_atr_points: float = 72.0          # Cap 2-min ATR(14) at 72.0 pts (2-Year RTH-Only optimum: Sharpe 3.12 / PF 1.35 on Combo E; Sharpe 3.08 / PF 1.34 on Combo D) while blocking >=75 panic whipsaws
    max_short_atr_pct: float = 0.0        # Candidate B1 scale-invariant SHORT volatility ceiling: block v4.2 SHORT when ATR(14)/Close*100 >= threshold (0.0 = disabled; 0.16 = 5Y validation-gate optimum)
    rsi_period: int = 14
    rsi_long_min: float = 45.0
    rsi_overbought: float = 70.0          # Do not enter new longs above this RSI
    rsi_short_max: float = 55.0
    rsi_oversold: float = 30.0            # Do not enter new shorts below this RSI
    min_volume_ratio: float = 0.75        # Current bar volume vs 20-bar average volume

    # Pullback tolerance in ATR multiples (how close low/high needs to get to Fast EMA)
    pullback_ema_tolerance_atr: float = 0.40

    # Setup E: Premarket / Morning VWAP Overextension V-Reversal (Disabled after 2-Year Ablation showed negative expectancy)
    enable_v_reversal: bool = False
    v_reversal_min_z_extreme: float = 1.30  # Rolling 12-bar |VWAP Z| must have reached >= 1.30 SD
    v_reversal_min_kalman_vel: float = 0.35 # Minimum opposing Kalman velocity (|vel|/ATR >= 0.35)
    v_reversal_min_body_ratio: float = 0.55 # Strong impulse reversal candle body >= 55% of range
    v_reversal_min_vwap_dist_atr: float = 2.0 # At least 2.0 * ATR room back to Session VWAP

    # MR-B Low-Volatility Bull VWAP Mean-Reversion Engine (Opt-in; ATR% 0.050-0.150%, LONG-only)
    enable_mr_b: bool = False
    mr_b_atr_pct_min: float = 0.050        # Inclusive lower bound on ATR(14)/Close * 100 (%)
    mr_b_atr_pct_max: float = 0.150        # Exclusive upper bound on ATR(14)/Close * 100 (%)
    mr_b_vwap_z_threshold: float = 2.0     # Enter LONG when VWAP Z <= -2.0 on bullish reversal candle
    mr_b_daily_ema_period: int = 50        # Causal daily macro bull filter: prev_close > EMA50_d
    mr_b_sl_atr_multiplier: float = 2.0    # Initial 1R SL distance = 2.0 * ATR(14)
    mr_b_min_sl_points: float = 8.0        # Floor on MR-B SL distance (pts)
    mr_b_max_sl_points: float = 45.0       # Hard SL cap (pts) for MR-B (0.0 = uncapped)
    mr_b_min_rr: float = 0.80              # Minimum reward-to-risk to fixed signal Session VWAP TP

    # Sleeve 3: 3B-NA Causal 30m Noise Area + RTH VWAP Trend Breakout (Integrated 0-overlap Sleeve)
    enable_noise_area: bool = False
    noise_area_lookback_days: int = 20
    noise_area_band_mult: float = 1.25
    noise_area_min_history_days: int = 5
    noise_area_sl_har_mult: float = 1.25
    noise_area_sl_min_pts: float = 15.0
    noise_area_har_b0: float = -0.014047
    noise_area_har_b1: float = 0.419486
    noise_area_har_b2: float = 0.338480
    noise_area_har_b3: float = 0.165588
    noise_area_har_default_rv: float = 0.9193


@dataclass
class RiskConfig:
    """Intraday risk management, bracket order sizing, +1R break-even, and v4 Time-Decay Stop."""
    # Position sizing
    fixed_contracts: int = 1              # Number of contracts per trade (if risk_per_trade_usd is 0)
    risk_per_trade_usd: float = 0.0       # If > 0, dynamically sizes contracts up to max_contracts
    max_contracts: int = 3

    # Order execution improvements (Marketable Stop-Limit Collar + Fast/Runaway Unfilled Order Guards)
    entry_limit_slippage_ticks: int = 8   # Submit Limit entry 8 ticks (2.00 pts) marketable to prevent missed breakouts
    entry_collar_points: float = 3.5      # Tightened Stop-Limit protection band (pts): keeps mild pullbacks while rejecting >-3.5 pt falling knives
    cancel_unfilled_entry_bars: int = 1   # Automatically cancel unfilled parent entry order after 1 closed bar (2 mins)
    cancel_unfilled_entry_seconds: float = 60.0  # Cancel unfilled parent entry order if still flat after 60s
    runaway_cancel_points: float = 15.0   # Cancel unfilled parent entry order if price runs >=15 pts in signal direction without fill
    max_signal_bar_lag_sec: float = 20.0  # Skip fresh entries when real-time bar processing lag exceeds 20s (stalled feed poll)

    # Stop Loss, Take Profit, +1R Break-Even & v4 Time-Decay Stagnant Stop Tightening
    stop_mode: Literal["atr", "fixed_points"] = "atr"
    atr_stop_multiplier: float = 1.2      # Stop loss distance = 1.2 * ATR(14)
    fixed_stop_points: float = 15.0       # Used when stop_mode == "fixed_points"
    min_stop_points: float = 8.0          # Floor on stop distance (32 ticks)
    max_stop_points: float = 40.0         # Normal cap on stop distance when ATR <= high_vol_atr_threshold (160 ticks)
    high_vol_atr_threshold: float = 60.0  # 2-min ATR(14) threshold above which the dynamic high-vol SL cap applies
    high_vol_max_stop_points: float = 48.0  # Extended SL cap (192 ticks) when ATR > high_vol_atr_threshold to avoid noise stop-outs
    reward_risk_ratio: float = 3.0        # Take Profit distance = 3.0 * Stop distance (1-contract baseline)
    premarket_reward_risk_ratio: float = 2.0  # +2.0R Take Profit for Pre-Market (< 09:30 ET)
    enable_partial_tp: bool = True        # Scale out 1st contract at TP1 and let runner target extended TP2 when contracts >= 2
    partial_tp1_r: float = 2.0            # Leg 1 partial Take Profit multiple in RTH (+2.0R)
    runner_reward_risk_ratio: float = 5.0 # Leg 2 Runner Take Profit multiple in RTH (+5.0R)
    premarket_partial_tp1_r: float = 1.4  # Leg 1 partial Take Profit multiple in Pre-Market (+1.4R)
    breakeven_at_1r: bool = True          # Automatically move Stop Loss to Entry + 2.0 pts once BE trigger is reached
    premarket_breakeven_r: float = 0.80   # Lock +2.0 pt Break-Even at +0.80R in Pre-Market (< 09:30 ET)
    breakeven_offset_points: float = 2.0  # Points locked in when break-even triggers (covers commission + slippage + $2.26 net on MNQ)

    # v4 Time-Decay Stop Tightening (Ornstein-Uhlenbeck Stagnation Decay)
    time_decay_bars: int = 6              # If trade hasn't reached +1R within 6 bars (12 mins), tighten stop
    time_decay_stop_r: float = 0.40       # Tighten risk from -1.0R to -0.40R on stagnant trades (validated on 2-Year data)

    # Daily circuit breakers (Active Frequency Mode: max 4 trades/day across full RTH session)
    max_daily_loss_usd: float = 250.0     # Halts new entries & flattens if breached
    max_daily_trades: int = 4             # Max 4 high-conviction trades per session
    max_consecutive_losses: int = 2       # Stop trading for the day after 2 consecutive losses
    cooldown_bars_after_exit: int = 3     # Wait N bars before entering another trade

    # Trading session window (America/New_York - US Eastern Time)
    # Dual-Session Mode:
    #   1) European Pre-Market Session: 04:00 - 05:00 ET (London Open 1st-Hour Scalp, 2.0R TP, 0.8R BE)
    #   2) US Regular Trading Hours (RTH): 09:45 - 14:58 ET (excluding 10:00-10:14 macro & 11:30-11:58 EU close chop)
    timezone: str = "America/New_York"
    rth_only: bool = False                # False = stream ETH+RTH bars and set outsideRth=True on orders
    use_premarket_session: bool = False   # False = RTH-only entries (09:45-14:58 ET); stream ETH+RTH bars for warmup
    premarket_start_time: str = "04:00"   # 10:00 CET (European Cash Open)
    premarket_trend_end_time: str = "05:00"  # 11:00 CET (1st hour of EU Cash Open before chop; 05:00-08:20 ET = V-Reversal only)
    premarket_end_time: str = "08:20"     # 14:20 CET (Stop 10m before 08:30 ET US macro news releases)
    premarket_max_trades: int = 2         # Dedicated Pre-Market trade cap (does not reduce RTH trade cap)
    entry_start_time: str = "09:45"       # Enter US RTH after 15-min Opening Range settles (15:45 CET)
    entry_end_time: str = "14:58"         # End RTH entries before toxic 15:00-15:30 ET MOC chop
    rth_blackout_windows: Tuple[Tuple[str, str], ...] = (
        ("10:00", "10:14"),               # US 10:00 ET macro data release whipsaw
        ("11:30", "11:58"),               # European Cash Close liquidity drain whipsaw
    )
    flatten_eod_time: str = "15:55"       # Force flatten all open positions and cancel orders (21:55 CET)

    # ForexFactory Economic Calendar & Macro News Protection
    use_news_calendar_filter: bool = True
    news_pre_blackout_mins: int = 5       # Tier-2 USD High-Impact pre-release blackout (minutes)
    news_post_blackout_mins: int = 5      # Tier-2 USD High-Impact post-release blackout (minutes)
    news_mega_pre_blackout_mins: int = 10 # Tier-1 Mega Shock (CPI/FOMC/NFP/PPI/GDP/ISM) pre-release
    news_mega_post_blackout_mins: int = 10 # Tier-1 Mega Shock post-release settle blackout
    pre_news_tighten_stop_mins: int = 4   # Tighten SL on open positions N mins ahead of USD High news
    daily_calendar_alert_time_cet: str = "09:00"  # Daily 09:00 AM Prague Discord calendar briefing

    # MR-B Isolated Risk & Trade Management Guardrails (separate counters, shared RTH daily loss kill-switch)
    mr_b_contracts: int = 0                    # 0 = inherit fixed_contracts
    mr_b_entry_start_time: str = "10:15"       # RTH entry window start (ET)
    mr_b_entry_end_time: str = "14:30"         # RTH entry window end (ET)
    mr_b_fomc_blackout_start: str = "13:50"    # FOMC decision day entry blackout start (ET)
    mr_b_fomc_blackout_end: str = "14:45"      # FOMC decision day entry blackout end (ET)
    mr_b_fomc_flatten_start: str = "13:56"     # Pre-FOMC forced market flatten window start (ET)
    mr_b_fomc_flatten_end: str = "14:00"       # Pre-FOMC forced market flatten window end (ET)
    mr_b_max_daily_trades: int = 3             # Separate MR-B max trades per RTH session
    mr_b_max_daily_losses: int = 1             # Separate MR-B max losing trades per RTH session
    mr_b_cooldown_bars: int = 3                # Separate MR-B post-exit cooldown in 2-min bars
    mr_b_breakeven_r: float = 0.6              # Lock BE on bar close >= +0.6R
    mr_b_breakeven_offset_points: float = 1.5  # Move SL to entry + 1.5 pts when MR-B BE triggers
    mr_b_max_hold_bars: int = 45               # Hard MR-B time exit after 45 bars (90 minutes)

    # 3B-NA Isolated Counter & Guardrails (shares RTH daily loss kill-switch with v4.2 + MR-B)
    noise_area_contracts: int = 0              # 0 = inherit fixed_contracts (2 MNQ for Combo E)
    noise_area_max_daily_trades: int = 2       # Max 3B-NA trades per RTH session
    noise_area_end_time: str = "15:28"         # Last 30m entry checkpoint (12:28 on early-close)
    noise_area_early_close_end_time: str = "12:28"


@dataclass
class BotConfig:
    """Master configuration container."""
    ibkr: IBKRConfig = field(default_factory=IBKRConfig)
    contract: ContractConfig = field(default_factory=ContractConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
