"""
CLI Entry Point for the NQ / MNQ Futures IBKR Trading Bot.

Usage examples:
  1. Run Backtest on synthetic or CSV data:
     python main.py --mode backtest
     python main.py --mode backtest --csv data/nq_1m.csv --symbol NQ

  2. Download historical bars from IBKR TWS/Gateway to CSV:
     python main.py --mode download-history --csv data/mnq_history.csv --duration "5 D"

  3. Run Live / Paper Trading on IBKR TWS or Gateway:
     python main.py --mode paper --symbol MNQ --bar-size "1 min"
     python main.py --mode live --symbol NQ --bar-size "5 mins"
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from backtest import Backtester, generate_synthetic_nq_data
from config import BotConfig


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Silence noisy ib_async wrapper/client portfolio & position heartbeats from unrelated account holdings
    logging.getLogger("ib_async.wrapper").setLevel(logging.WARNING)
    logging.getLogger("ib_async.client").setLevel(logging.WARNING)
    logging.getLogger("ib_async.ib").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NQ / MNQ Futures Intraday Trading Bot (IBKR + Python)")
    parser.add_argument(
        "--mode",
        choices=["backtest", "paper", "live", "download-history"],
        default="backtest",
        help="Execution mode (default: backtest)",
    )
    parser.add_argument(
        "--symbol",
        choices=["NQ", "MNQ"],
        default="MNQ",
        help="Futures symbol: MNQ ($2/pt Micro) or NQ ($20/pt E-mini)",
    )
    parser.add_argument(
        "--contract-month",
        default="",
        help="Optional contract month e.g. '202612' (leave empty to auto-select front month)",
    )
    parser.add_argument(
        "--bar-size",
        choices=["1 min", "2 mins", "5 mins"],
        default="2 mins",
        help="Intraday bar timeframe (default: '2 mins' - optimized)",
    )
    parser.add_argument(
        "--entry-mode",
        choices=["pullback", "crossover", "both", "hybrid_all"],
        default="hybrid_all",
        help="Signal trigger mode: pullback, crossover, both, or hybrid_all (default: hybrid_all)",
    )
    parser.add_argument(
        "--contracts",
        type=int,
        default=1,
        help="Fixed number of contracts per trade (default: 1)",
    )
    parser.add_argument(
        "--max-daily-loss",
        type=float,
        default=250.0,
        help="Daily loss limit in USD before halting (default: 250.0)",
    )
    parser.add_argument(
        "--csv",
        default="",
        help="Path to historical CSV file for backtesting or downloading history",
    )
    parser.add_argument(
        "--duration",
        default="5 D",
        help="IBKR history duration when using --mode download-history (default: '5 D')",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="IBKR TWS / Gateway host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Override IBKR port (defaults: 7497 for paper, 7496 for live)",
    )
    parser.add_argument(
        "--client-id",
        type=int,
        default=101,
        help="IBKR API clientId (default: 101)",
    )
    parser.add_argument(
        "--discord-webhook",
        default="",
        help="Optional Discord Webhook URL for live trade entry/exit notifications (or set DISCORD_WEBHOOK_URL env var)",
    )
    parser.add_argument(
        "--bot-name",
        default="",
        help="Optional custom Discord bot display name (e.g. 'NQ Quant Bot v4.1 (Combo E - MNQ)')",
    )
    parser.add_argument(
        "--premarket-min-atr",
        type=float,
        default=-1.0,
        help="Override premarket_min_atr_points (e.g. 16.0 for Combo D, 22.0 for Combo E)",
    )
    parser.add_argument(
        "--no-partial-tp",
        action="store_true",
        help="Disable 2-contract partial take-profit scale-out even when --contracts >= 2",
    )
    parser.add_argument(
        "--partial-tp1-r",
        type=float,
        default=2.0,
        help="Partial TP1 R-multiple for Leg 1 in RTH when contracts >= 2 (default: 2.0)",
    )
    parser.add_argument(
        "--runner-rr",
        type=float,
        default=5.0,
        help="Runner TP2 R-multiple for Leg 2 in RTH when contracts >= 2 (default: 5.0)",
    )
    parser.add_argument(
        "--enable-mr-b",
        action="store_true",
        help="Enable MR-B Low-Vol Bull VWAP Mean-Reversion alongside v4.2 (ATR%% 0.050-0.150%%, LONG-only)",
    )
    parser.add_argument(
        "--mr-b-contracts",
        type=int,
        default=0,
        help="Contract quantity for MR-B trades (0 = inherit --contracts)",
    )
    parser.add_argument(
        "--mr-b-max-sl-pts",
        type=float,
        default=45.0,
        help="Hard Stop Loss cap in points for MR-B trades (default: 45.0; 0 = uncapped)",
    )
    parser.add_argument(
        "--enable-noise-area",
        action="store_true",
        help="Enable 3B-NA Causal 30m Noise Area + RTH VWAP sleeve alongside v4.2 + MR-B (HOLD 3B policy)",
    )
    parser.add_argument(
        "--noise-area-contracts",
        type=int,
        default=0,
        help="Contract quantity for 3B-NA trades (0 = inherit --contracts)",
    )
    parser.add_argument(
        "--noise-area-band-mult",
        type=float,
        default=1.25,
        help="3B-NA Noise Band multiplier (default: 1.25)",
    )
    parser.add_argument(
        "--max-short-atr-pct",
        type=float,
        default=0.0,
        help="Candidate B1 regime filter: block v4.2 SHORT entries when ATR(14)/Close*100 >= threshold (e.g. 0.16; 0.0 = disabled)",
    )
    parser.add_argument(
        "--instant-fill-backtest",
        action="store_true",
        help="Use simplified instant-fill execution in backtest instead of production P1 StopLimit execution",
    )
    return parser.parse_args()


def main() -> int:
    setup_logging()
    args = parse_args()
    logger = logging.getLogger("nq_ibkr_bot")

    cfg = BotConfig()
    cfg.contract.symbol = args.symbol
    cfg.contract.contract_month = args.contract_month
    cfg.strategy.bar_size = args.bar_size
    cfg.strategy.entry_mode = args.entry_mode
    cfg.risk.fixed_contracts = args.contracts
    cfg.risk.max_daily_loss_usd = args.max_daily_loss
    cfg.risk.enable_partial_tp = not args.no_partial_tp
    cfg.risk.partial_tp1_r = args.partial_tp1_r
    cfg.risk.runner_reward_risk_ratio = args.runner_rr
    cfg.strategy.enable_mr_b = bool(args.enable_mr_b)
    cfg.risk.mr_b_contracts = int(args.mr_b_contracts)
    cfg.strategy.mr_b_max_sl_points = float(args.mr_b_max_sl_pts)
    cfg.strategy.enable_noise_area = bool(args.enable_noise_area)
    cfg.risk.noise_area_contracts = int(args.noise_area_contracts)
    cfg.strategy.noise_area_band_mult = float(args.noise_area_band_mult)
    cfg.strategy.max_short_atr_pct = max(0.0, float(args.max_short_atr_pct))
    cfg.ibkr.host = args.host
    cfg.ibkr.client_id = args.client_id
    if args.discord_webhook:
        cfg.ibkr.discord_webhook_url = args.discord_webhook
    if args.bot_name:
        cfg.ibkr.discord_bot_name = args.bot_name
    if args.premarket_min_atr > 0:
        cfg.strategy.premarket_min_atr_points = args.premarket_min_atr

    if args.port > 0:
        if args.mode == "live":
            cfg.ibkr.live_port = args.port
        else:
            cfg.ibkr.paper_port = args.port

    if args.mode == "backtest":
        if args.csv and Path(args.csv).exists():
            logger.info("Loading historical data from %s...", args.csv)
            df = pd.read_csv(args.csv)
        else:
            logger.info("Generating 5 days of synthetic 1-minute RTH NQ futures bars for backtest...")
            df = generate_synthetic_nq_data(num_days=5)

        comm = 0.62 if cfg.contract.symbol == "MNQ" else 2.10
        bt = Backtester(
            cfg,
            commission_per_side_usd=comm,
            slippage_ticks=1,
            use_limit_execution=not args.instant_fill_backtest,
        )
        result = bt.run(df)
        metrics = result["metrics"]
        trades_df: pd.DataFrame = result["trades_df"]

        print("\n" + "=" * 68)
        print(f"  NQ / MNQ INTRADAY BACKTEST REPORT ({cfg.contract.symbol} | {cfg.strategy.bar_size})")
        print("=" * 68)
        for k, v in metrics.items():
            if k == "by_strategy":
                continue
            print(f"  {k:<22}: {v}")
        if cfg.strategy.enable_mr_b and isinstance(metrics.get("by_strategy"), dict):
            print("-" * 68)
            print("  Per-Strategy Breakdown (Separate Counters + PREEMPT_V42):")
            for sid, stats in metrics["by_strategy"].items():
                extra = f" | PREEMPT_V42: {stats['preempt_count']}" if sid == "MR-B" else ""
                print(
                    f"  {sid:<22}: trades={stats['trades']} (W:{stats['wins']}/L:{stats['losses']}, "
                    f"WR {stats['win_rate_pct']}%) | Net=${stats['net_pnl_usd']:+.2f}{extra}"
                )
        print("=" * 68)

        if not trades_df.empty:
            print("\nRecent Simulated Trades:")
            cols = [
                "entry_time",
                "exit_time",
                *(["strategy_id"] if "strategy_id" in trades_df.columns and (cfg.strategy.enable_mr_b or cfg.strategy.enable_noise_area) else []),
                "direction",
                "contracts",
                "entry_price",
                "exit_price",
                "exit_reason",
                "net_pnl_usd",
            ]
            print(trades_df[cols].tail(10).to_string(index=False))
        return 0

    # Lazy import IBKR runner so offline backtesting works even without TWS open
    from ibkr_execution import IBKRNQBotRunner

    if args.mode == "download-history":
        out_csv = args.csv or f"data/{cfg.contract.symbol.lower()}_history.csv"
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        runner = IBKRNQBotRunner(cfg, mode="paper")
        runner.download_historical_csv(out_csv, duration=args.duration)
        return 0

    if args.mode == "live":
        logger.warning("STARTING IN LIVE TRADING MODE ON REAL ACCOUNT PORT %d!", cfg.ibkr.live_port)

    runner = IBKRNQBotRunner(cfg, mode=args.mode)
    runner.run_streaming()
    return 0


if __name__ == "__main__":
    sys.exit(main())
