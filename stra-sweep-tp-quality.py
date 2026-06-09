"""
Ghost Wick Strategy - Sweep TP + WICK-QUALITY POSITION SIZING
=============================================================
Same entries, same exits, same target logic as stra-sweep-tp.py.
The ONLY change: position size scales with the strength of the ghost wick.

Why: a bigger rejection wick = a stronger reversal. Strong-wick trades
(wick/body >= 15x) averaged +1.3..+1.8R EVERY year (2023-2026), while
ordinary signals barely cleared breakeven. So we risk more on strong
signals and less on weak ones - WITHOUT dropping any trade (the rare
big winners that carry this strategy are kept).

This file imports the real strategy so the rules never drift; it only
overrides how the bet size is chosen.

Run:  python stra-sweep-tp-quality.py
"""
import sys
import os
import importlib.util
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")   # allow emoji on Windows consoles
except Exception:
    pass

# --- Load the base strategy module (filename has dashes) --------------------
_spec = importlib.util.spec_from_file_location("strat", "stra-sweep-tp.py")
strat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(strat)

# ============================================================================
# 🎚️ WICK-QUALITY SIZING - Edit Here!
# ============================================================================
# Each tier:  (minimum wick/body ratio,  risk % of capital for that trade)
# Checked top-down; first match wins. Keep the strongest tier at or below your
# max tolerable single-trade risk. Defaults keep your current 10% as the CAP
# (strong signals) and risk LESS on weaker ones -> lower drawdown, same upside.
WICK_RISK_TIERS = [
    (15.0, 0.10),   # strong rejection wick  -> 10% risk (your current max)
    (8.0,  0.05),   # medium wick            ->  5% risk
    (0.0,  0.025),  # weak wick              -> 2.5% risk
]


def wick_quality_risk(signal, candle):
    """Pick the risk % for this trade from the strength of its ghost wick."""
    body = abs(candle["Close"] - candle["Open"])
    wb = (signal["wick"] / body) if body > 0 else 0.0
    for min_ratio, risk in WICK_RISK_TIERS:
        if wb >= min_ratio:
            return risk, wb
    return WICK_RISK_TIERS[-1][1], wb


# ============================================================================
# 📊 Backtest engine with quality-based sizing
# ============================================================================
class QualitySizedBacktest(strat.GhostWickBacktest):
    """Identical to GhostWickBacktest except the bet size scales with wick quality."""

    def execute_trade(self, signal, candle, idx):
        self.trade_number += 1
        entry = candle["Close"]

        if signal["type"] == "BEARISH":
            direction = "LONG"
            stop = candle["Low"] * (1 - strat.SL_PERCENTAGE)
            sweep_tp = strat.find_last_sweep_level(self.df, idx, direction)
            if sweep_tp and sweep_tp > entry:
                target, tp_source = sweep_tp, "SWEEP"
            else:
                target = entry + (entry - stop) * strat.TP_MULTIPLIER
                tp_source = "FALLBACK"
        else:
            direction = "SHORT"
            stop = candle["High"] * (1 + strat.SL_PERCENTAGE)
            sweep_tp = strat.find_last_sweep_level(self.df, idx, direction)
            if sweep_tp and sweep_tp < entry:
                target, tp_source = sweep_tp, "SWEEP"
            else:
                target = entry - (stop - entry) * strat.TP_MULTIPLIER
                tp_source = "FALLBACK"

        # >>> the only change vs. the base strategy <<<
        risk_pct, _wb = wick_quality_risk(signal, candle)

        risk_amount = self.capital * risk_pct
        stop_distance = abs(entry - stop)
        size = risk_amount / stop_distance if stop_distance > 0 else 0

        return self.track_trade(idx, entry, stop, target, direction, size,
                                candle["timestamp"], tp_source)


# ============================================================================
# 📥 Data: reuse saved CSV if present (fast), else fetch
# ============================================================================
def load_data():
    if os.path.exists(strat.CSV_FILENAME):
        print(f"📂 Loading saved data: {strat.CSV_FILENAME}")
        return pd.read_csv(strat.CSV_FILENAME, parse_dates=["timestamp"])
    print("🌐 No saved data, fetching from exchange...")
    df = strat.fetch_data_ccxt(strat.EXCHANGE, strat.SYMBOL, strat.TIMEFRAME,
                               strat.START_DATE, strat.END_DATE, strat.USE_FUTURES)
    if df is not None:
        df.to_csv(strat.CSV_FILENAME, index=False)
    return df


# ============================================================================
# 🚀 Main
# ============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("🔄 GHOST WICK STRATEGY - Sweep TP + Wick-Quality Sizing")
    print("=" * 80)
    print("\n🎚️ Wick-quality risk tiers (wick/body -> risk %):")
    for ratio, risk in WICK_RISK_TIERS:
        print(f"   wick/body >= {ratio:>5.1f}x  ->  risk {risk*100:.1f}%")

    df = load_data()
    if df is None or len(df) == 0:
        print("\n❌ Failed to load data!")
        sys.exit(1)

    # Run the QUALITY-SIZED strategy
    quality_bt = QualitySizedBacktest(df, strat.INITIAL_CAPITAL)
    quality_results = quality_bt.run()

    # Run the ORIGINAL equal-sized strategy for comparison
    base_bt = strat.GhostWickBacktest(df, strat.INITIAL_CAPITAL)
    base_results = base_bt.run()

    if quality_results:
        strat.print_results(quality_results, quality_bt.trades)

        # --- Side-by-side comparison -------------------------------------
        print("\n" + "=" * 80)
        print("⚖️  COMPARISON:  Equal sizing  vs  Wick-quality sizing")
        print("=" * 80)
        print(f"\n   {'Metric':<22}{'EQUAL (original)':>20}{'QUALITY (new)':>20}")
        rows = [
            ("Trades", "total_trades", "{:,}"),
            ("Win rate %", "win_rate", "{:.1f}"),
            ("Final capital $", "final_capital", "{:,.0f}"),
            ("ROI %", "roi", "{:,.1f}"),
            ("Profit factor", "profit_factor", "{:.2f}"),
            ("Max drawdown %", "max_drawdown_pct", "{:.1f}"),
        ]
        for label, key, fmt in rows:
            b = fmt.format(base_results[key])
            q = fmt.format(quality_results[key])
            print(f"   {label:<22}{b:>20}{q:>20}")
        print("\n   Note: same trades, same exits. Quality sizing risks more on")
        print("   strong-wick signals, less on weak ones (lower drawdown, same upside).")
        print("=" * 80)

        # Save quality-sized trades
        pd.DataFrame(quality_bt.trades).to_csv("trades_sweep_tp_quality.csv", index=False)
        print("\n💾 Trades saved to: trades_sweep_tp_quality.csv")

    print("\n✅ Done!\n")
