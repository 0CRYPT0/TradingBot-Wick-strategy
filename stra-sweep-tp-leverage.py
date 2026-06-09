"""
Ghost Wick Strategy Backtester - Sweep TP Edition (Leverage Control)
TP targets the High/Low of the last sweep on 4H instead of a fixed multiplier.

This version lets YOU choose the leverage (or disable it for spot/no-leverage).
- Positions are capped so they never exceed what your balance + leverage allows.
- Liquidation is modeled, so high leverage is simulated realistically.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import ccxt

# ============================================================================
# 📋 PARAMETERS - Edit Here!
# ============================================================================

# Data Source Settings
EXCHANGE = 'binance'           # Exchange name
SYMBOL = 'BTC/USDT'            # Trading pair (format: BTC/USDT)
TIMEFRAME = '4h'               # Timeframe: 1m, 5m, 15m, 1h, 4h, 1d
START_DATE = '2025-01-01'      # YYYY-MM-DD
END_DATE = '2026-06-08'        # YYYY-MM-DD
USE_FUTURES = True             # True for futures, False for spot

# Strategy Parameters
GHOST_RATIO = 5.0              # Ghost wick must be > body * this ratio
MIN_WICK_PERCENTAGE = 0.003    # 0.3% of price (0.003 = 0.3%)
MIN_WICK_ABSOLUTE = 10         # Minimum $10
USE_COMBINED = False           # True = max(percentage, absolute) | False = absolute only

# --- Sweep TP Settings ---
SWEEP_LOOKBACK = 10
SWEEP_SCAN_LIMIT = 10
SWEEP_WICK_RATIO = 0.1         # BEST 0.5 there is also 0.1

# Fallback TP multiplier (used when no sweep level is found)
TP_MULTIPLIER = 6              # Fallback: TP = entry ± SL_distance * multiplier
SL_PERCENTAGE = 0.015          # Stop Loss = 1.5% beyond the signal candle wick

RISK_SHORT = 0.9               # Risk this fraction of balance per SHORT trade (0.1 = 10%)
RISK_LONG = 0.9                # Risk this fraction of balance per LONG  trade (0.1 = 10%)

INITIAL_CAPITAL = 100        # Starting capital

# Trading Fees
ENTRY_FEE = 0.001              # Entry fee = 0.1%
EXIT_FEE = 0.001               # Exit fee = 0.1%

# ============================================================================
# 💹 LEVERAGE SETTINGS  <-- THIS IS WHAT YOU CONTROL
# ============================================================================
# USE_LEVERAGE = False  -> true spot/no leverage. A position can never be
#                          worth more than your balance (max 1x).
# USE_LEVERAGE = True   -> allow leverage up to LEVERAGE. The risk-based size is
#                          calculated as before, but the position is CAPPED so it
#                          never exceeds balance * LEVERAGE.
#
# How sizing works:
#   1. size = risk_amount / stop_distance     (risk-based, as before)
#   2. if position (size * entry) > balance * max_leverage -> reduce size to fit
#   When a trade is capped, you risk LESS than RISK% on that trade (realistic).
USE_LEVERAGE = True            # False = no leverage (spot, max 1x)
LEVERAGE = 10                   # Max leverage when USE_LEVERAGE = True (e.g. 3, 5, 10, 20)

# Liquidation modeling (only relevant when leverage is high enough that you'd be
# wiped out before your stop is reached). Set MODEL_LIQUIDATION = False to ignore.
MODEL_LIQUIDATION = False
MAINTENANCE_MARGIN = 0.005     # 0.5% maintenance margin used in the liquidation calc

# ============================================================================
# ⏰ TIME AND DAY FILTERS
# ============================================================================

AVOID_HOURS = []
AVOID_DAYS = ['Friday', "Saturday"]

# ============================================================================
# 📈 TREND FILTER
# ============================================================================
USE_TREND_FILTER = True
TREND_MA_PERIOD = 200

# ============================================================================

SAVE_TO_CSV = True
CSV_FILENAME = 'binance_data.csv'

# ============================================================================
# 📥 Fetch Data from CCXT
# ============================================================================

def fetch_data_ccxt(exchange_name, symbol, timeframe, start_date, end_date, use_futures=True):
    """Fetch OHLCV data from exchange using CCXT"""
    print(f"\n📥 Fetching data from {exchange_name.upper()}...")
    print(f"   Symbol: {symbol}")
    print(f"   Timeframe: {timeframe}")
    print(f"   Type: {'Futures' if use_futures else 'Spot'}")
    print(f"   Date range: {start_date} to {end_date}")

    try:
        exchange_class = getattr(ccxt, exchange_name)
        exchange = exchange_class({'enableRateLimit': True})

        if use_futures:
            exchange.options['defaultType'] = 'future'

        start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
        end_ts = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
        timeframe_ms = exchange.parse_timeframe(timeframe) * 1000

        all_candles = []
        current_ts = start_ts

        print("\n   Downloading... ", end='')

        while current_ts < end_ts:
            try:
                candles = exchange.fetch_ohlcv(symbol, timeframe, since=current_ts, limit=1000)
                if not candles:
                    break
                all_candles.extend(candles)
                current_ts = candles[-1][0] + timeframe_ms
                progress = (current_ts - start_ts) / (end_ts - start_ts) * 100
                print(f"{progress:.0f}%... ", end='', flush=True)
                if candles[-1][0] >= end_ts:
                    break
            except Exception as e:
                print(f"\n⚠️ Error fetching batch: {e}")
                break

        print("Done!")

        if not all_candles:
            print("❌ No data received!")
            return None

        df = pd.DataFrame(all_candles, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.drop_duplicates(subset=['timestamp'])
        df = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]
        df = df.sort_values('timestamp').reset_index(drop=True)

        print(f"\n✅ Downloaded {len(df):,} candles")
        print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"   Price range: ${df['Low'].min():,.2f} - ${df['High'].max():,.2f}")

        return df

    except Exception as e:
        print(f"\n❌ Error: {e}")
        return None

# ============================================================================
# ⏰ Time Filter Functions
# ============================================================================

def is_time_allowed(timestamp):
    if timestamp.hour in AVOID_HOURS:
        return False
    if timestamp.strftime('%A') in AVOID_DAYS:
        return False
    return True

# ============================================================================
# 🎯 Sweep Detection
# ============================================================================

def find_last_sweep_level(df, idx, direction):
    """
    Find the high/low of the last 4H sweep before the current candle.
    Scans backward only -> no lookahead.
    """
    current_price = df.iloc[idx]['Close']
    scan_start = max(SWEEP_LOOKBACK, idx - SWEEP_SCAN_LIMIT)

    if direction == 'LONG':
        for j in range(idx - 1, scan_start - 1, -1):
            candle = df.iloc[j]
            prev_slice = df['High'].iloc[max(0, j - SWEEP_LOOKBACK):j]
            if len(prev_slice) == 0:
                continue
            prev_high = prev_slice.max()

            upper_wick = candle['High'] - max(candle['Open'], candle['Close'])
            body = abs(candle['Close'] - candle['Open'])

            is_sweep_high = (
                candle['High'] > prev_high
                and body > 0
                and upper_wick >= body * SWEEP_WICK_RATIO
            )

            if is_sweep_high and candle['High'] > current_price:
                return candle['High']

    else:  # SHORT
        for j in range(idx - 1, scan_start - 1, -1):
            candle = df.iloc[j]
            prev_slice = df['Low'].iloc[max(0, j - SWEEP_LOOKBACK):j]
            if len(prev_slice) == 0:
                continue
            prev_low = prev_slice.min()

            lower_wick = min(candle['Open'], candle['Close']) - candle['Low']
            body = abs(candle['Close'] - candle['Open'])

            is_sweep_low = (
                candle['Low'] < prev_low
                and body > 0
                and lower_wick >= body * SWEEP_WICK_RATIO
            )

            if is_sweep_low and candle['Low'] < current_price:
                return candle['Low']

    return None  # No sweep found → caller will use fallback TP

# ============================================================================
# 🤖 Strategy Logic
# ============================================================================

def detect_ghost_wick(candle):
    body = abs(candle['Close'] - candle['Open'])
    upper_wick = candle['High'] - max(candle['Open'], candle['Close'])
    lower_wick = min(candle['Open'], candle['Close']) - candle['Low']

    if body < 1:
        return None

    if upper_wick > body * GHOST_RATIO and candle['Close'] < candle['Open']:
        return {'type': 'BEARISH', 'wick': upper_wick}

    if lower_wick > body * GHOST_RATIO and candle['Close'] > candle['Open']:
        return {'type': 'BULLISH', 'wick': lower_wick}

    return None

def check_signal(candle):
    ghost = detect_ghost_wick(candle)
    if not ghost:
        return None

    if USE_COMBINED:
        min_wick = max(candle['Close'] * MIN_WICK_PERCENTAGE, MIN_WICK_ABSOLUTE)
    else:
        min_wick = MIN_WICK_ABSOLUTE

    if ghost['wick'] > min_wick:
        return ghost

    return None

# ============================================================================
# 📊 Backtest Engine
# ============================================================================

class GhostWickBacktest:
    def __init__(self, df, initial_capital):
        self.df = df.copy()
        # Trend MA from past/current closes only (no future leakage).
        self.df['trend_ma'] = self.df['Close'].rolling(TREND_MA_PERIOD).mean()
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.trades = []
        self.trade_number = 0

    def run(self):
        print("\n🤖 Running backtest...")

        in_trade = False
        last_trade_idx = 0

        for i in range(20, len(self.df) - 50):
            if in_trade and i - last_trade_idx < 48:
                continue

            in_trade = False
            candle = self.df.iloc[i]

            if not is_time_allowed(candle['timestamp']):
                continue

            # Stop trading if the account is blown (can't size a new position).
            if self.capital <= 0:
                print("\n💀 Account wiped out — stopping backtest.")
                break

            signal = check_signal(candle)

            # Trend filter: skip counter-trend shorts (BULLISH ghost -> SHORT)
            # when price is above the trend MA.
            if signal and USE_TREND_FILTER and signal['type'] == 'BULLISH':
                trend_ma = candle['trend_ma']
                if pd.notna(trend_ma) and candle['Close'] > trend_ma:
                    continue

            if signal:
                trade = self.execute_trade(signal, candle, i)
                if trade:
                    self.trades.append(trade)
                    self.capital += trade['pnl']
                    in_trade = True
                    last_trade_idx = i

        print(f"\n✅ Completed {len(self.trades)} trades")
        return self.analyze_results()

    def execute_trade(self, signal, candle, idx):
        self.trade_number += 1
        entry = candle['Close']

        # Reverse direction (Ghost Bearish → LONG, Ghost Bullish → SHORT)
        if signal['type'] == 'BEARISH':
            direction = 'LONG'
            stop = candle['Low'] * (1 - SL_PERCENTAGE)
            sweep_tp = find_last_sweep_level(self.df, idx, direction)
            if sweep_tp and sweep_tp > entry:
                target = sweep_tp
                tp_source = 'SWEEP'
            else:
                target = entry + (entry - stop) * TP_MULTIPLIER
                tp_source = 'FALLBACK'
            risk_pct = RISK_LONG
        else:
            direction = 'SHORT'
            stop = candle['High'] * (1 + SL_PERCENTAGE)
            sweep_tp = find_last_sweep_level(self.df, idx, direction)
            if sweep_tp and sweep_tp < entry:
                target = sweep_tp
                tp_source = 'SWEEP'
            else:
                target = entry - (stop - entry) * TP_MULTIPLIER
                tp_source = 'FALLBACK'
            risk_pct = RISK_SHORT

        # --- Risk-based sizing ---
        risk_amount = self.capital * risk_pct
        stop_distance = abs(entry - stop)
        size = risk_amount / stop_distance if stop_distance > 0 else 0

        # --- Leverage cap: never let the position exceed balance * max_leverage ---
        max_leverage = LEVERAGE if USE_LEVERAGE else 1.0
        max_notional = self.capital * max_leverage
        notional = size * entry
        capped = False
        if notional > max_notional:
            size = max_notional / entry
            notional = max_notional
            capped = True

        used_leverage = notional / self.capital if self.capital > 0 else 0

        # --- Liquidation price (only when leverage actually creates that risk) ---
        liq_price = None
        if MODEL_LIQUIDATION and USE_LEVERAGE and max_leverage > 1:
            liq_move = (1.0 / max_leverage) - MAINTENANCE_MARGIN  # fraction of price
            if liq_move > 0:
                if direction == 'LONG':
                    liq_price = entry * (1 - liq_move)
                else:
                    liq_price = entry * (1 + liq_move)

        return self.track_trade(idx, entry, stop, target, direction, size,
                                candle['timestamp'], tp_source, used_leverage,
                                capped, liq_price)

    def _build_trade(self, number, entry_time, exit_time, direction, entry, exit_price,
                     target, tp_source, pnl, result, used_leverage, capped):
        return {
            'number': number,
            'entry_time': entry_time,
            'exit_time': exit_time,
            'direction': direction,
            'entry': entry,
            'exit': exit_price,
            'target': target,
            'tp_source': tp_source,
            'leverage': used_leverage,
            'capped': capped,
            'pnl': pnl,
            'result': result,
        }

    def _pnl(self, direction, entry, exit_price, size):
        gross = (exit_price - entry) * size if direction == 'LONG' else (entry - exit_price) * size
        fees = entry * size * ENTRY_FEE + exit_price * size * EXIT_FEE
        return gross - fees

    def track_trade(self, entry_idx, entry, stop, target, direction, size, entry_time,
                    tp_source, used_leverage, capped, liq_price):
        for i in range(entry_idx + 1, min(entry_idx + 48, len(self.df))):
            candle = self.df.iloc[i]

            if direction == 'LONG':
                # Liquidation triggers first only if it sits above the stop
                # (i.e. price reaches it before the stop on the way down).
                if liq_price is not None and liq_price > stop and candle['Low'] <= liq_price:
                    pnl = self._pnl(direction, entry, liq_price, size)
                    return self._build_trade(self.trade_number, entry_time, candle['timestamp'],
                                             direction, entry, liq_price, target, tp_source,
                                             pnl, 'LIQUIDATED', used_leverage, capped)
                if candle['Low'] <= stop:
                    pnl = self._pnl(direction, entry, stop, size)
                    return self._build_trade(self.trade_number, entry_time, candle['timestamp'],
                                             direction, entry, stop, target, tp_source,
                                             pnl, 'LOSS', used_leverage, capped)
                if candle['High'] >= target:
                    pnl = self._pnl(direction, entry, target, size)
                    return self._build_trade(self.trade_number, entry_time, candle['timestamp'],
                                             direction, entry, target, target, tp_source,
                                             pnl, 'WIN', used_leverage, capped)
            else:  # SHORT
                if liq_price is not None and liq_price < stop and candle['High'] >= liq_price:
                    pnl = self._pnl(direction, entry, liq_price, size)
                    return self._build_trade(self.trade_number, entry_time, candle['timestamp'],
                                             direction, entry, liq_price, target, tp_source,
                                             pnl, 'LIQUIDATED', used_leverage, capped)
                if candle['High'] >= stop:
                    pnl = self._pnl(direction, entry, stop, size)
                    return self._build_trade(self.trade_number, entry_time, candle['timestamp'],
                                             direction, entry, stop, target, tp_source,
                                             pnl, 'LOSS', used_leverage, capped)
                if candle['Low'] <= target:
                    pnl = self._pnl(direction, entry, target, size)
                    return self._build_trade(self.trade_number, entry_time, candle['timestamp'],
                                             direction, entry, target, target, tp_source,
                                             pnl, 'WIN', used_leverage, capped)

        # Timeout - close at market
        exit_idx = min(entry_idx + 47, len(self.df) - 1)
        exit_price = self.df.iloc[exit_idx]['Close']
        pnl = self._pnl(direction, entry, exit_price, size)
        return self._build_trade(self.trade_number, entry_time, self.df.iloc[exit_idx]['timestamp'],
                                 direction, entry, exit_price, target, tp_source,
                                 pnl, 'TIMEOUT', used_leverage, capped)

    def analyze_results(self):
        if not self.trades:
            print("\n⚠️ No trades found!")
            return None

        wins = [t for t in self.trades if t['result'] == 'WIN']
        losses = [t for t in self.trades if t['result'] == 'LOSS']
        liquidations = [t for t in self.trades if t['result'] == 'LIQUIDATED']
        sweep_trades = [t for t in self.trades if t['tp_source'] == 'SWEEP']
        capped_trades = [t for t in self.trades if t['capped']]

        total_pnl = sum(t['pnl'] for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100

        total_wins_pnl = sum(t['pnl'] for t in wins) if wins else 0
        total_losses_pnl = abs(sum(t['pnl'] for t in losses + liquidations)) if (losses or liquidations) else 1
        profit_factor = total_wins_pnl / total_losses_pnl if total_losses_pnl > 0 else 0

        roi = (self.capital - self.initial_capital) / self.initial_capital * 100

        equity = [self.initial_capital]
        for trade in self.trades:
            equity.append(equity[-1] + trade['pnl'])

        peak = equity[0]
        max_dd = 0
        max_dd_pct = 0
        for value in equity:
            if value > peak:
                peak = value
            dd = (peak - value) / peak * 100 if peak > 0 else 0
            if dd > max_dd_pct:
                max_dd_pct = dd
                max_dd = peak - value

        return {
            'total_trades': len(self.trades),
            'wins': len(wins),
            'losses': len(losses),
            'liquidations': len(liquidations),
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'profit_factor': profit_factor,
            'initial_capital': self.initial_capital,
            'final_capital': self.capital,
            'roi': roi,
            'avg_win': np.mean([t['pnl'] for t in wins]) if wins else 0,
            'avg_loss': np.mean([t['pnl'] for t in losses]) if losses else 0,
            'max_drawdown': max_dd,
            'max_drawdown_pct': max_dd_pct,
            'sweep_tp_trades': len(sweep_trades),
            'fallback_tp_trades': len(self.trades) - len(sweep_trades),
            'capped_trades': len(capped_trades),
            'avg_leverage': np.mean([t['leverage'] for t in self.trades]),
            'max_leverage_used': max(t['leverage'] for t in self.trades),
        }

# ============================================================================
# 📊 Print Results
# ============================================================================

def print_results(results, trades):
    print("\n" + "="*80)
    print("📊 BACKTEST RESULTS - Sweep TP Edition (Leverage Control)")
    print("="*80)

    print(f"\n💰 Capital:")
    print(f"   Initial:  ${results['initial_capital']:>15,.2f}")
    print(f"   Final:    ${results['final_capital']:>15,.2f}")
    print(f"   PnL:      ${results['total_pnl']:>15,.2f}")
    print(f"   ROI:      {results['roi']:>15.2f}%")

    print(f"\n📈 Trades:")
    print(f"   Total:    {results['total_trades']:>15,}")
    print(f"   Wins:     {results['wins']:>15,} ({results['win_rate']:.1f}%)")
    print(f"   Losses:   {results['losses']:>15,}")
    print(f"   Liquidated:{results['liquidations']:>14,}")

    print(f"\n💹 Leverage:")
    print(f"   Setting:     {'OFF (spot, 1x)' if not USE_LEVERAGE else f'{LEVERAGE}x max'}")
    print(f"   Avg used:    {results['avg_leverage']:>10.2f}x")
    print(f"   Max used:    {results['max_leverage_used']:>10.2f}x")
    print(f"   Capped:      {results['capped_trades']:>10,} trades (hit the leverage limit)")

    print(f"\n🎯 TP Source:")
    print(f"   Sweep TP:    {results['sweep_tp_trades']:>12,} trades")
    print(f"   Fallback TP: {results['fallback_tp_trades']:>12,} trades")

    print(f"\n📊 Performance:")
    print(f"   Avg Win:  ${results['avg_win']:>15,.2f}")
    print(f"   Avg Loss: ${results['avg_loss']:>15,.2f}")
    print(f"   PF:       {results['profit_factor']:>16.2f}x")

    print(f"\n📉 Risk:")
    print(f"   Max DD:   ${results['max_drawdown']:>15,.2f} ({results['max_drawdown_pct']:.2f}%)")

    print(f"\n📋 Last 10 Trades:")
    print("-"*100)
    for trade in trades[-10:]:
        emoji = ("✅" if trade['result'] == 'WIN'
                 else "❌" if trade['result'] == 'LOSS'
                 else "💀" if trade['result'] == 'LIQUIDATED'
                 else "⏱️")
        src = "🎯" if trade['tp_source'] == 'SWEEP' else "📐"
        print(f"{emoji} #{trade['number']:>4} {trade['direction']:>5} {src} {trade['leverage']:>4.1f}x | "
              f"{trade['entry_time'].strftime('%Y-%m-%d')} | "
              f"${trade['entry']:>10,.2f} → TP ${trade['target']:>10,.2f} | "
              f"PnL: ${trade['pnl']:>+10,.2f}")

    print("="*80)

# ============================================================================
# 🚀 Main Execution
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🔄 GHOST WICK STRATEGY - Sweep TP Edition (Leverage Control)")
    print("="*80)

    print(f"\n📋 Parameters:")
    print(f"   Exchange:         {EXCHANGE.upper()}")
    print(f"   Symbol:           {SYMBOL}")
    print(f"   Timeframe:        {TIMEFRAME}")
    print(f"   Type:             {'Futures' if USE_FUTURES else 'Spot'}")
    print(f"   Date Range:       {START_DATE} to {END_DATE}")
    print(f"   Ghost Ratio:      {GHOST_RATIO}x")
    print(f"   Min Wick:         {MIN_WICK_PERCENTAGE*100}% or ${MIN_WICK_ABSOLUTE} (Combined: {USE_COMBINED})")
    print(f"   SL:               {SL_PERCENTAGE*100}%")
    print(f"   Sweep Lookback:   {SWEEP_LOOKBACK} candles")
    print(f"   Sweep Scan Limit: {SWEEP_SCAN_LIMIT} candles")
    print(f"   Sweep Wick Ratio: {SWEEP_WICK_RATIO}x body")
    print(f"   Fallback TP:      {TP_MULTIPLIER}x SL")
    print(f"   Risk SHORT:       {RISK_SHORT*100}%")
    print(f"   Risk LONG:        {RISK_LONG*100}%")
    print(f"   Initial Capital:  ${INITIAL_CAPITAL:,.0f}")
    print(f"   Entry Fee:        {ENTRY_FEE*100}%")
    print(f"   Exit Fee:         {EXIT_FEE*100}%")

    print(f"\n💹 Leverage:")
    if USE_LEVERAGE:
        print(f"   Leverage:         ON, up to {LEVERAGE}x")
        print(f"   Liquidation:      {'modeled' if MODEL_LIQUIDATION else 'ignored'} "
              f"(maint margin {MAINTENANCE_MARGIN*100}%)")
    else:
        print(f"   Leverage:         OFF (spot, positions capped at 1x balance)")

    print(f"\n⏰ Time Filters:")
    print(f"   Avoid Hours:      {AVOID_HOURS}")
    print(f"   Avoid Days:       {AVOID_DAYS}")
    print(f"   Trend Filter:     {'ON' if USE_TREND_FILTER else 'OFF'} (skip SHORT > MA{TREND_MA_PERIOD})")

    df = fetch_data_ccxt(EXCHANGE, SYMBOL, TIMEFRAME, START_DATE, END_DATE, USE_FUTURES)

    if df is None or len(df) == 0:
        print("\n❌ Failed to fetch data!")
        exit()

    if SAVE_TO_CSV:
        df.to_csv(CSV_FILENAME, index=False)
        print(f"\n💾 Data saved to: {CSV_FILENAME}")

    backtest = GhostWickBacktest(df, INITIAL_CAPITAL)
    results = backtest.run()

    if results:
        print_results(results, backtest.trades)

        trades_df = pd.DataFrame(backtest.trades)
        filename = "trades_sweep_tp_leverage.csv"
        trades_df.to_csv(filename, index=False)
        print(f"\n💾 Trades saved to: {filename}")

    print("\n✅ Done!\n")
