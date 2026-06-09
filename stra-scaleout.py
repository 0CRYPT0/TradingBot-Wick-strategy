"""
Ghost Wick Strategy - Scale-Out Edition
=======================================
Evolution of stra-sweep-tp.py, grounded in the full backtest study:

  * ENTRY  : ghost-wick reversal (unchanged core).
  * FILTER : MA200 trend filter on SHORTS only (don't short into an uptrend).
  * STOP   : candle-wick anchored +/- SL_PERCENTAGE (signal-invalidation stop).
  * EXIT   : SCALE-OUT. Take PARTIAL_FRAC off at the nearest sweep level
             (the high-win-rate "smoother"), let the REMAINDER ride to the 6R
             fallback (the "engine"), with the remainder's stop moved to
             breakeven once the partial is banked.
             Trades with no qualifying sweep target the 6R fallback in full.

Why: the study showed the sweep TPs are high-win-rate smoothers and the 6R
fallback is the profit engine. The old design forced an either/or per trade;
scaling out captures BOTH on every trade -> higher win rate and profit factor.

No-lookahead discipline: within a candle the stop is checked BEFORE targets,
and the breakeven stop on the remainder only arms on the candle AFTER the
partial fills (never the same bar).
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import ccxt

# ============================================================================
# 📋 PARAMETERS
# ============================================================================

EXCHANGE = 'binance'
SYMBOL = 'BTC/USDT'
TIMEFRAME = '4h'
START_DATE = '2023-01-01'
END_DATE = '2026-06-03'
USE_FUTURES = True

# --- reproducibility: reuse cached data instead of re-fetching every run ---
LOAD_FROM_CSV = True
CSV_FILENAME = 'binance_data.csv'
SAVE_TO_CSV = True

# Strategy core
GHOST_RATIO = 5.0
MIN_WICK_PERCENTAGE = 0.003
MIN_WICK_ABSOLUTE = 10
USE_COMBINED = False

# Sweep detection (partial target)
SWEEP_LOOKBACK = 10
SWEEP_SCAN_LIMIT = 10
SWEEP_WICK_RATIO = 0.1

# Exits
TP_MULTIPLIER = 6            # fallback / runner target = entry +/- SL_dist * this
SL_PERCENTAGE = 0.015        # candle-anchored stop buffer
PARTIAL_FRAC = 0.30          # fraction banked at the sweep level (0..1)
BE_OFFSET_R = 0.05           # remainder stop parked this many R above entry

# Risk
RISK_SHORT = 0.04
RISK_LONG = 0.04
INITIAL_CAPITAL = 10000

# Trend filter (shorts only)
USE_TREND_FILTER = True
TREND_MA_PERIOD = 200

# Fees
ENTRY_FEE = 0.001
EXIT_FEE = 0.001

# Time filters
AVOID_HOURS = []
AVOID_DAYS = ['Friday', "Saturday"]

# ============================================================================
# 📥 Data
# ============================================================================

def fetch_data_ccxt(exchange_name, symbol, timeframe, start_date, end_date, use_futures=True):
    print(f"\n📥 Fetching {symbol} {timeframe} from {exchange_name.upper()}...")
    exchange_class = getattr(ccxt, exchange_name)
    exchange = exchange_class({'enableRateLimit': True})
    if use_futures:
        exchange.options['defaultType'] = 'future'
    start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
    end_ts = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    all_candles, current_ts = [], start_ts
    print("   Downloading... ", end='')
    while current_ts < end_ts:
        try:
            candles = exchange.fetch_ohlcv(symbol, timeframe, since=current_ts, limit=1000)
            if not candles:
                break
            all_candles.extend(candles)
            current_ts = candles[-1][0] + tf_ms
            print(f"{(current_ts-start_ts)/(end_ts-start_ts)*100:.0f}%... ", end='', flush=True)
            if candles[-1][0] >= end_ts:
                break
        except Exception as e:
            print(f"\n⚠️ {e}")
            break
    print("Done!")
    if not all_candles:
        return None
    df = pd.DataFrame(all_candles, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates(subset=['timestamp'])
    df = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]
    return df.sort_values('timestamp').reset_index(drop=True)


def load_data():
    """Reuse cached CSV when allowed; otherwise fetch and (optionally) cache."""
    if LOAD_FROM_CSV and os.path.exists(CSV_FILENAME):
        df = pd.read_csv(CSV_FILENAME, parse_dates=['timestamp'])
        print(f"📂 Loaded {len(df):,} cached candles from {CSV_FILENAME}")
        return df
    df = fetch_data_ccxt(EXCHANGE, SYMBOL, TIMEFRAME, START_DATE, END_DATE, USE_FUTURES)
    if df is not None and SAVE_TO_CSV:
        df.to_csv(CSV_FILENAME, index=False)
        print(f"💾 Saved {CSV_FILENAME}")
    return df

# ============================================================================
# 🎯 Signal + sweep detection
# ============================================================================

def is_time_allowed(ts):
    return ts.hour not in AVOID_HOURS and ts.strftime('%A') not in AVOID_DAYS


def detect_ghost_wick(candle):
    body = abs(candle['Close'] - candle['Open'])
    upper = candle['High'] - max(candle['Open'], candle['Close'])
    lower = min(candle['Open'], candle['Close']) - candle['Low']
    if body < 1:
        return None
    if upper > body * GHOST_RATIO and candle['Close'] < candle['Open']:
        return {'type': 'BEARISH', 'wick': upper}
    if lower > body * GHOST_RATIO and candle['Close'] > candle['Open']:
        return {'type': 'BULLISH', 'wick': lower}
    return None


def check_signal(candle):
    ghost = detect_ghost_wick(candle)
    if not ghost:
        return None
    min_wick = max(candle['Close'] * MIN_WICK_PERCENTAGE, MIN_WICK_ABSOLUTE) if USE_COMBINED else MIN_WICK_ABSOLUTE
    return ghost if ghost['wick'] > min_wick else None


def find_last_sweep_level(df, idx, direction):
    current_price = df.iloc[idx]['Close']
    scan_start = max(SWEEP_LOOKBACK, idx - SWEEP_SCAN_LIMIT)
    rng = range(idx - 1, scan_start - 1, -1)
    for j in rng:
        candle = df.iloc[j]
        body = abs(candle['Close'] - candle['Open'])
        if body <= 0:
            continue
        if direction == 'LONG':
            prev = df['High'].iloc[max(0, j - SWEEP_LOOKBACK):j]
            if len(prev) == 0:
                continue
            upper = candle['High'] - max(candle['Open'], candle['Close'])
            if candle['High'] > prev.max() and upper >= body * SWEEP_WICK_RATIO and candle['High'] > current_price:
                return candle['High']
        else:
            prev = df['Low'].iloc[max(0, j - SWEEP_LOOKBACK):j]
            if len(prev) == 0:
                continue
            lower = min(candle['Open'], candle['Close']) - candle['Low']
            if candle['Low'] < prev.min() and lower >= body * SWEEP_WICK_RATIO and candle['Low'] < current_price:
                return candle['Low']
    return None

# ============================================================================
# 📊 Backtest engine (scale-out)
# ============================================================================

class ScaleOutBacktest:
    def __init__(self, df, initial_capital):
        self.df = df.reset_index(drop=True).copy()
        self.df['trend_ma'] = self.df['Close'].rolling(TREND_MA_PERIOD).mean()
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.trades = []
        self.trade_number = 0

    def run(self):
        in_trade, last = False, 0
        for i in range(20, len(self.df) - 50):
            if in_trade and i - last < 48:
                continue
            in_trade = False
            candle = self.df.iloc[i]
            if not is_time_allowed(candle['timestamp']):
                continue
            signal = check_signal(candle)
            if not signal:
                continue
            # Trend filter: skip counter-trend shorts (BULLISH ghost -> SHORT).
            if USE_TREND_FILTER and signal['type'] == 'BULLISH':
                ma = candle['trend_ma']
                if pd.notna(ma) and candle['Close'] > ma:
                    continue
            trade = self.execute_trade(signal, candle, i)
            if trade:
                self.trades.append(trade)
                self.capital += trade['pnl']
                in_trade, last = True, i
        return self.analyze_results()

    def execute_trade(self, signal, candle, idx):
        self.trade_number += 1
        entry = candle['Close']
        long = signal['type'] == 'BEARISH'
        if long:
            direction, stop, risk_pct = 'LONG', candle['Low'] * (1 - SL_PERCENTAGE), RISK_LONG
        else:
            direction, stop, risk_pct = 'SHORT', candle['High'] * (1 + SL_PERCENTAGE), RISK_SHORT
        risk = abs(entry - stop)
        if risk <= 0:
            return None
        fallback = entry + risk * TP_MULTIPLIER if long else entry - risk * TP_MULTIPLIER
        sweep = find_last_sweep_level(self.df, idx, direction)
        has_sweep = bool(sweep) and ((long and entry < sweep < fallback) or
                                     (not long and fallback < sweep < entry))
        size = (self.capital * risk_pct) / risk
        return self.track_trade(idx, entry, stop, fallback, sweep if has_sweep else None,
                                direction, size, candle['timestamp'])

    def track_trade(self, entry_idx, entry, stop, fallback, sweep, direction, size, entry_time):
        long = direction == 'LONG'
        risk = abs(entry - stop)
        be_stop = entry + (risk * BE_OFFSET_R if long else -risk * BE_OFFSET_R)
        realized, rem, tp1_hit = 0.0, size, False
        partial_time, exit_time = None, None

        for i in range(entry_idx + 1, min(entry_idx + 48, len(self.df))):
            c = self.df.iloc[i]
            active_stop = be_stop if tp1_hit else stop
            hit_stop = (c['Low'] <= active_stop) if long else (c['High'] >= active_stop)
            if hit_stop:                                   # stop checked first
                realized += ((active_stop - entry) if long else (entry - active_stop)) * rem
                realized -= active_stop * rem * EXIT_FEE
                rem, exit_time = 0, c['timestamp']
                break
            if (not tp1_hit) and sweep is not None:        # partial at sweep
                hit1 = (c['High'] >= sweep) if long else (c['Low'] <= sweep)
                if hit1:
                    part = size * PARTIAL_FRAC
                    realized += ((sweep - entry) if long else (entry - sweep)) * part
                    realized -= sweep * part * EXIT_FEE
                    rem, tp1_hit, partial_time = size - part, True, c['timestamp']
                    continue                               # BE arms next candle
            hit_run = (c['High'] >= fallback) if long else (c['Low'] <= fallback)
            if (tp1_hit or sweep is None) and hit_run:     # remainder to 6R
                realized += ((fallback - entry) if long else (entry - fallback)) * rem
                realized -= fallback * rem * EXIT_FEE
                rem, exit_time = 0, c['timestamp']
                break

        if rem > 0:                                        # timeout at market
            ei = min(entry_idx + 47, len(self.df) - 1)
            px = self.df.iloc[ei]['Close']
            realized += ((px - entry) if long else (entry - px)) * rem
            realized -= px * rem * EXIT_FEE
            exit_time = self.df.iloc[ei]['timestamp']

        realized -= entry * size * ENTRY_FEE               # one entry fee on full size
        result = 'WIN' if realized > 0 else 'LOSS'
        return {
            'number': self.trade_number, 'entry_time': entry_time,
            'exit_time': exit_time or partial_time, 'direction': direction,
            'entry': entry, 'stop': stop, 'sweep': sweep, 'fallback': fallback,
            'scaled': sweep is not None, 'pnl': realized, 'result': result,
        }

    def analyze_results(self):
        if not self.trades:
            print("⚠️ No trades")
            return None
        d = pd.DataFrame(self.trades)
        wins = d[d.result == 'WIN']; losses = d[d.result == 'LOSS']
        eq = self.initial_capital + d.pnl.cumsum()
        peak = eq.cummax(); dd = ((peak - eq) / peak * 100)
        pf = wins.pnl.sum() / abs(losses.pnl.sum()) if len(losses) else float('inf')
        return {
            'total_trades': len(d), 'wins': len(wins), 'win_rate': len(wins) / len(d) * 100,
            'total_pnl': d.pnl.sum(), 'profit_factor': pf,
            'final_capital': self.capital, 'roi': (self.capital / self.initial_capital - 1) * 100,
            'avg_win': wins.pnl.mean() if len(wins) else 0,
            'avg_loss': losses.pnl.mean() if len(losses) else 0,
            'max_drawdown_pct': dd.max(),
            'scaled_trades': int(d.scaled.sum()),
        }

# ============================================================================
# 📊 Output
# ============================================================================

def print_results(r):
    print("\n" + "=" * 70)
    print("📊 SCALE-OUT RESULTS")
    print("=" * 70)
    print(f"  Final ${r['final_capital']:,.0f}   ROI {r['roi']:,.1f}%   PnL ${r['total_pnl']:,.0f}")
    print(f"  Trades {r['total_trades']}  (scaled {r['scaled_trades']})   Win% {r['win_rate']:.1f}")
    print(f"  Profit Factor {r['profit_factor']:.2f}   Max DD {r['max_drawdown_pct']:.1f}%")
    print(f"  Avg win ${r['avg_win']:,.0f}   Avg loss ${r['avg_loss']:,.0f}")
    print("=" * 70)


if __name__ == "__main__":
    print("=" * 70)
    print("🔄 GHOST WICK - SCALE-OUT EDITION")
    print(f"   {SYMBOL} {TIMEFRAME} | partial {PARTIAL_FRAC:.0%} @ sweep, "
          f"remainder -> {TP_MULTIPLIER}R | trend filter {'ON' if USE_TREND_FILTER else 'OFF'}")
    print("=" * 70)
    df = load_data()
    if df is None or len(df) == 0:
        print("❌ No data"); raise SystemExit
    bt = ScaleOutBacktest(df, INITIAL_CAPITAL)
    results = bt.run()
    if results:
        print_results(results)
        pd.DataFrame(bt.trades).to_csv("trades_scaleout.csv", index=False)
        print("💾 trades_scaleout.csv")
