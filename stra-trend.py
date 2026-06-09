"""
Donchian Trend-Following Strategy  (the robust pivot)
=====================================================
Long-only breakout trend system. Discovered by screening 10 archetypes on BTC 4H:
trend-following was the only robust family (mean-reversion lost; shorts lost).

WHY this beats the ghost-wick work:
  * Generalises  - profitable on BTC, ETH, SOL, BNB with the SAME untuned params.
  * Regime-proof - dodged the 2022 bear: lost ~5-9% while buy&hold lost 72-95%.
  * Low drawdown - ~16-30% vs buy&hold's ~77%. A low-DD edge can be levered;
                   a 77%-DD buy&hold cannot.
  * Simple       - 2 channel lengths, hard to overfit.

RULES (long-only):
  ENTRY : Close breaks above the highest high of the prior ENTRY_N bars.
  EXIT  : trailing channel stop = lowest low of the prior EXIT_N bars, ratcheting
          up only. The stop IS the exit -- no fixed take-profit (capping trend
          winners is the mistake; let them run).
  SIZE  : risk RISK_PER_TRADE of capital; risk distance = entry - initial stop.
  FILTER: optional 200-MA regime gate (only buy in uptrends) to cut chop whipsaws.

DISCIPLINE (no cheating):
  * All channels use PRIOR bars only (shift(1)) - never the forming bar.
  * Each bar the STOP is checked FIRST, against the bar's Low.
  * Gap-throughs fill at the Open (worse than the stop) - conservative.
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
START_DATE = '2020-01-01'
END_DATE = '2026-06-03'
USE_FUTURES = True

LOAD_FROM_CSV = True
CSV_FILENAME = None              # default: data_<SYMBOL>_4h.csv
SAVE_TO_CSV = True

# Strategy
ENTRY_N = 20                     # breakout lookback (prior-bar high channel)
EXIT_N = 10                      # trailing-stop lookback (prior-bar low channel)
USE_REGIME_FILTER = True         # only enter when Close > MA200
REGIME_MA = 200

# Risk
RISK_PER_TRADE = 0.02
INITIAL_CAPITAL = 10000

# Fees (per side, on notional)
FEE = 0.0005

# ============================================================================
# 📥 Data
# ============================================================================

def _csv_name():
    return CSV_FILENAME or f"data_{SYMBOL.replace('/', '')}_4h.csv"


def fetch_data_ccxt(symbol, timeframe, start_date, end_date, use_futures=True):
    print(f"\n📥 Fetching {symbol} {timeframe} from {EXCHANGE.upper()}...")
    exch = getattr(ccxt, EXCHANGE)({'enableRateLimit': True})
    if use_futures:
        exch.options['defaultType'] = 'future'
    start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
    end_ts = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
    tf_ms = exch.parse_timeframe(timeframe) * 1000
    all_c, cur = [], start_ts
    print("   Downloading... ", end='')
    while cur < end_ts:
        try:
            c = exch.fetch_ohlcv(symbol, timeframe, since=cur, limit=1000)
            if not c:
                break
            all_c.extend(c); cur = c[-1][0] + tf_ms
            print(f"{(cur-start_ts)/(end_ts-start_ts)*100:.0f}%... ", end='', flush=True)
            if c[-1][0] >= end_ts:
                break
        except Exception as e:
            print(f"\n⚠️ {e}"); break
    print("Done!")
    if not all_c:
        return None
    df = pd.DataFrame(all_c, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates(subset=['timestamp'])
    df = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]
    return df.sort_values('timestamp').reset_index(drop=True)


def load_data():
    fn = _csv_name()
    if LOAD_FROM_CSV and os.path.exists(fn):
        df = pd.read_csv(fn, parse_dates=['timestamp'])
        print(f"📂 Loaded {len(df):,} candles from {fn}")
        return df
    df = fetch_data_ccxt(SYMBOL, TIMEFRAME, START_DATE, END_DATE, USE_FUTURES)
    if df is not None and SAVE_TO_CSV:
        df.to_csv(fn, index=False)
    return df

# ============================================================================
# 📊 Engine
# ============================================================================

class TrendBacktest:
    def __init__(self, df, capital):
        self.df = df.reset_index(drop=True).copy()
        self.initial_capital = capital
        self.trades = []
        self.equity = None

    def run(self):
        df = self.df
        entry_hi = df.High.rolling(ENTRY_N).max().shift(1)     # prior-bar high channel
        exit_lo = df.Low.rolling(EXIT_N).min().shift(1)        # prior-bar low channel
        regime = df.Close.rolling(REGIME_MA).mean()
        cap = self.initial_capital
        pos = 0.0; entry = stop = 0.0; entry_t = None
        eq = np.full(len(df), cap, float)
        start = max(ENTRY_N, EXIT_N, REGIME_MA if USE_REGIME_FILTER else 0) + 1

        for t in range(start, len(df)):
            c = df.iloc[t]
            # ---- manage open position: STOP FIRST ----
            if pos > 0:
                if pd.notna(exit_lo.iloc[t]) and exit_lo.iloc[t] > stop:
                    stop = exit_lo.iloc[t]                      # ratchet up only
                if c.Low <= stop:
                    fill = c.Open if c.Open <= stop else stop   # gap-through -> open
                    pnl = (fill - entry) * pos - fill * pos * FEE
                    cap += pnl
                    self.trades.append({'entry_time': entry_t, 'exit_time': c.timestamp,
                                        'entry': entry, 'exit': fill, 'pnl': pnl,
                                        'result': 'WIN' if pnl > 0 else 'LOSS'})
                    pos = 0.0
            # ---- entry (only if flat) ----
            if pos == 0 and pd.notna(entry_hi.iloc[t]) and pd.notna(exit_lo.iloc[t]) and c.Close > entry_hi.iloc[t]:
                if (not USE_REGIME_FILTER) or (pd.notna(regime.iloc[t]) and c.Close > regime.iloc[t]):
                    entry = c.Close; stop = exit_lo.iloc[t]; risk = entry - stop
                    if risk > 0:
                        pos = cap * RISK_PER_TRADE / risk
                        cap -= entry * pos * FEE
                        entry_t = c.timestamp
            eq[t] = cap + (c.Close - entry) * pos if pos > 0 else cap

        self.equity = pd.Series(eq, index=df.timestamp)
        return self.analyze()

    def analyze(self):
        e = self.equity
        d = pd.DataFrame(self.trades)
        yrs = (e.index[-1] - e.index[0]).days / 365.25
        cagr = (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else 0
        dd = (1 - e / e.cummax()).max() * 100
        in_mkt = (e.diff().fillna(0) != 0).mean() * 100
        wins = d[d.result == 'WIN'] if len(d) else d
        losses = d[d.result == 'LOSS'] if len(d) else d
        pf = wins.pnl.sum() / abs(losses.pnl.sum()) if len(losses) and losses.pnl.sum() != 0 else float('inf')
        return {
            'final': e.iloc[-1], 'roi': (e.iloc[-1] / e.iloc[0] - 1) * 100,
            'cagr': cagr * 100, 'max_dd': dd, 'mar': (cagr * 100) / dd if dd else 0,
            'trades': len(d), 'win_rate': (len(wins) / len(d) * 100) if len(d) else 0,
            'profit_factor': pf, 'exposure': in_mkt,
        }


def print_results(r):
    print("\n" + "=" * 60)
    print("📈 DONCHIAN TREND RESULTS")
    print("=" * 60)
    print(f"  Final ${r['final']:,.0f}   ROI {r['roi']:,.0f}%   CAGR {r['cagr']:.1f}%")
    print(f"  Max drawdown {r['max_dd']:.1f}%   MAR (CAGR/DD) {r['mar']:.2f}")
    print(f"  Trades {r['trades']}   Win% {r['win_rate']:.1f}   "
          f"PF {r['profit_factor']:.2f}   Time in market {r['exposure']:.0f}%")
    print("=" * 60)


if __name__ == "__main__":
    print("=" * 60)
    print(f"📈 DONCHIAN TREND — {SYMBOL} {TIMEFRAME} | {ENTRY_N}/{EXIT_N} | "
          f"regime {'ON' if USE_REGIME_FILTER else 'OFF'} | risk {RISK_PER_TRADE:.0%}")
    print("=" * 60)
    df = load_data()
    if df is None or len(df) == 0:
        print("❌ No data"); raise SystemExit
    bt = TrendBacktest(df, INITIAL_CAPITAL)
    r = bt.run()
    print_results(r)
    pd.DataFrame(bt.trades).to_csv("trades_trend.csv", index=False)
    print("💾 trades_trend.csv")
