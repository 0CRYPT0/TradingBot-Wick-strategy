"""
Trapped Traders Strategy - PURE PRICE ACTION (no indicators)
=============================================================
NO ATR. NO moving average. NO EMA. NO volume. NO RSI. Nothing computed.
Only raw OHLC structure + candle geometry + crowd psychology.

  THE PSYCHOLOGY — the liquidity sweep / stop hunt
  ------------------------------------------------
  Retail puts stops in the OBVIOUS place: just under the recent low (longs'
  stops) or just over the recent high (shorts' stops). Big players KNOW this.
  Price gets pushed just past that level to:
     1) trigger the herd's stops  (forced selling/buying = liquidity), and
     2) bait breakout traders into the move (sell the breakdown / buy the breakout).
  Then it SNAPS BACK and closes on the other side of the level. Now everyone who
  acted on the break is TRAPPED and must exit at a loss -> that exit-flow is the
  fuel for the reversal. We side WITH the trap:

     BULLISH (long):  price wicks BELOW the recent N-bar low, then CLOSES back
                      ABOVE it -> trapped sellers -> long.
     BEARISH (short): price wicks ABOVE the recent N-bar high, then CLOSES back
                      BELOW it -> trapped buyers -> short.

  WHY IT NEEDS NO INDICATOR
  -------------------------
  * The "level" is just the lowest low / highest high of the last N candles =
    raw structure, the same level a human sees on a bare chart.
  * "Sweep + reclaim" is pure candle geometry (wick beyond level, body back inside).
  * STOP is structural: a hair beyond the sweep wick (if price truly breaks the
    level, the trap thesis is wrong -> get out). No volatility math.
  * TARGET is the OPPOSITE liquidity pool: the recent swing high/low, where the
    next batch of stops sits. Price hunts liquidity -> aim at the next pool.

  Every number below is a raw price or a count of candles. Nothing is averaged.

  ⚠️ HONEST BACKTEST VERDICT — THIS PATTERN HAS NO EDGE ON BTC 4H
  ---------------------------------------------------------------
  I built it because it is the cleanest no-indicator psychology pattern, then
  swept it hard (RR 1-8, lookback 10-55, wick 0.3-0.7, long/short/both). EVERY
  configuration LOSES: PF 0.6-0.9, win ~30-45%, drawdowns 50%+, negative in
  almost every year. The one blip that printed green (+$571) came entirely from
  2023 and lost every other year = overfit noise, not an edge.

  WHY: the sweep-reversal thesis assumes price MEAN-REVERTS after poking a level.
  BTC 4H does the opposite — it's momentum-persistent. When price wicks below a
  20-bar low and closes back above, it just as often keeps falling; the "reclaim"
  is not predictive. Fading breaks loses here.

  I also tested the MIRROR (breakout CONTINUATION — trade WITH the break, longs
  only). It is positive overall (best ~+$6.5k, PF 1.12) BUT made ALL its money in
  the 2023-24 bull and LOST in 2025 AND 2026 with ~45% drawdown -> a bull-market
  trend harvester, not a robust edge. Same disease as stra-sentiment.py.

  CONCLUSION for this repo: standalone single-pattern fades don't work on BTC 4H,
  and momentum-longs only work while it trends up. The one pattern that HAS held
  up is the GHOST-WICK rejection long (stra-psych.py, PF ~2.4) — and that core is
  ALSO indicator-free (pure wick geometry). If you want a no-indicator strategy
  that actually works, strip the MA200 filter off ghost-wick, not this. This file
  is kept as a documented dead-end so the result isn't re-discovered later.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

try:
    import ccxt
except ImportError:
    ccxt = None

# ============================================================================
# 📋 PARAMETERS  (all are candle COUNTS or raw fractions — no indicators)
# ============================================================================

EXCHANGE = 'binance'
SYMBOL = 'BTC/USDT'
TIMEFRAME = '4h'
START_DATE = '2023-01-01'
END_DATE = '2026-06-03'
USE_FUTURES = True

LOAD_FROM_CSV = True
CSV_FILENAME = 'binance_data.csv'
SAVE_TO_CSV = True

# --- The pattern (pure structure / geometry) ---
SWING_LOOKBACK = 20          # candles that define the "obvious" level the herd watches
WICK_FRAC = 0.5              # the sweep wick must be >= this fraction of the candle's
                             # total range (a real rejection, not a doji). 0..1
RECLAIM_BUFFER = 0.0         # close must be at least this fraction of range back inside
STOP_BUFFER = 0.0015         # stop placed this far beyond the sweep wick (raw %)
MIN_RR = 1.5                 # skip if the opposite pool isn't at least this many R away
MAX_RR = 8.0                 # cap the target at this many R (don't aim at the moon)

MAX_HOLD = 30                # candles to give the reversal before bailing
COOLDOWN_BARS = 3            # min candles between entries

ALLOW_LONGS = True
ALLOW_SHORTS = True

# --- Risk ---
RISK_PER_TRADE = 0.02
INITIAL_CAPITAL = 10000

# Fees
ENTRY_FEE = 0.001
EXIT_FEE = 0.001

# ============================================================================
# 📥 Data
# ============================================================================

def fetch_data_ccxt(exchange_name, symbol, timeframe, start_date, end_date, use_futures=True):
    if ccxt is None:
        print("❌ ccxt not installed and no cache present."); return None
    print(f"\n📥 Fetching {symbol} {timeframe} from {exchange_name.upper()}...")
    exch = getattr(ccxt, exchange_name)({'enableRateLimit': True})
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
    if LOAD_FROM_CSV and os.path.exists(CSV_FILENAME):
        df = pd.read_csv(CSV_FILENAME, parse_dates=['timestamp'])
        print(f"📂 Loaded {len(df):,} cached candles")
        return df.reset_index(drop=True)
    df = fetch_data_ccxt(EXCHANGE, SYMBOL, TIMEFRAME, START_DATE, END_DATE, USE_FUTURES)
    if df is not None and SAVE_TO_CSV:
        df.to_csv(CSV_FILENAME, index=False)
    return df

# ============================================================================
# 🎯 Pattern detection (pure OHLC — no indicators)
# ============================================================================

def detect_trap(df, i):
    """Return a trade plan dict if candle i is a liquidity-sweep reversal, else None.
    Uses ONLY raw prices from candles [i-SWING_LOOKBACK .. i]."""
    c = df.iloc[i]
    o, h, l, cl = c['Open'], c['High'], c['Low'], c['Close']
    rng = h - l
    if rng <= 0:
        return None

    prior = df.iloc[i - SWING_LOOKBACK:i]            # the candles the herd has been watching
    level_low = prior['Low'].min()                   # obvious support (longs' stops below)
    level_high = prior['High'].max()                 # obvious resistance (shorts' stops above)

    # --- BULLISH trap: swept the low, reclaimed it, closed up ---
    if ALLOW_LONGS and l < level_low and cl > level_low and cl > o:
        lower_wick = min(o, cl) - l
        if lower_wick >= rng * WICK_FRAC and (cl - level_low) >= rng * RECLAIM_BUFFER:
            entry = cl
            stop = l * (1 - STOP_BUFFER)             # just under the sweep wick
            risk = entry - stop
            target = level_high                      # opposite liquidity pool
            if risk > 0 and target > entry:
                rr = (target - entry) / risk
                if rr >= MIN_RR:
                    if rr > MAX_RR:
                        target = entry + MAX_RR * risk
                    return {'dir': 'LONG', 'entry': entry, 'stop': stop, 'target': target}

    # --- BEARISH trap: swept the high, reclaimed it, closed down ---
    if ALLOW_SHORTS and h > level_high and cl < level_high and cl < o:
        upper_wick = h - max(o, cl)
        if upper_wick >= rng * WICK_FRAC and (level_high - cl) >= rng * RECLAIM_BUFFER:
            entry = cl
            stop = h * (1 + STOP_BUFFER)
            risk = stop - entry
            target = level_low
            if risk > 0 and target < entry:
                rr = (entry - target) / risk
                if rr >= MIN_RR:
                    if rr > MAX_RR:
                        target = entry - MAX_RR * risk
                    return {'dir': 'SHORT', 'entry': entry, 'stop': stop, 'target': target}

    return None

# ============================================================================
# 📊 Engine
# ============================================================================

class TrapBacktest:
    def __init__(self, df, capital):
        self.df = df.reset_index(drop=True).copy()
        self.initial_capital = capital
        self.capital = capital
        self.trades = []
        self.n = 0

    def run(self):
        last = -10 ** 9
        for i in range(SWING_LOOKBACK, len(self.df) - 1):
            if i - last < COOLDOWN_BARS:
                continue
            plan = detect_trap(self.df, i)
            if not plan:
                continue
            t = self.track(i, plan)
            if t:
                self.trades.append(t); self.capital += t['pnl']; last = i
        return self.analyze()

    def track(self, idx, plan):
        self.n += 1
        long = plan['dir'] == 'LONG'
        entry, stop, target = plan['entry'], plan['stop'], plan['target']
        risk = abs(entry - stop)
        size = (self.capital * RISK_PER_TRADE) / risk
        et = self.df.iloc[idx]['timestamp']
        realized = -entry * size * ENTRY_FEE
        xt, reason = None, 'TIMEOUT'
        for i in range(idx + 1, min(idx + MAX_HOLD + 1, len(self.df))):
            c = self.df.iloc[i]
            # stop first (conservative: assume the worse fill if both touched)
            if (c['Low'] <= stop) if long else (c['High'] >= stop):
                realized += ((stop - entry) if long else (entry - stop)) * size - stop * size * EXIT_FEE
                xt, reason = c['timestamp'], 'STOP'; break
            if (c['High'] >= target) if long else (c['Low'] <= target):
                realized += ((target - entry) if long else (entry - target)) * size - target * size * EXIT_FEE
                xt, reason = c['timestamp'], 'TARGET'; break
        else:
            ei = min(idx + MAX_HOLD, len(self.df) - 1); px = self.df.iloc[ei]['Close']
            realized += ((px - entry) if long else (entry - px)) * size - px * size * EXIT_FEE
            xt = self.df.iloc[ei]['timestamp']
        return {'number': self.n, 'entry_time': et, 'exit_time': xt, 'direction': plan['dir'],
                'entry': entry, 'stop': stop, 'target': target, 'exit_reason': reason,
                'pnl': realized, 'result': 'WIN' if realized > 0 else 'LOSS'}

    def analyze(self):
        if not self.trades:
            print("⚠️ No trades"); return None
        d = pd.DataFrame(self.trades).sort_values('exit_time').reset_index(drop=True)
        eq = self.initial_capital + d.pnl.cumsum()
        peak = eq.cummax(); maxdd = ((peak - eq) / peak * 100).max()
        wins = d[d.result == 'WIN']; losses = d[d.result == 'LOSS']
        pf = wins.pnl.sum() / abs(losses.pnl.sum()) if len(losses) and losses.pnl.sum() != 0 else float('inf')
        s = ms = 0
        for r in d.result:
            if r != 'WIN': s += 1; ms = max(ms, s)
            else: s = 0
        payoff = wins.pnl.mean() / abs(losses.pnl.mean()) if len(wins) and len(losses) else float('nan')
        d['yr'] = pd.to_datetime(d.exit_time).dt.year
        yearly = {int(y): round(g.pnl.sum()) for y, g in d.groupby('yr')}
        monthly = d.groupby(pd.to_datetime(d.exit_time).dt.to_period('M')).pnl.sum()
        nbig = min(10, len(wins)); minus10 = self.initial_capital + d.drop(wins.pnl.nlargest(nbig).index).pnl.sum()
        by_reason = {r: (len(g), round(g.pnl.sum())) for r, g in d.groupby('exit_reason')}
        return {
            'trades': len(d), 'win_rate': len(wins) / len(d) * 100, 'profit_factor': pf,
            'final': eq.iloc[-1], 'roi': (eq.iloc[-1] / self.initial_capital - 1) * 100,
            'max_dd': maxdd, 'max_streak': ms, 'pos_months': (monthly > 0).mean() * 100,
            'payoff': payoff, 'minus_top10': minus10, 'yearly': yearly, 'by_reason': by_reason,
            'longs': int((d.direction == 'LONG').sum()), 'shorts': int((d.direction == 'SHORT').sum()),
        }


def print_scorecard(r):
    print("\n" + "=" * 62)
    print("🧠 TRAPPED TRADERS — pure price action, no indicators")
    print("=" * 62)
    print(f"  Final ${r['final']:,.0f}   ROI {r['roi']:,.0f}%   "
          f"Profit factor {r['profit_factor']:.2f}   Payoff {r['payoff']:.2f}")
    print(f"  Trades {r['trades']} ({r['longs']}L / {r['shorts']}S)   "
          f"Win rate {r['win_rate']:.1f}%")
    print("-" * 62)
    print(f"  Max drawdown ............ {r['max_dd']:.1f}%")
    print(f"  Max losing streak ....... {r['max_streak']}")
    print(f"  Positive months ......... {r['pos_months']:.0f}%")
    rob = "PASS ✅" if r['minus_top10'] > 10000 else "fragile ⚠️"
    print(f"  Remove top-10 winners ... ${r['minus_top10']:,.0f}   {rob}")
    print(f"  By exit  ................ {r['by_reason']}")
    print(f"  By year (net $) ......... {r['yearly']}")
    print("=" * 62)


if __name__ == "__main__":
    print("=" * 62)
    print("🪤 TRAPPED TRADERS — LIQUIDITY SWEEP REVERSAL (no indicators)")
    print(f"   {SYMBOL} {TIMEFRAME} | level {SWING_LOOKBACK} bars | "
          f"wick≥{WICK_FRAC:.0%} | RR {MIN_RR}-{MAX_RR} | risk {RISK_PER_TRADE:.1%}")
    print("=" * 62)
    df = load_data()
    if df is None or len(df) == 0:
        print("❌ No data"); raise SystemExit
    bt = TrapBacktest(df, INITIAL_CAPITAL)
    r = bt.run()
    if r:
        print_scorecard(r)
        pd.DataFrame(bt.trades).to_csv("trades_trap.csv", index=False)
        print("💾 trades_trap.csv")
