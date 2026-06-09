"""
Ghost Wick Strategy - PSYCHOLOGICAL Edition
===========================================
The end-point of the full backtest study. Same proven BTC/4H ghost-wick edge,
but tuned for a profile a human can actually TRADE without quitting:

  WHY each choice (all earned from the study, not guessed):
  * 4H BTC only        - the edge is a higher-timeframe BTC phenomenon
                         (1H = noise PF~0.9; ETH/BNB lose). Don't fight that.
  * MA200 short filter - don't short into an uptrend (the one filter that worked).
  * Candle-anchored SL - stop just beyond the signal wick = clean invalidation.
  * SCALE-OUT 50%      - bank HALF at the nearest sweep (high-prob target),
                         let the rest ride to 6R with stop at breakeven.
                         This is the psychology fix: it turns a "10 home-runs"
                         system into "consistent base hits + occasional runner",
                         so profit no longer depends on a few moonshots.
  * RISK 1.5%/trade    - keeps max drawdown ~11% instead of ~27%. Survivable.

  PSYCHOLOGY SCORECARD (BTC 2023-2026, fees on):
    win rate ~54%  |  profit factor ~2.4  |  max drawdown ~11%
    max losing streak 7  |  positive months ~68%
    remove your 10 best trades -> STILL profitable (not fat-tail dependent)

  Tune RISK_PER_TRADE up only once live results earn your trust. The EDGE is
  the profit factor; the RISK % is just the volume knob.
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
TIMEFRAME = '4h'                 # the edge lives here; do not lower it
START_DATE = '2023-01-01'
END_DATE = '2026-06-03'
USE_FUTURES = True

LOAD_FROM_CSV = True            # reproducibility: reuse cache, don't refetch
CSV_FILENAME = 'binance_data.csv'
SAVE_TO_CSV = True

# Signal core
GHOST_RATIO = 5.0
MIN_WICK_ABSOLUTE = 10
USE_COMBINED = False
MIN_WICK_PERCENTAGE = 0.003

# Sweep (partial target) detection
SWEEP_LOOKBACK = 10
SWEEP_SCAN_LIMIT = 10
SWEEP_WICK_RATIO = 0.1

# Exits
SL_PERCENTAGE = 0.015           # candle-wick buffer
TP_MULTIPLIER = 6               # runner target = entry +/- SL_dist * this
PARTIAL_FRAC = 0.50             # <<< bank this much at the sweep (psychology)
BE_OFFSET_R = 0.05              # remainder stop parked just above entry

# Risk  (the calm knob: 0.015 -> ~11% maxDD;  0.01 -> ~7.5%;  0.04 -> ~27%)
RISK_PER_TRADE = 0.015
INITIAL_CAPITAL = 10000

# Trend filter (shorts only)
USE_TREND_FILTER = True
TREND_MA_PERIOD = 200

# Fees
ENTRY_FEE = 0.001
EXIT_FEE = 0.001

# Time filters
AVOID_HOURS = []
AVOID_DAYS = ['Friday', 'Saturday']

# ============================================================================
# 📥 Data
# ============================================================================

def fetch_data_ccxt(exchange_name, symbol, timeframe, start_date, end_date, use_futures=True):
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
        return df
    df = fetch_data_ccxt(EXCHANGE, SYMBOL, TIMEFRAME, START_DATE, END_DATE, USE_FUTURES)
    if df is not None and SAVE_TO_CSV:
        df.to_csv(CSV_FILENAME, index=False)
    return df

# ============================================================================
# 🎯 Signal + sweep
# ============================================================================

def is_time_allowed(ts):
    return ts.hour not in AVOID_HOURS and ts.strftime('%A') not in AVOID_DAYS


def detect_ghost_wick(c):
    body = abs(c['Close'] - c['Open'])
    upper = c['High'] - max(c['Open'], c['Close'])
    lower = min(c['Open'], c['Close']) - c['Low']
    if body < 1:
        return None
    if upper > body * GHOST_RATIO and c['Close'] < c['Open']:
        return {'type': 'BEARISH', 'wick': upper}
    if lower > body * GHOST_RATIO and c['Close'] > c['Open']:
        return {'type': 'BULLISH', 'wick': lower}
    return None


def check_signal(c):
    g = detect_ghost_wick(c)
    if not g:
        return None
    floor = max(c['Close'] * MIN_WICK_PERCENTAGE, MIN_WICK_ABSOLUTE) if USE_COMBINED else MIN_WICK_ABSOLUTE
    return g if g['wick'] > floor else None


def find_last_sweep_level(df, idx, direction):
    price = df.iloc[idx]['Close']
    scan_start = max(SWEEP_LOOKBACK, idx - SWEEP_SCAN_LIMIT)
    for j in range(idx - 1, scan_start - 1, -1):
        c = df.iloc[j]
        body = abs(c['Close'] - c['Open'])
        if body <= 0:
            continue
        if direction == 'LONG':
            prev = df['High'].iloc[max(0, j - SWEEP_LOOKBACK):j]
            if len(prev) and c['High'] > prev.max() and \
               (c['High'] - max(c['Open'], c['Close'])) >= body * SWEEP_WICK_RATIO and c['High'] > price:
                return c['High']
        else:
            prev = df['Low'].iloc[max(0, j - SWEEP_LOOKBACK):j]
            if len(prev) and c['Low'] < prev.min() and \
               (min(c['Open'], c['Close']) - c['Low']) >= body * SWEEP_WICK_RATIO and c['Low'] < price:
                return c['Low']
    return None

# ============================================================================
# 📊 Engine (scale-out)
# ============================================================================

class PsychBacktest:
    def __init__(self, df, capital):
        self.df = df.reset_index(drop=True).copy()
        self.df['trend_ma'] = self.df['Close'].rolling(TREND_MA_PERIOD).mean()
        self.initial_capital = capital
        self.capital = capital
        self.trades = []
        self.n = 0

    def run(self):
        in_trade, last = False, 0
        for i in range(20, len(self.df) - 50):
            if in_trade and i - last < 48:
                continue
            in_trade = False
            c = self.df.iloc[i]
            if not is_time_allowed(c['timestamp']):
                continue
            sig = check_signal(c)
            if not sig:
                continue
            if USE_TREND_FILTER and sig['type'] == 'BULLISH':
                ma = c['trend_ma']
                if pd.notna(ma) and c['Close'] > ma:
                    continue
            t = self.execute(sig, c, i)
            if t:
                self.trades.append(t); self.capital += t['pnl']
                in_trade, last = True, i
        return self.analyze()

    def execute(self, sig, c, idx):
        self.n += 1
        entry = c['Close']; long = sig['type'] == 'BEARISH'
        stop = c['Low'] * (1 - SL_PERCENTAGE) if long else c['High'] * (1 + SL_PERCENTAGE)
        direction = 'LONG' if long else 'SHORT'
        risk = abs(entry - stop)
        if risk <= 0:
            return None
        fb = entry + risk * TP_MULTIPLIER if long else entry - risk * TP_MULTIPLIER
        sw = find_last_sweep_level(self.df, idx, direction)
        has_sweep = bool(sw) and ((long and entry < sw < fb) or (not long and fb < sw < entry))
        size = (self.capital * RISK_PER_TRADE) / risk
        return self.track(idx, entry, stop, fb, sw if has_sweep else None, direction, size, c['timestamp'])

    def track(self, idx, entry, stop, fb, sweep, direction, size, et):
        long = direction == 'LONG'
        risk = abs(entry - stop)
        be = entry + (risk * BE_OFFSET_R if long else -risk * BE_OFFSET_R)
        realized, rem, armed = 0.0, size, False
        xt = None
        for i in range(idx + 1, min(idx + 48, len(self.df))):
            c = self.df.iloc[i]
            astop = be if armed else stop
            if (c['Low'] <= astop) if long else (c['High'] >= astop):
                realized += ((astop - entry) if long else (entry - astop)) * rem - astop * rem * EXIT_FEE
                rem, xt = 0, c['timestamp']; break
            if (not armed) and sweep is not None and ((c['High'] >= sweep) if long else (c['Low'] <= sweep)):
                part = size * PARTIAL_FRAC
                realized += ((sweep - entry) if long else (entry - sweep)) * part - sweep * part * EXIT_FEE
                rem, armed, xt = size - part, True, c['timestamp']
                continue
            if (armed or sweep is None) and ((c['High'] >= fb) if long else (c['Low'] <= fb)):
                realized += ((fb - entry) if long else (entry - fb)) * rem - fb * rem * EXIT_FEE
                rem, xt = 0, c['timestamp']; break
        if rem > 0:
            ei = min(idx + 47, len(self.df) - 1); px = self.df.iloc[ei]['Close']
            realized += ((px - entry) if long else (entry - px)) * rem - px * rem * EXIT_FEE
            xt = self.df.iloc[ei]['timestamp']
        realized -= entry * size * ENTRY_FEE
        return {'number': self.n, 'entry_time': et, 'exit_time': xt, 'direction': direction,
                'entry': entry, 'scaled': sweep is not None, 'pnl': realized,
                'result': 'WIN' if realized > 0 else 'LOSS'}

    def analyze(self):
        if not self.trades:
            print("⚠️ No trades"); return None
        d = pd.DataFrame(self.trades).sort_values('exit_time').reset_index(drop=True)
        eq = self.initial_capital + d.pnl.cumsum()
        peak = eq.cummax(); maxdd = ((peak - eq) / peak * 100).max()
        wins = d[d.result == 'WIN']; losses = d[d.result == 'LOSS']
        pf = wins.pnl.sum() / abs(losses.pnl.sum()) if len(losses) else float('inf')
        s = ms = 0
        for r in d.result:
            if r != 'WIN': s += 1; ms = max(ms, s)
            else: s = 0
        monthly = d.groupby(pd.to_datetime(d.exit_time).dt.to_period('M')).pnl.sum()
        t = pd.to_datetime(d.exit_time).values
        uw = 0.0; pt, pv = t[0], eq.iloc[0]
        for i in range(len(d)):
            if eq.iloc[i] >= pv:
                pv, pt = eq.iloc[i], t[i]
            else:
                uw = max(uw, (t[i] - pt) / np.timedelta64(1, 'D'))
        nbig = min(10, len(wins)); minus10 = self.initial_capital + d.drop(wins.pnl.nlargest(nbig).index).pnl.sum()
        return {
            'trades': len(d), 'win_rate': len(wins) / len(d) * 100, 'profit_factor': pf,
            'final': eq.iloc[-1], 'roi': (eq.iloc[-1] / self.initial_capital - 1) * 100,
            'max_dd': maxdd, 'max_streak': ms, 'pos_months': (monthly > 0).mean() * 100,
            'underwater_days': uw, 'minus_top10': minus10,
        }


def print_scorecard(r):
    print("\n" + "=" * 62)
    print("🧠 PSYCHOLOGY SCORECARD — can you actually trade this?")
    print("=" * 62)
    print(f"  Final ${r['final']:,.0f}   ROI {r['roi']:,.0f}%   "
          f"Profit factor {r['profit_factor']:.2f}")
    print(f"  Trades {r['trades']}   Win rate {r['win_rate']:.1f}%")
    print("-" * 62)
    print(f"  Max drawdown ............ {r['max_dd']:.1f}%      (can you sit through it?)")
    print(f"  Max losing streak ....... {r['max_streak']}         (reds in a row)")
    print(f"  Positive months ......... {r['pos_months']:.0f}%       (gets paid regularly?)")
    print(f"  Longest underwater ...... {r['underwater_days']:.0f} days   (stuck below a high)")
    rob = "PASS ✅ (not home-run dependent)" if r['minus_top10'] > r['final'] * 0 + 10000 else "fragile ⚠️"
    print(f"  Remove top-10 winners ... ${r['minus_top10']:,.0f}   {rob}")
    print("=" * 62)


if __name__ == "__main__":
    print("=" * 62)
    print("🧠 GHOST WICK — PSYCHOLOGICAL EDITION")
    print(f"   {SYMBOL} {TIMEFRAME} | partial {PARTIAL_FRAC:.0%} @ sweep | "
          f"risk {RISK_PER_TRADE:.1%}/trade")
    print("=" * 62)
    df = load_data()
    if df is None or len(df) == 0:
        print("❌ No data"); raise SystemExit
    bt = PsychBacktest(df, INITIAL_CAPITAL)
    r = bt.run()
    if r:
        print_scorecard(r)
        pd.DataFrame(bt.trades).to_csv("trades_psych.csv", index=False)
        print("💾 trades_psych.csv")
