"""
FOMO Ignition Strategy - "Ride the Crowd, Don't Fade It"
=========================================================
A NEW core idea (not ghost-wick), and an HONEST one: it was built by first
testing the obvious "fade the crowd at peak emotion" hypothesis, proving on
this exact BTC/4H data that it LOSES, and keeping only what the data rewards.

  WHAT THE DATA SAID (see _diag_sentiment.py, all net of fees):
  --------------------------------------------------------------
  * FADE the crowd (sell euphoria / buy panic with a stop) -> NEGATIVE
      buy-the-fear stop-below-low: avgR -0.15..-0.33, ~23% win. The panic low
      gets tagged at the worst moment, then it reverts WITHOUT you. Falling knife.
      Shorting euphoria is worse: greed CONTINUES (+0.9% over 12 bars against you).
  * RIDE the crowd (momentum continuation, LONG the euphoria) -> POSITIVE
      fixed 1*ATR stop + fixed 4*ATR target, NO trail (a trail cut winners):
      avgR +0.20, 51% win over 364 trades with the regime filter on.

  THE CORE IDEA — Sentiment Extremity Score (SES, 0..100)
  -------------------------------------------------------
  Four price/volume-only proxies for crowd EMOTION, each scored 0..1, blended:
    1) HERDING STREAK    consecutive same-color closes (everyone leaning one way)
    2) EMOTIONAL RANGE   candle range / ATR (big bars = emotion, not calm)
    3) CAPITULATION VOL  volume / its average (forced flow / FOMO = fuel)
    4) RUBBER-BAND       distance from the mean (EMA) in ATR units (over-extension)
  When SES on a GREEN bar is extreme, retail FOMO has IGNITED. We enter WITH
  the stampede (LONG) and let it run. Momentum, not mean-reversion.

  WHY IT'S PSYCHOLOGICALLY TRADEABLE
  ----------------------------------
  * SES gives a NUMBER + REASON per trade -> conviction to take/hold it.
  * REGIME filter (only long above MA200): you only ride FOMO that has the tide
    behind it. No fighting a bear market.
  * BREAKOUT gate (BREAKOUT_LOOKBACK): a real FOMO bar makes a NEW high, it isn't
    just any green bar mid-chop. Cuts ~half the noise/timeout trades.
  * Fixed ATR target, NO trail: the study showed trailing/breakeven shaves the
    fat right tail that pays for everything -> we let winners breathe.
  * OPTIONAL scale-out: bank half at +1.5 ATR to lift the win-rate to ~55% and
    smooth equity (psychology), at a known cost to expectancy. Toggle it.

  ⚠️ HONEST LIMITATION — READ THIS BEFORE TRADING IT (trades_sentiment.csv)
  ------------------------------------------------------------------------
  The edge is THIN and NOT regime-robust. Payoff is only ~1.14 (avg win $274 vs
  avg loss $239) on ~53% wins -> almost no margin. Profit is concentrated in the
  2023-24 uptrend and DECAYS afterwards. Per-year net (2% risk, breakout on):
        2023 +$2,279   2024 +$3,283   2025 +$937   2026 -$1,401
  EVERY parameter variation tested loses in 2026 -> that is REGIME DECAY, not
  bad luck. ~36% of trades time out doing nothing. This is a BULL-MARKET FOMO
  harvester, not a persistent edge: it works while BTC trends cleanly up and
  stalls/bleeds when it doesn't. Treat it as a trend-overlay, size it small, and
  switch it OFF when price is chopping around / below MA200. Do not expect it to
  carry you through a sideways or bear regime.

  All indicators use PAST/CURRENT candles only -> no look-ahead.
  Reuses the same BTC/4H cache as stra-psych.py / stra-sweep-tp.py to compare.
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
# 📋 PARAMETERS
# ============================================================================

EXCHANGE = 'binance'
SYMBOL = 'BTC/USDT'
TIMEFRAME = '1h'
START_DATE = '2023-01-01'
END_DATE = '2026-06-03'
USE_FUTURES = True

LOAD_FROM_CSV = True
CSV_FILENAME = 'binance_data.csv'     # reuse the same cache as the other scripts
SAVE_TO_CSV = True

# --- Sentiment Extremity Score (the core) ---
ATR_PERIOD = 14
EMA_PERIOD = 20                # the "mean" we measure stretch from
VOL_AVG_PERIOD = 20

# Normalisation caps: the value that scores a full 1.0 on each component.
STREAK_FULL = 4               # 4 same-color closes in a row = max herding
RANGE_FULL = 2.2              # range = 2.2x ATR = max "emotional" bar
VOL_FULL = 2.5                # volume = 2.5x its average = max capitulation/FOMO
STRETCH_FULL = 3.0            # 3 ATRs from EMA = max rubber-band

# Component weights (sum is normalised internally).
W_STREAK = 1.0
W_RANGE = 1.0
W_VOL = 1.0
W_STRETCH = 1.5               # over-extension carries the most information

ENTER_SES = 68               # only fire at the emotional tail (0..100).
                             # Swept: 68 is the sweet spot (PF 1.31, ~53% win,
                             # least home-run dependent). 55 = breakeven (too loose),
                             # 62 = +48% but lower PF. Deeper emotion = cleaner edge.

# --- Exits (validated: fixed ATR stop + fixed ATR target, NO trail) ---
STOP_ATR = 1.0               # stop = bar low  - STOP_ATR * ATR  (longs)
TP_ATR = 4.0                 # target = entry + TP_ATR  * ATR    (let it run)
MAX_HOLD = 18                # 4H bars (~3 days) momentum window

# --- Optional scale-out (psychology: smoother equity, higher win-rate) ---
USE_SCALE_OUT = False        # True = bank PARTIAL_FRAC at +PART_ATR, rest to TP
PARTIAL_FRAC = 0.5
PART_ATR = 1.5               # nearer, high-probability partial target
# NB: we deliberately do NOT move the runner's stop to breakeven — the study
# showed any trailing/BE shaves the right tail that makes the edge.

# --- Risk ---
RISK_PER_TRADE = 0.02
INITIAL_CAPITAL = 10000
COOLDOWN_BARS = 6            # min bars between entries (no piling into one move)

# --- Regime filter: only ride FOMO with the tide (long above the slow MA) ---
USE_REGIME_FILTER = True
TREND_MA_PERIOD = 200

# --- Breakout gate: a real FOMO bar closes ABOVE the prior N highs (a new high),
#     not just any green bar mid-chop. 0 disables. 6 was the sweep sweet spot. ---
BREAKOUT_LOOKBACK = 6

# --- Direction toggles. Shorts/red-bar momentum LOSE on BTC (bull bias) -> off. ---
ALLOW_LONGS = True
ALLOW_SHORTS = False

# Fees
ENTRY_FEE = 0.001
EXIT_FEE = 0.001

# Time filters (kept for parity)
AVOID_HOURS = []
AVOID_DAYS = []

# ============================================================================
# 📥 Data (same loader/cache as the other scripts)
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
        return df
    df = fetch_data_ccxt(EXCHANGE, SYMBOL, TIMEFRAME, START_DATE, END_DATE, USE_FUTURES)
    if df is not None and SAVE_TO_CSV:
        df.to_csv(CSV_FILENAME, index=False)
    return df

# ============================================================================
# 🧮 Indicators (vectorised, no look-ahead)
# ============================================================================

def add_indicators(df):
    df = df.reset_index(drop=True).copy()
    high, low, close = df['High'], df['Low'], df['Close']
    prev_close = close.shift(1)
    tr = pd.concat([(high - low),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    df['atr'] = tr.rolling(ATR_PERIOD).mean()
    df['ema'] = close.ewm(span=EMA_PERIOD, adjust=False).mean()
    df['vol_avg'] = df['Volume'].rolling(VOL_AVG_PERIOD).mean()
    df['trend_ma'] = close.rolling(TREND_MA_PERIOD).mean()
    # Prior-N-bar high/low (shifted -> excludes current bar) for the breakout gate.
    if BREAKOUT_LOOKBACK:
        df['prior_high'] = high.rolling(BREAKOUT_LOOKBACK).max().shift(1)
        df['prior_low'] = low.rolling(BREAKOUT_LOOKBACK).min().shift(1)
    else:
        df['prior_high'] = -np.inf
        df['prior_low'] = np.inf

    color = np.sign((close - df['Open']).values)
    streak = np.zeros(len(df)); run = 0
    for i in range(len(df)):
        if i > 0 and color[i] == color[i - 1] and color[i] != 0:
            run += 1
        else:
            run = 1 if color[i] != 0 else 0
        streak[i] = run * color[i]
    df['streak'] = streak
    return df

# ============================================================================
# 🎯 Sentiment Extremity Score
# ============================================================================

def _clamp01(x):
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


def sentiment_score(c):
    """Return (ses 0..100, side). GREEN euphoria -> LONG (ride up),
    RED panic -> SHORT (ride down). Stretch is measured in the momentum
    direction (above EMA for green, below for red)."""
    atr, ema, vavg = c['atr'], c['ema'], c['vol_avg']
    if not (np.isfinite(atr) and atr > 0 and np.isfinite(ema) and np.isfinite(vavg) and vavg > 0):
        return 0.0, None
    green = c['Close'] > c['Open']
    red = c['Close'] < c['Open']
    if not (green or red):
        return 0.0, None

    rng = c['High'] - c['Low']
    streak_n = abs(c['streak'])
    stretch_atr = (c['Close'] - ema) / atr if green else (ema - c['Close']) / atr

    s_streak = _clamp01(streak_n / STREAK_FULL)
    s_range = _clamp01((rng / atr) / RANGE_FULL)
    s_vol = _clamp01((c['Volume'] / vavg) / VOL_FULL)
    s_stretch = _clamp01(stretch_atr / STRETCH_FULL)

    wsum = W_STREAK + W_RANGE + W_VOL + W_STRETCH
    ses = (W_STREAK * s_streak + W_RANGE * s_range +
           W_VOL * s_vol + W_STRETCH * s_stretch) / wsum * 100.0
    return ses, ('LONG' if green else 'SHORT')


def is_time_allowed(ts):
    return ts.hour not in AVOID_HOURS and ts.strftime('%A') not in AVOID_DAYS

# ============================================================================
# 📊 Engine (momentum continuation; fixed ATR stop/target, optional scale-out)
# ============================================================================

class SentimentBacktest:
    def __init__(self, df, capital):
        self.df = add_indicators(df)
        self.initial_capital = capital
        self.capital = capital
        self.trades = []
        self.n = 0

    def run(self):
        last = -10 ** 9
        warmup = max(TREND_MA_PERIOD, EMA_PERIOD, ATR_PERIOD, VOL_AVG_PERIOD) + 2
        for i in range(warmup, len(self.df) - 2):
            if i - last < COOLDOWN_BARS:
                continue
            c = self.df.iloc[i]
            if not is_time_allowed(c['timestamp']):
                continue
            ses, side = sentiment_score(c)
            if side is None or ses < ENTER_SES:
                continue
            if side == 'LONG' and not ALLOW_LONGS:
                continue
            if side == 'SHORT' and not ALLOW_SHORTS:
                continue
            # Regime: only ride FOMO with the tide (long above MA, short below).
            if USE_REGIME_FILTER and pd.notna(c['trend_ma']):
                if side == 'LONG' and c['Close'] < c['trend_ma']:
                    continue
                if side == 'SHORT' and c['Close'] > c['trend_ma']:
                    continue
            # Breakout gate: real FOMO closes beyond the prior N-bar extreme.
            if BREAKOUT_LOOKBACK:
                if side == 'LONG' and not (c['Close'] > c['prior_high']):
                    continue
                if side == 'SHORT' and not (c['Close'] < c['prior_low']):
                    continue
            t = self.execute(side, c, i, ses)
            if t:
                self.trades.append(t); self.capital += t['pnl']; last = i
        return self.analyze()

    def execute(self, side, c, idx, ses):
        self.n += 1
        long = side == 'LONG'
        entry = c['Close']; atr = c['atr']
        stop = c['Low'] - STOP_ATR * atr if long else c['High'] + STOP_ATR * atr
        risk = abs(entry - stop)
        if risk <= 0:
            self.n -= 1; return None
        tp = entry + TP_ATR * atr if long else entry - TP_ATR * atr
        part = entry + PART_ATR * atr if long else entry - PART_ATR * atr
        size = (self.capital * RISK_PER_TRADE) / risk
        return self.track(idx, entry, stop, tp, part, side, size, c['timestamp'], ses)

    def track(self, idx, entry, stop, tp, part, side, size, et, ses):
        long = side == 'LONG'
        realized, rem, banked = 0.0, size, False
        realized -= entry * size * ENTRY_FEE
        xt, exit_reason = None, 'TIMEOUT'
        for i in range(idx + 1, min(idx + MAX_HOLD + 1, len(self.df))):
            c = self.df.iloc[i]
            # 1) stop (held, never trailed — protects the right tail)
            if (c['Low'] <= stop) if long else (c['High'] >= stop):
                realized += ((stop - entry) if long else (entry - stop)) * rem - stop * rem * EXIT_FEE
                rem, xt, exit_reason = 0, c['timestamp'], 'STOP'; break
            # 2) optional scale-out partial at the nearer target
            if USE_SCALE_OUT and (not banked) and ((c['High'] >= part) if long else (c['Low'] <= part)):
                p = size * PARTIAL_FRAC
                realized += ((part - entry) if long else (entry - part)) * p - part * p * EXIT_FEE
                rem, banked, xt = size - p, True, c['timestamp']
                continue
            # 3) full target
            if (c['High'] >= tp) if long else (c['Low'] <= tp):
                realized += ((tp - entry) if long else (entry - tp)) * rem - tp * rem * EXIT_FEE
                rem, xt, exit_reason = 0, c['timestamp'], 'TARGET'; break
        if rem > 0:
            ei = min(idx + MAX_HOLD, len(self.df) - 1); px = self.df.iloc[ei]['Close']
            realized += ((px - entry) if long else (entry - px)) * rem - px * rem * EXIT_FEE
            xt = self.df.iloc[ei]['timestamp']
        return {'number': self.n, 'entry_time': et, 'exit_time': xt, 'direction': side,
                'entry': entry, 'ses': round(ses, 1), 'scaled': banked,
                'exit_reason': exit_reason, 'pnl': realized,
                'result': 'WIN' if realized > 0 else 'LOSS'}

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
            'longs': int((d.direction == 'LONG').sum()), 'shorts': int((d.direction == 'SHORT').sum()),
            'avg_ses': d.ses.mean(),
        }


def print_scorecard(r):
    print("\n" + "=" * 62)
    print("🧠 PSYCHOLOGY SCORECARD — can you actually trade this?")
    print("=" * 62)
    print(f"  Final ${r['final']:,.0f}   ROI {r['roi']:,.0f}%   "
          f"Profit factor {r['profit_factor']:.2f}")
    print(f"  Trades {r['trades']} ({r['longs']}L / {r['shorts']}S)   "
          f"Win rate {r['win_rate']:.1f}%   avg SES {r['avg_ses']:.0f}")
    print("-" * 62)
    print(f"  Max drawdown ............ {r['max_dd']:.1f}%      (can you sit through it?)")
    print(f"  Max losing streak ....... {r['max_streak']}         (reds in a row)")
    print(f"  Positive months ......... {r['pos_months']:.0f}%       (gets paid regularly?)")
    print(f"  Longest underwater ...... {r['underwater_days']:.0f} days   (stuck below a high)")
    rob = "PASS ✅ (not home-run dependent)" if r['minus_top10'] > 10000 else "fragile ⚠️"
    print(f"  Remove top-10 winners ... ${r['minus_top10']:,.0f}   {rob}")
    print("=" * 62)


if __name__ == "__main__":
    print("=" * 62)
    print("🧠 FOMO IGNITION — RIDE THE CROWD, DON'T FADE IT")
    print(f"   {SYMBOL} {TIMEFRAME} | enter SES≥{ENTER_SES} | stop {STOP_ATR}·ATR "
          f"tp {TP_ATR}·ATR | risk {RISK_PER_TRADE:.1%}/trade"
          + (f" | scale {PARTIAL_FRAC:.0%}@{PART_ATR}ATR" if USE_SCALE_OUT else ""))
    print("=" * 62)
    df = load_data()
    if df is None or len(df) == 0:
        print("❌ No data"); raise SystemExit
    bt = SentimentBacktest(df, INITIAL_CAPITAL)
    r = bt.run()
    if r:
        print_scorecard(r)
        pd.DataFrame(bt.trades).to_csv("trades_sentiment.csv", index=False)
        print("💾 trades_sentiment.csv")
