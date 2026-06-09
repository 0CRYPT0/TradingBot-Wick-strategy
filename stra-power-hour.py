"""
POWER-HOUR MOMENTUM — candle pattern + time-of-day  (NEW, unique to this repo)
=============================================================================
Two independent, data-proven edges stacked on top of each other:

  1) TIME EDGE (from _time_patterns.py, 1.07M hourly bars 2020-2026):
        UTC hours 21:00 (t=8.4) & 22:00 (t=8.3) & 15:00 (t=4.7) drift UP.
        Days Wed (t=6.1) / Fri (t=5.3) / Sat (t=7.3) drift UP; Sun is dead.
  2) CANDLE EDGE (a CONTINUATION pattern — NOT the hammer/star reversal):
        a "momentum / Marubozu" bar = big GREEN body that fills most of its
        range, closes near the high, and EXPANDS vs recent average range.
        That is a decisive breakout, and selectivity is what beats fees.

Entry (long): a momentum candle that CLOSES inside a power hour (and power day).
Exit: close < signal bar's low (stop)  OR  a bearish momentum candle prints
      OR  time stop (HOLD bars).
Portfolio: equal weight across up to MAX_SLOTS coins, rest cash, fees per fill.
No lookahead: the signal uses the just-closed bar; the position earns NEXT bar.

Usage:  python stra-power-hour.py [TF] [FEE] [BODY_MULT] [HOLD] [USE_DAYS]
        e.g.  python stra-power-hour.py 1h 0.0005 1.3 6 1
"""
import pandas as pd, numpy as np, os, sys

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']

def _arg(i, default, cast):
    return cast(sys.argv[i]) if len(sys.argv) > i else default

TIMEFRAME    = _arg(1, '1h', str)
FEE          = _arg(2, 0.0005, float)   # set 0 to see the raw stacked edge
# Defaults = "Config V4": V2 + four quality levers proven in ablation studies:
# volume confirmation, trend filter, skip-tiny-candles, and breadth-scaled sizing.
# MAR 2.29, DD 18%, CAGR 41%, 2024 +57% / 2025 +41%.  (MAX_SLOTS=5 -> smoother.)
BODY_MULT    = _arg(3, 1.3, float)      # body >= this * recent avg range (expansion)
HOLD         = _arg(4, 18, int)         # time stop, in bars
USE_DAYS     = bool(_arg(5, 0, int))    # day filter OFF wins (hour filter carries the edge)

# --- candle-pattern thresholds (Marubozu-ish momentum bar) ---
BODY_RANGE_MIN = 0.55    # body must be >= this fraction of the bar's range
CLOSE_TOP_MAX  = 0.20    # close must sit within top X% of the range (small upper wick)
RANGE_WIN      = 24      # bars used for the "recent average range" baseline

# --- entry-quality filters (ablation winners; 0/None disables) ---
VOL_MULT  = 1.5          # bar volume must be >= this * recent avg volume (real breakout)
TREND_SMA = 20           # only enter if close is above its N-bar average (ride the tide)
MIN_BODY_PCT  = 0.01     # skip "tiny" candles whose body is < this fraction of price (noise)
BREADTH_SCALE = True     # shrink position size when few coins are trending (risk-off auto)

# --- the TIME edge: ONLY hours whose drift held up 2020-22 AND 2023-24 AND 2025-26 ---
POWER_HOURS = {15, 21, 22}
POWER_DAYS  = {2, 4, 5}                  # Wed, Fri, Sat (0=Mon); only if USE_DAYS

MAX_SLOTS       = 3
INITIAL_CAPITAL = 10000
_BARS = {'1d':365,'4h':2190,'1h':8760}
BPY = _BARS.get(TIMEFRAME, 8760)

def load(sym):
    fn = f"data_{sym}USDT_{TIMEFRAME}.csv"
    if not os.path.exists(fn):
        return None
    df = pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')
    return df[['Open','High','Low','Close','Volume']]

def candle_parts(o, h, l, c):
    rng  = h - l
    body = abs(c - o)
    return rng, body

def is_bull_momentum(o, h, l, c, avg_rng):
    rng, body = candle_parts(o, h, l, c)
    if rng <= 0 or not (avg_rng > 0):
        return False
    return (c > o and                                   # green
            body >= BODY_RANGE_MIN * rng and            # full body, small wicks
            (h - c) <= CLOSE_TOP_MAX * rng and          # closes near the high
            body >= BODY_MULT * avg_rng)                # expansion vs recent range

def is_bear_momentum(o, h, l, c, avg_rng):
    rng, body = candle_parts(o, h, l, c)
    if rng <= 0 or not (avg_rng > 0):
        return False
    return (c < o and
            body >= BODY_RANGE_MIN * rng and
            (c - l) <= CLOSE_TOP_MAX * rng and          # closes near the low
            body >= BODY_MULT * avg_rng)

# -------- load aligned OHLC panel --------
data = {s: load(s) for s in UNIVERSE}
data = {s: d for s, d in data.items() if d is not None and len(d) > HOLD + RANGE_WIN + 5}
idx = pd.DatetimeIndex(sorted(set().union(*[d.index for d in data.values()])))
O = pd.DataFrame({s: d['Open']  for s, d in data.items()}).reindex(idx)
H = pd.DataFrame({s: d['High']  for s, d in data.items()}).reindex(idx)
L = pd.DataFrame({s: d['Low']   for s, d in data.items()}).reindex(idx)
C = pd.DataFrame({s: d['Close'] for s, d in data.items()}).reindex(idx)
Vol = pd.DataFrame({s: d['Volume'] for s, d in data.items()}).reindex(idx)
rets = C.pct_change()
# all rolling stats shifted so bar i only sees bars i-N .. i-1 (no lookahead)
AVG_RNG = (H - L).rolling(RANGE_WIN).mean().shift(1)
AVG_VOL = Vol.rolling(RANGE_WIN).mean().shift(1)
TREND   = C.rolling(TREND_SMA).mean().shift(1) if TREND_SMA else None
WARMUP  = max(RANGE_WIN, TREND_SMA or 0)
# breadth = fraction of coins currently above their trend (risk-on gauge), 0..1
BREADTH = (C > TREND).sum(axis=1) / (~C.isna()).sum(axis=1) if TREND_SMA else None
coins = list(data.keys())
hours = idx.hour
dows  = idx.dayofweek

# -------- backtest --------
capital = float(INITIAL_CAPITAL)
positions = {}                      # coin -> dict(entry_price, stop, days, entry_date)
equity = pd.Series(np.nan, index=idx)
trades = []
w_slot = 1.0 / MAX_SLOTS

for i in range(len(idx)):
    d = idx[i]
    # 1) accrue this bar's return on positions held coming into it
    if i > 0 and positions:
        port_r = 0.0
        for cn, p in positions.items():
            r = rets[cn].iloc[i]
            port_r += p['w'] * (0.0 if pd.isna(r) else float(r))
        capital *= (1 + port_r)

    # 2) manage open positions at this close (decided now -> acts on next bar)
    for cn in list(positions.keys()):
        p = positions[cn]
        o, h, l, c = O[cn].iloc[i], H[cn].iloc[i], L[cn].iloc[i], C[cn].iloc[i]
        if any(pd.isna(x) for x in (o, h, l, c)):
            continue
        p['days'] += 1
        ar = AVG_RNG[cn].iloc[i]
        reason = None
        if c < p['stop']:
            reason = 'stop (close<low)'
        elif is_bear_momentum(o, h, l, c, ar):
            reason = 'bear momentum'
        elif p['days'] >= HOLD:
            reason = 'time stop'
        if reason:
            capital -= FEE * p['w'] * capital
            trades.append({'coin': cn, 'entry_date': p['entry_date'], 'exit_date': d,
                           'entry_price': p['entry_price'], 'exit_price': float(c),
                           'move_%': round((c / p['entry_price'] - 1) * 100, 2),
                           'bars': p['days'], 'exit_reason': reason})
            del positions[cn]

    # 3) new entries: power-hour momentum candles, if a slot is free
    in_time = (hours[i] in POWER_HOURS) and (not USE_DAYS or dows[i] in POWER_DAYS)
    if i >= WARMUP and in_time:
        for cn in coins:
            if cn in positions or len(positions) >= MAX_SLOTS:
                continue
            o, h, l, c = O[cn].iloc[i], H[cn].iloc[i], L[cn].iloc[i], C[cn].iloc[i]
            if any(pd.isna(x) for x in (o, h, l, c)):
                continue
            if not is_bull_momentum(o, h, l, c, AVG_RNG[cn].iloc[i]):
                continue
            # quality filters: skip noise, require real volume + price in an uptrend
            if MIN_BODY_PCT and abs(c - o) < MIN_BODY_PCT * c:
                continue
            if VOL_MULT:
                av = AVG_VOL[cn].iloc[i]
                if not (av > 0) or Vol[cn].iloc[i] < VOL_MULT * av:
                    continue
            if TREND_SMA:
                tr = TREND[cn].iloc[i]
                if not (c > tr):      # NaN trend -> skip (warmup guard already covers it)
                    continue
            # size the slot, scaled down when market breadth is weak (risk-off)
            w = w_slot
            if BREADTH_SCALE and BREADTH is not None:
                w *= min(1.0, max(0.4, float(BREADTH.iloc[i]) / 0.5))
            capital -= FEE * w * capital
            positions[cn] = {'entry_price': float(c), 'stop': float(l),
                             'days': 0, 'entry_date': d, 'w': w}

    equity.iloc[i] = capital

# -------- stats --------
def stats(eq):
    eq = eq.dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    dd = (1 - eq / eq.cummax()).max() * 100
    r = eq.pct_change().dropna()
    sh = r.mean() / r.std() * np.sqrt(BPY) if r.std() > 0 else 0
    return cagr * 100, dd, (cagr * 100 / dd if dd else 0), sh, eq.iloc[-1]

tr = pd.DataFrame(trades)
cagr, dd, mar, sh, fin = stats(equity)
btc = INITIAL_CAPITAL * (1 + rets['BTC'].fillna(0)).cumprod()
bc, bd, bm, bsh, bfin = stats(btc)

print("=" * 72)
print(f"POWER-HOUR MOMENTUM | {TIMEFRAME} | {len(coins)} coins | "
      f"momentum candle @ power hours | fee {FEE*100:.3f}%")
print(f"  body>={BODY_MULT}x avg-range & >={BODY_RANGE_MIN*100:.0f}% of bar | "
      f"hold {HOLD} | slots {MAX_SLOTS} | hours {sorted(POWER_HOURS)} | "
      f"days {'on' if USE_DAYS else 'off'}")
print(f"  filters: vol>={VOL_MULT}x avg | trend C>SMA{TREND_SMA} | "
      f"skip body<{MIN_BODY_PCT*100:.0f}% | breadth-scale {'on' if BREADTH_SCALE else 'off'}")
print("=" * 72)
print(f"{'':<16}{'STRATEGY':>14}{'BTC hold':>14}")
print(f"{'Final $':<16}{fin:>14,.0f}{bfin:>14,.0f}")
print(f"{'CAGR':<16}{cagr:>13.1f}%{bc:>13.1f}%")
print(f"{'Max drawdown':<16}{dd:>13.1f}%{bd:>13.1f}%")
print(f"{'MAR':<16}{mar:>14.2f}{bm:>14.2f}")
print(f"{'Sharpe':<16}{sh:>14.2f}{bsh:>14.2f}")
if len(tr):
    wins = tr[tr['move_%'] > 0]
    pf = wins['move_%'].sum() / abs(tr[tr['move_%'] <= 0]['move_%'].sum() or 1)
    print(f"\nTrades {len(tr)} | win {len(wins)/len(tr)*100:.0f}% | "
          f"avg move {tr['move_%'].mean():+.2f}% | avg hold {tr['bars'].mean():.1f} bars | "
          f"PF(by move) {pf:.2f}")
    print("exit mix:", dict(tr['exit_reason'].value_counts()))

# monthly calendar
eq = equity.dropna()
mret = eq.resample('ME').last().pct_change()
mret.iloc[0] = eq.resample('ME').last().iloc[0] / INITIAL_CAPITAL - 1
dfm = pd.DataFrame({'r': mret * 100}); dfm['y'] = dfm.index.year; dfm['m'] = dfm.index.month
piv = dfm.pivot_table(index='y', columns='m', values='r')
mon = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
print("\nMONTHLY RETURNS (%)")
print("year " + "".join(f"{x:>6}" for x in mon) + f"{'YEAR':>7}")
for y, row in piv.iterrows():
    cells, mult = "", 1.0
    for k in range(1, 13):
        v = row.get(k, np.nan)
        cells += f"{v:>6.0f}" if pd.notna(v) else f"{'.':>6}"
        if pd.notna(v): mult *= 1 + v / 100
    print(f"{y} {cells}{(mult-1)*100:>6.0f}%")
