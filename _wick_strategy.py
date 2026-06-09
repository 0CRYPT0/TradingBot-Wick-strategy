"""
WICK REVERSAL — pure candlestick strategy (NO indicators, OHLC only)
====================================================================
Entry (long): today is a HAMMER -> long lower wick rejects a dip, closes green.
Exit: daily close < hammer's low (stop)  OR  a SHOOTING STAR prints  OR  time stop.
Portfolio: equal weight across up to MAX_SLOTS coins; rest in cash. Fees on every fill.
No lookahead: signals use the just-closed bar; the position earns from the NEXT bar.
"""
import pandas as pd, numpy as np, os, sys

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']

def _arg(i, default, cast):
    return cast(sys.argv[i]) if len(sys.argv) > i else default

TIMEFRAME       = _arg(1, '1d', str)
FEE             = _arg(2, 0.001, float)   # set 0 to see the raw pattern edge
WICK_BODY_MULT  = _arg(3, 2.0, float)     # lower wick must be >= this * body
MAX_HOLD        = _arg(4, 5, int)         # time stop (bars)
WICK_RANGE_MIN  = 0.5     # lower wick must be >= this fraction of the whole range
UPPER_MAX_RANGE = 0.30    # upper wick must be <= this fraction of range (clean hammer)
REQUIRE_RED_BEFORE = True # hammer must reject a prior down candle
MAX_SLOTS       = 5       # max concurrent positions (equal weight 1/MAX_SLOTS)
INITIAL_CAPITAL = 10000
_BARS = {'1d':365,'4h':2190,'1h':8760}
BPY = _BARS.get(TIMEFRAME, 365)

def load(sym):
    fn = f"data_{sym}USDT_{TIMEFRAME}.csv"
    if not os.path.exists(fn):
        return None
    df = pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')
    return df[['Open','High','Low','Close']]

def candle_parts(o, h, l, c):
    rng = h - l
    body = abs(c - o)
    lw = min(o, c) - l
    uw = h - max(o, c)
    return rng, body, lw, uw

def is_hammer(o, h, l, c):
    rng, body, lw, uw = candle_parts(o, h, l, c)
    if rng <= 0:
        return False
    return (lw >= WICK_BODY_MULT * max(body, 1e-12) and
            lw >= WICK_RANGE_MIN * rng and
            uw <= UPPER_MAX_RANGE * rng and
            c >= o)                       # closed green (buyers won)

def is_shooting_star(o, h, l, c):
    rng, body, lw, uw = candle_parts(o, h, l, c)
    if rng <= 0:
        return False
    return (uw >= WICK_BODY_MULT * max(body, 1e-12) and
            uw >= WICK_RANGE_MIN * rng and
            lw <= UPPER_MAX_RANGE * rng)

# -------- load panel of OHLC, aligned on a common index --------
data = {s: load(s) for s in UNIVERSE}
data = {s: d for s, d in data.items() if d is not None and len(d) > MAX_HOLD + 5}
idx = sorted(set().union(*[d.index for d in data.values()]))
idx = pd.DatetimeIndex(idx)
O = pd.DataFrame({s: d['Open']  for s, d in data.items()}).reindex(idx)
H = pd.DataFrame({s: d['High']  for s, d in data.items()}).reindex(idx)
L = pd.DataFrame({s: d['Low']   for s, d in data.items()}).reindex(idx)
C = pd.DataFrame({s: d['Close'] for s, d in data.items()}).reindex(idx)
rets = C.pct_change()
coins = list(data.keys())

# -------- backtest --------
capital = float(INITIAL_CAPITAL)
positions = {}          # coin -> dict(entry_price, stop, days)
equity = pd.Series(np.nan, index=idx)
trades = []
w_slot = 1.0 / MAX_SLOTS

for i in range(len(idx)):
    d = idx[i]
    # 1) accrue today's return on positions held coming into today
    if i > 0 and positions:
        port_r = 0.0
        for cn in positions:
            r = rets[cn].iloc[i]
            port_r += w_slot * (0.0 if pd.isna(r) else float(r))
        capital *= (1 + port_r)

    # 2) manage open positions at today's close (decided now, act now -> next bar)
    for cn in list(positions.keys()):
        p = positions[cn]
        o, h, l, c = O[cn].iloc[i], H[cn].iloc[i], L[cn].iloc[i], C[cn].iloc[i]
        if any(pd.isna(x) for x in (o, h, l, c)):
            continue
        p['days'] += 1
        exit_reason = None
        if c < p['stop']:
            exit_reason = 'stop (close<low)'
        elif is_shooting_star(o, h, l, c):
            exit_reason = 'shooting star'
        elif p['days'] >= MAX_HOLD:
            exit_reason = 'time stop'
        if exit_reason:
            capital -= FEE * w_slot * capital
            trades.append({'coin': cn, 'entry_date': p['entry_date'], 'exit_date': d,
                           'entry_price': p['entry_price'], 'exit_price': float(c),
                           'move_%': round((c / p['entry_price'] - 1) * 100, 2),
                           'days': p['days'], 'exit_reason': exit_reason})
            del positions[cn]

    # 3) new entries: hammers, if we have a free slot
    if i >= 2:
        for cn in coins:
            if cn in positions or len(positions) >= MAX_SLOTS:
                continue
            o, h, l, c = O[cn].iloc[i], H[cn].iloc[i], L[cn].iloc[i], C[cn].iloc[i]
            if any(pd.isna(x) for x in (o, h, l, c)):
                continue
            if REQUIRE_RED_BEFORE and not (C[cn].iloc[i-1] < O[cn].iloc[i-1]):
                continue
            if is_hammer(o, h, l, c):
                capital -= FEE * w_slot * capital
                positions[cn] = {'entry_price': float(c), 'stop': float(l),
                                 'days': 0, 'entry_date': d}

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

print("=" * 70)
print(f"WICK REVERSAL  |  {TIMEFRAME}  |  {len(coins)} coins  |  hammer entry, "
      f"stop/star/time exit  |  fee {FEE*100:.2f}%")
print(f"  wick>={WICK_BODY_MULT}xbody & >={WICK_RANGE_MIN*100:.0f}% range | "
      f"maxhold {MAX_HOLD} | slots {MAX_SLOTS} | red-before={REQUIRE_RED_BEFORE}")
print("=" * 70)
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
          f"avg move {tr['move_%'].mean():+.2f}% | avg hold {tr['days'].mean():.1f} bars | "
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
