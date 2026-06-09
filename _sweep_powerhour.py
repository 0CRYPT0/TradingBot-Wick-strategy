"""
SWEEP the POWER-HOUR MOMENTUM strategy across all settings (fast numpy engine).
Same rules/mechanics as stra-power-hour.py, just vectorized so we can test
hundreds of parameter combos and rank them. No lookahead (avg-range shifted,
signal on closed bar, earn next bar). Fees on every fill.
"""
import pandas as pd, numpy as np, os, itertools, time

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
TF = '1h'; FEE = 0.0005; INITIAL = 10000.0; RANGE_WIN = 24; BPY = 8760
POWER_DAYS = {2, 4, 5}                       # Wed, Fri, Sat

# ---- hour-set candidates (from _time_patterns t-stats) ----
HOUR_SETS = {
    'H2 {21,22}'        : {21, 22},
    'H4 {15,20,21,22}'  : {15, 20, 21, 22},
    'H6 {0,5,7,15,21,22}': {0, 5, 7, 15, 21, 22},
}

def load(sym):
    fn = f"data_{sym}USDT_{TF}.csv"
    if not os.path.exists(fn): return None
    df = pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')
    return df[['Open','High','Low','Close']]

data = {s: load(s) for s in UNIVERSE}
data = {s: d for s, d in data.items() if d is not None and len(d) > 60}
idx = pd.DatetimeIndex(sorted(set().union(*[d.index for d in data.values()])))
O = pd.DataFrame({s: d['Open']  for s, d in data.items()}).reindex(idx).values
H = pd.DataFrame({s: d['High']  for s, d in data.items()}).reindex(idx).values
L = pd.DataFrame({s: d['Low']   for s, d in data.items()}).reindex(idx).values
C = pd.DataFrame({s: d['Close'] for s, d in data.items()}).reindex(idx).values
R = pd.DataFrame(C).pct_change().values
AVG = pd.DataFrame(H - L).rolling(RANGE_WIN).mean().shift(1).values
hours = idx.hour.values; dows = idx.dayofweek.values
n, ncoins = C.shape
days_total = (idx[-1] - idx[0]).days / 365.25
print(f"{ncoins} coins, {n:,} bars, {idx[0].date()} -> {idx[-1].date()}")

RNG = H - L
BODY = np.abs(C - O)
GREEN = C > O; REDC = C < O
VALID = (RNG > 0) & (AVG > 0)
UPWICK = H - C            # distance close->high
DNWICK = C - L            # distance close->low

def backtest(bm, brm, ctm, hold, hour_set, use_days, slots):
    bull = VALID & GREEN & (BODY >= brm*RNG) & (UPWICK <= ctm*RNG) & (BODY >= bm*AVG)
    bear = VALID & REDC  & (BODY >= brm*RNG) & (DNWICK <= ctm*RNG) & (BODY >= bm*AVG)
    tmask = np.isin(hours, list(hour_set))
    if use_days: tmask &= np.isin(dows, list(POWER_DAYS))
    w = 1.0/slots
    capital = INITIAL
    eq = np.empty(n)
    pos = {}; stop = {}; entry = {}
    ntr = nwin = 0
    for i in range(n):
        if pos:
            pr = 0.0
            for c in pos:
                r = R[i, c]
                if r == r: pr += w*r          # r==r skips NaN
            capital *= (1 + pr)
            for c in list(pos):
                cl = C[i, c]
                if cl != cl: continue
                pos[c] += 1
                if cl < stop[c] or bear[i, c] or pos[c] >= hold:
                    capital -= FEE*w*capital
                    ntr += 1; nwin += (cl > entry[c])
                    del pos[c]
        if i >= RANGE_WIN and tmask[i] and len(pos) < slots:
            for c in range(ncoins):
                if len(pos) >= slots: break
                if c in pos: continue
                if bull[i, c]:
                    capital -= FEE*w*capital
                    pos[c] = 0; stop[c] = L[i, c]; entry[c] = C[i, c]
        eq[i] = capital
    return eq, ntr, nwin

def metrics(eq):
    cagr = (eq[-1]/eq[0])**(1/days_total) - 1
    peak = np.maximum.accumulate(eq)
    dd = (1 - eq/peak).max()*100
    r = np.diff(eq)/eq[:-1]
    sh = r.mean()/r.std()*np.sqrt(BPY) if r.std() > 0 else 0
    return cagr*100, dd, (cagr*100/dd if dd else 0), sh, eq[-1]

grid = list(itertools.product(
    [1.0, 1.3, 1.6, 2.0],            # body_mult (expansion vs avg range)
    [0.55, 0.65, 0.75],              # body_range_min (full-body %)
    [0.20],                          # close_top_max
    [3, 6, 9, 12],                   # hold (bars)
    list(HOUR_SETS.items()),         # hour set
    [0, 1],                          # use_days
    [3, 5, 8],                       # slots
))
print(f"testing {len(grid)} combos...\n")
t0 = time.time(); rows = []
for k, (bm, brm, ctm, hold, (hname, hset), ud, slots) in enumerate(grid):
    eq, ntr, nwin = backtest(bm, brm, ctm, hold, hset, ud, slots)
    cagr, dd, mar, sh, fin = metrics(eq)
    rows.append(dict(bm=bm, brm=brm, hold=hold, hours=hname, days=ud, slots=slots,
                     trades=ntr, win=round(nwin/ntr*100,1) if ntr else 0,
                     CAGR=round(cagr,1), DD=round(dd,1), MAR=round(mar,2),
                     Sharpe=round(sh,2), final=round(fin)))
    if (k+1) % 100 == 0: print(f"  {k+1}/{len(grid)}  ({time.time()-t0:.0f}s)")

df = pd.DataFrame(rows)
df = df[df.trades >= 200]            # drop low-trade flukes
pd.set_option('display.width', 200, 'display.max_columns', 20)
print(f"\n{len(df)} combos with >=200 trades. Done in {time.time()-t0:.0f}s.\n")
print("="*100); print("TOP 15 by MAR (CAGR / max-drawdown — risk-adjusted):"); print("="*100)
print(df.sort_values('MAR', ascending=False).head(15).to_string(index=False))
print("\n" + "="*100); print("TOP 15 by Sharpe (smoothness):"); print("="*100)
print(df.sort_values('Sharpe', ascending=False).head(15).to_string(index=False))
print("\n" + "="*100); print("TOP 10 by CAGR (raw return):"); print("="*100)
print(df.sort_values('CAGR', ascending=False).head(10).to_string(index=False))
df.to_csv("powerhour_sweep.csv", index=False)
print("\nsaved powerhour_sweep.csv")
