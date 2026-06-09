"""
LIQUIDITY SWEEP REVERSAL  (price-action only; "stop-hunt" reversal)
===================================================================
Long entry when a bar SWEEPS a prior swing low (new low that grabs stops) but
RECLAIMS it by the close (the breakdown was a trap, leaving a wick below structure).
Cut fast if the sweep low breaks; let winners run on a trailing structural stop.

Pure OHLC. Volume is an OPTIONAL confirmation (raw data, not a TA indicator) and is
clearly toggled so you can see the pattern's edge with and without it.
No lookahead: swing levels use bars BEFORE today; entry earns from the NEXT bar.
"""
import pandas as pd, numpy as np, os, sys

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']

def _arg(i, d, c): return c(sys.argv[i]) if len(sys.argv) > i else d
TIMEFRAME = _arg(1, '1d', str)
FEE       = _arg(2, 0.001, float)
SWING     = _arg(3, 10, int)     # lookback that defines the prior swing low
TRAIL     = _arg(4, 3, int)      # trailing exit: close below low of last TRAIL bars
MAX_HOLD  = _arg(5, 20, int)     # hard time cap
VOL_MULT  = _arg(6, 0.0, float)  # 0=off; else require sweep-bar vol >= VOL_MULT*avg
MAX_SLOTS = 5
_BARS = {'1d':365,'4h':2190,'1h':8760}; BPY = _BARS.get(TIMEFRAME, 365)
INITIAL_CAPITAL = 10000

def load(s):
    fn = f"data_{s}USDT_{TIMEFRAME}.csv"
    if not os.path.exists(fn): return None
    return pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')[['Open','High','Low','Close','Volume']]

data = {s: load(s) for s in UNIVERSE}
data = {s: d for s, d in data.items() if d is not None and len(d) > SWING + MAX_HOLD + 5}
idx = pd.DatetimeIndex(sorted(set().union(*[d.index for d in data.values()])))
O = pd.DataFrame({s:d['Open']   for s,d in data.items()}).reindex(idx)
H = pd.DataFrame({s:d['High']   for s,d in data.items()}).reindex(idx)
L = pd.DataFrame({s:d['Low']    for s,d in data.items()}).reindex(idx)
C = pd.DataFrame({s:d['Close']  for s,d in data.items()}).reindex(idx)
V = pd.DataFrame({s:d['Volume'] for s,d in data.items()}).reindex(idx)
rets = C.pct_change()
coins = list(data.keys())

capital = float(INITIAL_CAPITAL)
positions = {}
equity = pd.Series(np.nan, index=idx)
trades = []
w = 1.0 / MAX_SLOTS

for i in range(len(idx)):
    d = idx[i]
    if i > 0 and positions:
        pr = sum(w * (0.0 if pd.isna(rets[cn].iloc[i]) else float(rets[cn].iloc[i])) for cn in positions)
        capital *= (1 + pr)

    # manage open positions
    for cn in list(positions.keys()):
        p = positions[cn]; p['days'] += 1
        c = C[cn].iloc[i]
        if pd.isna(c): continue
        trail_lvl = L[cn].iloc[i-TRAIL:i].min()
        reason = None
        if c < p['stop']:                 reason = 'stop (sweep low broke)'
        elif c < trail_lvl:               reason = 'trail (lost structure)'
        elif p['days'] >= MAX_HOLD:       reason = 'time cap'
        if reason:
            capital -= FEE * w * capital
            trades.append({'coin':cn,'entry_date':p['entry_date'],'exit_date':d,
                           'move_%':round((c/p['entry_price']-1)*100,2),'days':p['days'],'reason':reason})
            del positions[cn]

    # new entries: sweep + reclaim of the prior swing low
    if i >= SWING + 1:
        for cn in coins:
            if cn in positions or len(positions) >= MAX_SLOTS: continue
            o,h,l,c = O[cn].iloc[i],H[cn].iloc[i],L[cn].iloc[i],C[cn].iloc[i]
            if any(pd.isna(x) for x in (o,h,l,c)): continue
            prior_low = L[cn].iloc[i-SWING:i].min()       # swing low BEFORE today
            if pd.isna(prior_low): continue
            swept   = l < prior_low                        # poked below -> grabbed liquidity
            reclaim = c > prior_low                        # but closed back above -> trap
            if not (swept and reclaim and c > o): continue
            if VOL_MULT > 0:
                avgv = V[cn].iloc[i-SWING:i].mean()
                if pd.isna(avgv) or V[cn].iloc[i] < VOL_MULT * avgv: continue
            capital -= FEE * w * capital
            positions[cn] = {'entry_price':float(c),'stop':float(l),'days':0,'entry_date':d}

    equity.iloc[i] = capital

def stats(eq):
    eq = eq.dropna(); yrs = (eq.index[-1]-eq.index[0]).days/365.25
    cagr = (eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1
    dd = (1-eq/eq.cummax()).max()*100
    r = eq.pct_change().dropna(); sh = r.mean()/r.std()*np.sqrt(BPY) if r.std()>0 else 0
    return cagr*100, dd, (cagr*100/dd if dd else 0), sh, eq.iloc[-1]

tr = pd.DataFrame(trades)
cagr,dd,mar,sh,fin = stats(equity)
btc = INITIAL_CAPITAL*(1+rets['BTC'].fillna(0)).cumprod(); bc,bd,bm,bsh,bfin = stats(btc)
print("="*68)
print(f"LIQUIDITY SWEEP REVERSAL | {TIMEFRAME} | fee {FEE*100:.2f}% | swing {SWING} "
      f"trail {TRAIL} maxhold {MAX_HOLD} vol x{VOL_MULT}")
print("="*68)
print(f"{'':<14}{'STRATEGY':>13}{'BTC hold':>13}")
print(f"{'Final $':<14}{fin:>13,.0f}{bfin:>13,.0f}")
print(f"{'CAGR':<14}{cagr:>12.1f}%{bc:>12.1f}%")
print(f"{'Max DD':<14}{dd:>12.1f}%{bd:>12.1f}%")
print(f"{'MAR':<14}{mar:>13.2f}{bm:>13.2f}")
print(f"{'Sharpe':<14}{sh:>13.2f}{bsh:>13.2f}")
if len(tr):
    wins = tr[tr['move_%']>0]
    pf = wins['move_%'].sum()/abs(tr[tr['move_%']<=0]['move_%'].sum() or 1)
    print(f"\nTrades {len(tr)} | win {len(wins)/len(tr)*100:.0f}% | avg move {tr['move_%'].mean():+.2f}% | "
          f"best {tr['move_%'].max():+.0f}% | avg hold {tr['days'].mean():.1f} | PF {pf:.2f}")
    print("exits:", dict(tr['reason'].value_counts()))
eq = equity.dropna(); mret = eq.resample('ME').last().pct_change()
mret.iloc[0] = eq.resample('ME').last().iloc[0]/INITIAL_CAPITAL-1
dfm = pd.DataFrame({'r':mret*100}); dfm['y']=dfm.index.year; dfm['m']=dfm.index.month
piv = dfm.pivot_table(index='y',columns='m',values='r')
mon=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
print("\nMONTHLY (%)"); print("year "+"".join(f"{x:>6}" for x in mon)+f"{'YEAR':>7}")
for y,row in piv.iterrows():
    cells,mult="",1.0
    for k in range(1,13):
        vv=row.get(k,np.nan); cells+=f"{vv:>6.0f}" if pd.notna(vv) else f"{'.':>6}"
        if pd.notna(vv): mult*=1+vv/100
    print(f"{y} {cells}{(mult-1)*100:>6.0f}%")
