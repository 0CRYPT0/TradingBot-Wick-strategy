"""
SEASONAL LONG — trade the calendar, not indicators.
Hold an equal-weight basket of the universe ONLY on historically-strong days/hours,
flat otherwise. Calendar is known in advance => no lookahead. Fees on every switch.

Honesty check: stats split TRAIN (<=2023-12) vs TEST (>=2024-01). A real effect
should survive out-of-sample; an overfit one won't.
"""
import pandas as pd, numpy as np, os, sys

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
FEE = 0.001
INITIAL = 10000
# good days chosen from the exploration: Wed(2), Fri(4), Sat(5)  (+ Mon mildly)
GOOD_DOW = set(int(x) for x in (sys.argv[1].split(',') if len(sys.argv) > 1 else ['2','4','5']))

# build equal-weight basket daily return
cols = {}
for s in UNIVERSE:
    fn = f"data_{s}USDT_1d.csv"
    if os.path.exists(fn):
        cols[s] = pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close']
panel = pd.DataFrame(cols).sort_index()
panel = panel[~panel.index.duplicated()]
rets = panel.pct_change()
basket = rets.mean(axis=1)                       # equal-weight basket daily return
idx = basket.index

def run(good_dow):
    cap = INITIAL; weight = 0.0
    eq = pd.Series(np.nan, index=idx)
    for i in range(len(idx)):
        d = idx[i]
        # position for today was set knowing today's weekday (deterministic, no lookahead)
        tgt = 1.0 if d.dayofweek in good_dow else 0.0
        if i > 0 and weight > 0:
            r = basket.iloc[i]; cap *= (1 + weight * (0.0 if pd.isna(r) else r))
        if tgt != weight:
            cap -= FEE * abs(tgt - weight) * cap
            weight = tgt
        eq.iloc[i] = cap
    return eq

def stats(eq):
    eq = eq.dropna()
    if len(eq) < 5: return None
    yrs = (eq.index[-1]-eq.index[0]).days/365.25
    cagr = (eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1
    dd = (1-eq/eq.cummax()).max()*100
    r = eq.pct_change().dropna(); sh = r.mean()/r.std()*np.sqrt(365) if r.std()>0 else 0
    return cagr*100, dd, sh, eq.iloc[-1]/eq.iloc[0]

# buy & hold basket for reference
def bh(seg):
    e = INITIAL*(1+basket.reindex(seg).fillna(0)).cumprod(); return e

split = pd.Timestamp('2024-01-01')
eq = run(GOOD_DOW)
days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
print(f"SEASONAL LONG  | good days: {sorted(GOOD_DOW)} = {[days[x] for x in sorted(GOOD_DOW)]} | fee {FEE*100:.2f}%")
print("="*64)
for label, lo, hi in [("FULL  2020-2026", idx.min(), idx.max()),
                      ("TRAIN 2020-2023", idx.min(), split),
                      ("TEST  2024-2026", split, idx.max())]:
    seg = eq[(eq.index>=lo)&(eq.index<hi if 'TRAIN' in label else eq.index<=hi)]
    st = stats(seg)
    bhe = bh(panel.loc[(panel.index>=lo)&(panel.index<=hi)].index); bst = stats(bhe)
    if st and bst:
        print(f"{label}:  CAGR {st[0]:>6.1f}%  DD {st[1]:>5.1f}%  Sharpe {st[2]:>5.2f}  x{st[3]:>5.2f}    "
              f"| basket B&H CAGR {bst[0]:>6.1f}% Sharpe {bst[2]:>4.2f}")

# also show every single day-of-week alone (long only that weekday) — train vs test
print("\nEach weekday alone (long only that day)   TRAIN CAGR / TEST CAGR:")
for dw in range(7):
    e = run({dw})
    tr = stats(e[e.index < split]); te = stats(e[e.index >= split])
    print(f"  {days[dw]}:  train {tr[0]:>6.1f}%   test {te[0]:>6.1f}%   (train Sharpe {tr[2]:.2f})")
