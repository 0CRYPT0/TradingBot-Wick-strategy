"""
HARDENING STEP 1 — overfitting audit of the rotation.
Sweep GATE_SMA x LOOKBACK. For each, report full-period MAR, and TRAIN(<2024)
vs TEST(>=2024) CAGR. Robust edge = a smooth plateau that survives out-of-sample.
Fragile/overfit edge = an isolated spike that collapses on TEST.
"""
import pandas as pd, numpy as np, os

BASE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
        'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
VOL_WINDOW, TARGET_VOL, MAX_LEV, FEE = 30, 0.60, 1.0, 0.001
INITIAL, BPY = 10000, 365
SPLIT = pd.Timestamp('2024-01-01')

cols = {}
for s in BASE:
    fn = f"data_{s}USDT_1d.csv"
    if os.path.exists(fn):
        cols[s] = pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close']
panel = pd.DataFrame(cols).sort_index(); panel = panel[~panel.index.duplicated()]
rets = panel.pct_change(); btc = panel['BTC']; dates = panel.index

def run(lookback, gate):
    warm = max(lookback, VOL_WINDOW, gate) + 1
    cap = float(INITIAL); coin=None; w=0.0
    eq = pd.Series(np.nan, index=dates)
    for i in range(len(dates)):
        if i>0 and coin is not None:
            r = rets[coin].iloc[i]; cap *= (1 + w*(0.0 if pd.isna(r) else float(r)))
        target=None
        if i>=warm and btc.iloc[i] > btc.iloc[i-gate:i].mean():
            mom = panel.iloc[i]/panel.iloc[i-lookback]-1
            mom = mom[panel.iloc[i].notna() & panel.iloc[i-lookback].notna()].dropna()
            mom = mom[mom>0]
            if len(mom): target = mom.idxmax()
        nw=0.0
        if target is not None:
            v = rets[target].iloc[i-VOL_WINDOW:i].std()*np.sqrt(BPY)
            nw = MAX_LEV if v<=1e-9 else min(MAX_LEV, TARGET_VOL/v)
        if i>=warm:
            turn = abs(nw-w) if target==coin else (w+nw)
            cap -= FEE*turn*cap
            coin=target; w=nw
        eq.iloc[i]=cap
    return eq

def cagr(eq):
    eq=eq.dropna()
    if len(eq)<5 or eq.iloc[0]<=0: return 0.0
    yrs=(eq.index[-1]-eq.index[0]).days/365.25
    return ((eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1)*100
def mar(eq):
    eq=eq.dropna(); c=cagr(eq); dd=(1-eq/eq.cummax()).max()*100
    return c/dd if dd else 0

GATES = [30,40,50,60,90,120,150]
LBS   = [10,14,21,28,40]

print("FULL-PERIOD MAR  (rows=lookback, cols=gate)   — look for a smooth high plateau")
print("LB\\gate " + "".join(f"{g:>7}" for g in GATES))
for lb in LBS:
    row=""
    for g in GATES:
        row += f"{mar(run(lb,g)):>7.2f}"
    print(f"{lb:>5}  {row}")

print("\nTRAIN CAGR% (2020-2023)   — cols=gate")
print("LB\\gate " + "".join(f"{g:>7}" for g in GATES))
trains={}
for lb in LBS:
    row=""
    for g in GATES:
        e=run(lb,g); c=cagr(e[e.index<SPLIT]); trains[(lb,g)]=c; row+=f"{c:>7.0f}"
    print(f"{lb:>5}  {row}")

print("\nTEST CAGR% (2024-2026, OUT-OF-SAMPLE)   — does the edge survive?")
print("LB\\gate " + "".join(f"{g:>7}" for g in GATES))
tests={}
for lb in LBS:
    row=""
    for g in GATES:
        e=run(lb,g); c=cagr(e[e.index>=SPLIT]); tests[(lb,g)]=c; row+=f"{c:>7.0f}"
    print(f"{lb:>5}  {row}")

# summary: how often does TEST stay positive across the grid?
allp = [tests[k] for k in tests]
print(f"\nAcross all {len(allp)} param combos:  TEST positive in {sum(c>0 for c in allp)}/{len(allp)}  "
      f"| median TEST CAGR {np.median(allp):.0f}%  | worst {min(allp):.0f}%  best {max(allp):.0f}%")
btc_test = cagr((INITIAL*(1+rets['BTC'].fillna(0)).cumprod())[dates>=SPLIT])
print(f"(BTC hold TEST CAGR for reference: {btc_test:.0f}%)")
