"""
HARDENING STEP 2 — parameter ENSEMBLE.
Run several configs in the validated robust plateau (LB 14/21 x gate 60/90/120),
split capital equally, rebalance daily. No single parameter choice can sink you.
Compare blend vs the current single config (LB21/gate60). TRAIN/TEST split shown.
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

def daily_weights(lookback, gate):
    """Return a DataFrame of per-coin target weights each day for one config."""
    warm = max(lookback, VOL_WINDOW, gate) + 1
    W = pd.DataFrame(0.0, index=dates, columns=panel.columns)
    coin=None
    for i in range(len(dates)):
        target=None
        if i>=warm and btc.iloc[i] > btc.iloc[i-gate:i].mean():
            mom = panel.iloc[i]/panel.iloc[i-lookback]-1
            mom = mom[panel.iloc[i].notna() & panel.iloc[i-lookback].notna()].dropna()
            mom = mom[mom>0]
            if len(mom): target = mom.idxmax()
        if target is not None:
            v = rets[target].iloc[i-VOL_WINDOW:i].std()*np.sqrt(BPY)
            nw = MAX_LEV if v<=1e-9 else min(MAX_LEV, TARGET_VOL/v)
            W.iloc[i, W.columns.get_loc(target)] = nw
        coin=target
    return W

def equity_from_weights(W, svol=None, vlb=20):
    """Portfolio equity given a target-weight matrix (weights set at close i, earn i+1).
       Turnover fees on day-to-day change of the (summed) weight vector.
       svol: optional strategy-level realized-vol target overlay (scales whole book)."""
    cap=float(INITIAL); eq=pd.Series(np.nan,index=dates); prev=pd.Series(0.0,index=panel.columns)
    strat_ret=[]
    for i in range(len(dates)):
        w = W.iloc[i].copy()
        if i>0:
            r = rets.iloc[i].fillna(0.0)
            dret = float((prev*r).sum())
            cap *= (1 + dret)                       # earn on yesterday's weights
            strat_ret.append(dret)
        # overlay: scale today's target book by the strategy's own recent vol
        if svol is not None and len(strat_ret)>=vlb:
            sv = np.std(strat_ret[-vlb:])*np.sqrt(BPY)
            w = w * (1.0 if sv<=1e-9 else min(1.0, svol/sv))
        turn = float((w-prev).abs().sum())
        cap -= FEE*turn*cap
        prev = w
        eq.iloc[i]=cap
    return eq

# single config (current)
W_single = daily_weights(21, 60)

# ensemble: average the per-config weight matrices (equal capital split)
configs = [(14,60),(14,90),(14,120),(21,60),(21,90),(21,120)]
Ws = [daily_weights(lb,g) for lb,g in configs]
W_ens = sum(Ws)/len(Ws)

def stats(eq, lo=None, hi=None):
    e=eq.dropna()
    if lo is not None: e=e[(e.index>=lo)&(e.index<hi)] if hi is not None else e[e.index>=lo]
    if len(e)<5 or e.iloc[0]<=0: return None
    yrs=(e.index[-1]-e.index[0]).days/365.25
    cagr=(e.iloc[-1]/e.iloc[0])**(1/yrs)-1
    dd=(1-e/e.cummax()).max()*100
    r=e.pct_change().dropna(); sh=r.mean()/r.std()*np.sqrt(BPY) if r.std()>0 else 0
    return cagr*100, dd, (cagr*100/dd if dd else 0), sh, e.iloc[-1]/e.iloc[0]

eq_s = equity_from_weights(W_single)
eq_e = equity_from_weights(W_ens)
eq_eo = equity_from_weights(W_ens, svol=0.55)     # ensemble + mild vol overlay
btc_eq = INITIAL*(1+rets['BTC'].fillna(0)).cumprod()

def line(name, eq):
    f=stats(eq); tr=stats(eq,dates.min(),SPLIT); te=stats(eq,SPLIT)
    print(f"{name:<22} CAGR {f[0]:>6.1f}% DD {f[1]:>5.1f}% MAR {f[2]:>5.2f} Shrp {f[3]:>4.2f}"
          f"  | TRAIN {tr[0]:>5.0f}%  TEST {te[0]:>5.0f}% (DD {te[1]:.0f}%, Shrp {te[3]:.2f})")

print("HARDENING — single config vs robust ensemble (LB14/21 x gate60/90/120)")
print("="*92)
line("SINGLE LB21/gate60", eq_s)
line("ENSEMBLE (6 configs)", eq_e)
line("ENSEMBLE + vol0.55", eq_eo)
line("BTC hold", btc_eq)

# in-year monthly std (evenness) comparison
def monthly_even(eq):
    m=eq.dropna().resample('ME').last().pct_change().dropna()*100
    mm=pd.DataFrame({'r':m}); mm['y']=mm.index.year
    return mm.groupby('y')['r'].std().mean(), (m>0).mean()*100, m.min(), m.max()
for nm,eq in [("SINGLE",eq_s),("ENSEMBLE",eq_e),("ENS+vol",eq_eo)]:
    s=monthly_even(eq)
    print(f"  {nm:<10} in-year monthly std {s[0]:.1f} | +months {s[1]:.0f}% | worst {s[2]:.0f}% | best {s[3]:.0f}%")

# yearly + monthly calendar for the ensemble
def calendar(eq,label):
    eq=eq.dropna(); mret=eq.resample('ME').last().pct_change()
    mret.iloc[0]=eq.resample('ME').last().iloc[0]/INITIAL-1
    df=pd.DataFrame({'r':mret*100}); df['y']=df.index.year; df['m']=df.index.month
    piv=df.pivot_table(index='y',columns='m',values='r')
    mon=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    print(f"\n{label}  MONTHLY (%)"); print("year "+"".join(f"{x:>6}" for x in mon)+f"{'YEAR':>7}")
    for y,row in piv.iterrows():
        cells,mult="",1.0
        for k in range(1,13):
            v=row.get(k,np.nan); cells+=f"{v:>6.0f}" if pd.notna(v) else f"{'.':>6}"
            if pd.notna(v): mult*=1+v/100
        print(f"{y} {cells}{(mult-1)*100:>6.0f}%")
calendar(eq_s, "SINGLE  LB21/gate60 (current)")
calendar(eq_eo, "ENSEMBLE + vol overlay 0.55  (robust + even)")
