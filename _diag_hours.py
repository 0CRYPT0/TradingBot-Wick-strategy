"""
Diagnose: has the HOUR-OF-DAY edge decayed or SHIFTED in recent years?
Compare mean hourly return + t-stat per hour across periods.
"""
import pandas as pd, numpy as np, os

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
TF='1h'
frames=[]
for s in UNIVERSE:
    fn=f"data_{s}USDT_{TF}.csv"
    if not os.path.exists(fn): continue
    df=pd.read_csv(fn,parse_dates=['timestamp']).set_index('timestamp')
    df['ret']=df['Close'].pct_change()
    frames.append(df[['ret']])
big=pd.concat(frames).dropna()
big['hour']=big.index.hour

def tstat(x):
    x=x.values
    return x.mean()/(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>2 and x.std()>0 else 0

periods={
    'ALL 2020-26':(None,None),
    '2020-2022'  :('2020-01-01','2022-12-31'),
    '2023-2024'  :('2023-01-01','2024-12-31'),
    '2025-2026'  :('2025-01-01','2026-12-31'),
}
tabs={}
for name,(lo,hi) in periods.items():
    seg=big if lo is None else big[(big.index>=lo)&(big.index<=hi)]
    g=seg.groupby('hour')['ret']
    tabs[name]=pd.DataFrame({'bp':g.mean()*1e4,'t':g.apply(tstat)})

print("Mean hourly return in basis points (t-stat) by period:\n")
print(f"{'hr':>3}"+"".join(f"{n:>22}" for n in periods))
for h in range(24):
    row=f"{h:>3}"
    for n in periods:
        bp=tabs[n]['bp'][h]; t=tabs[n]['t'][h]
        mark='*' if abs(t)>=3 else ' '
        row+=f"{bp:>14.1f}bp t{t:>5.1f}{mark}"
    print(row)

print("\nPower hours used by Config A: {0,5,7,15,21,22}")
for n in periods:
    ph=[0,5,7,15,21,22]
    sub=tabs[n].loc[ph]
    print(f"  {n:>12}: mean over those hours = {sub['bp'].mean():+.2f}bp,  "
          f"avg |t| = {sub['t'].abs().mean():.2f}")
