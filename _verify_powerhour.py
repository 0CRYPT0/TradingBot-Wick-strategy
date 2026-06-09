"""
Verify the top sweep configs YEAR BY YEAR (robustness / no-curve-fit check).
Same numpy engine + no-lookahead rules as stra-power-hour / _sweep_powerhour.
"""
import pandas as pd, numpy as np, os

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
TF='1h'; FEE=0.0005; INITIAL=10000.0; RANGE_WIN=24; BPY=8760; POWER_DAYS={2,4,5}

def load(s):
    fn=f"data_{s}USDT_{TF}.csv"
    if not os.path.exists(fn): return None
    return pd.read_csv(fn,parse_dates=['timestamp']).set_index('timestamp')[['Open','High','Low','Close']]
data={s:load(s) for s in UNIVERSE}; data={s:d for s,d in data.items() if d is not None}
idx=pd.DatetimeIndex(sorted(set().union(*[d.index for d in data.values()])))
O=pd.DataFrame({s:d['Open'] for s,d in data.items()}).reindex(idx).values
H=pd.DataFrame({s:d['High'] for s,d in data.items()}).reindex(idx).values
L=pd.DataFrame({s:d['Low']  for s,d in data.items()}).reindex(idx).values
C=pd.DataFrame({s:d['Close']for s,d in data.items()}).reindex(idx).values
R=pd.DataFrame(C).pct_change().values
AVG=pd.DataFrame(H-L).rolling(RANGE_WIN).mean().shift(1).values
hours=idx.hour.values; dows=idx.dayofweek.values; n,ncoins=C.shape
RNG=H-L; BODY=np.abs(C-O); GREEN=C>O; REDC=C<O; VALID=(RNG>0)&(AVG>0)
UPW=H-C; DNW=C-L

def run(bm,brm,ctm,hold,hset,ud,slots):
    bull=VALID&GREEN&(BODY>=brm*RNG)&(UPW<=ctm*RNG)&(BODY>=bm*AVG)
    bear=VALID&REDC &(BODY>=brm*RNG)&(DNW<=ctm*RNG)&(BODY>=bm*AVG)
    tmask=np.isin(hours,list(hset))
    if ud: tmask&=np.isin(dows,list(POWER_DAYS))
    w=1.0/slots; cap=INITIAL; eq=np.empty(n); pos={};stop={};entry={}
    for i in range(n):
        if pos:
            pr=0.0
            for c in pos:
                r=R[i,c]
                if r==r: pr+=w*r
            cap*=(1+pr)
            for c in list(pos):
                cl=C[i,c]
                if cl!=cl: continue
                pos[c]+=1
                if cl<stop[c] or bear[i,c] or pos[c]>=hold:
                    cap-=FEE*w*cap; del pos[c]
        if i>=RANGE_WIN and tmask[i] and len(pos)<slots:
            for c in range(ncoins):
                if len(pos)>=slots: break
                if c in pos: continue
                if bull[i,c]:
                    cap-=FEE*w*cap; pos[c]=0; stop[c]=L[i,c]; entry[c]=C[i,c]
        eq[i]=cap
    return pd.Series(eq,index=idx)

def report(name,eq):
    e=eq.dropna()
    yrs=(e.index[-1]-e.index[0]).days/365.25
    cagr=(e.iloc[-1]/e.iloc[0])**(1/yrs)-1
    dd=(1-e/e.cummax()).max()*100
    r=e.pct_change().dropna(); sh=r.mean()/r.std()*np.sqrt(BPY)
    print(f"\n{'='*70}\n{name}\n{'='*70}")
    print(f"  CAGR {cagr*100:5.1f}% | MaxDD {dd:4.1f}% | MAR {cagr*100/dd:4.2f} | "
          f"Sharpe {sh:4.2f} | final ${e.iloc[-1]:,.0f}")
    yr=e.groupby(e.index.year).apply(lambda s:(s.iloc[-1]/s.iloc[0]-1)*100)
    # first year uses INITIAL as base
    yr.iloc[0]=(e[e.index.year==e.index[0].year].iloc[-1]/INITIAL-1)*100
    print("  Yearly %: "+"  ".join(f"{int(y)}:{v:+.0f}" for y,v in yr.items()))
    pos_years=(yr>0).sum()
    print(f"  -> {pos_years}/{len(yr)} years positive")

btc=pd.Series(INITIAL*(1+pd.DataFrame(C)[0].pct_change().fillna(0)).cumprod().values,index=idx)
report("BTC buy & hold (benchmark)",btc)
report("A  best MAR : bm1.6 body0.55 hold12 H6{0,5,7,15,21,22} days=off slots3",
       run(1.6,0.55,0.20,12,{0,5,7,15,21,22},0,3))
report("B  smoothest: bm1.3 body0.55 hold12 H4{15,20,21,22} days=off slots5",
       run(1.3,0.55,0.20,12,{15,20,21,22},0,5))
report("C  balanced : bm1.3 body0.55 hold12 H4{15,20,21,22} days=off slots8",
       run(1.3,0.55,0.20,12,{15,20,21,22},0,8))
