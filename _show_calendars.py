import pandas as pd, numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location("tn", "_experiment_topn.py")
tn = importlib.util.module_from_spec(spec)
# stop the module from running its __main__ block by guarding: it has no guard, so
# we exec only the defs we need by importing carefully.
sys.modules['tn'] = tn
# Instead of importing (which runs the print loop), re-declare minimal pieces here.
import os
BASE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
        'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
LOOKBACK, GATE_SMA, VOL_WINDOW = 21, 60, 30
MAX_LEVERAGE, FEE = 1.0, 0.001
INITIAL_CAPITAL, BARS_PER_YEAR = 10000, 365

def load(s):
    fn=f"data_{s}USDT_1d.csv"
    return pd.read_csv(fn,parse_dates=['timestamp']).set_index('timestamp')['Close'] if os.path.exists(fn) else None
def panel_for(coins):
    cols={s:load(s) for s in coins if load(s) is not None and len(load(s))>LOOKBACK+5}
    p=pd.DataFrame(cols).sort_index(); return p[~p.index.duplicated()]

def run(panel, topn, tv):
    dates=panel.index; rets=panel.pct_change(); btc=panel['BTC']
    warm=max(LOOKBACK,VOL_WINDOW,GATE_SMA)+1
    cap=float(INITIAL_CAPITAL); cur={}; eq=pd.Series(np.nan,index=dates)
    for i in range(len(dates)):
        if i>0 and cur:
            d=sum(w*(0.0 if pd.isna(rets[c].iloc[i]) else float(rets[c].iloc[i])) for c,w in cur.items())
            cap*=(1+d)
        tw={}
        if i>=warm and btc.iloc[i]>btc.iloc[i-GATE_SMA:i].mean():
            mom=panel.iloc[i]/panel.iloc[i-LOOKBACK]-1
            mom=mom[panel.iloc[i].notna()&panel.iloc[i-LOOKBACK].notna()].dropna(); mom=mom[mom>0]
            for c in mom.sort_values(ascending=False).index[:topn]:
                v=rets[c].iloc[i-VOL_WINDOW:i].std()*np.sqrt(BARS_PER_YEAR)
                tw[c]=(MAX_LEVERAGE if v<=1e-9 else min(MAX_LEVERAGE,tv/v))/topn
        if i>=warm:
            allc=set(cur)|set(tw)
            cap-=FEE*sum(abs(tw.get(c,0.0)-cur.get(c,0.0)) for c in allc)*cap
            cur=tw
        eq.iloc[i]=cap
    return eq

def cal(eq,label):
    eq=eq.dropna(); mret=eq.resample('ME').last().pct_change()
    mret.iloc[0]=eq.resample('ME').last().iloc[0]/INITIAL_CAPITAL-1
    df=pd.DataFrame({'r':mret*100}); df['y']=df.index.year; df['m']=df.index.month
    piv=df.pivot_table(index='y',columns='m',values='r')
    mon=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    print(f"\n=== {label} ===")
    print("year "+"".join(f"{x:>7}" for x in mon)+f"{'YEAR':>8}")
    for y,row in piv.iterrows():
        cells,mult="",1.0
        for k in range(1,13):
            v=row.get(k,np.nan)
            cells+=f"{v:>7.1f}" if pd.notna(v) else f"{'.':>7}"
            if pd.notna(v): mult*=1+v/100
        print(f"{y} {cells}{(mult-1)*100:>7.0f}%")

panel=panel_for(BASE)
cal(run(panel,1,0.6),"top-1 tv0.6  BASELINE")
cal(run(panel,3,0.6),"top-3 tv0.6  (smoothest)")
cal(run(panel,3,0.9),"top-3 tv0.9  (balanced, same return)")
