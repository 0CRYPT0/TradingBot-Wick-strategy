"""Goal: even out month-to-month returns within a year (minimize monthly dispersion).
Overlay = strategy-level realized-vol targeting on top of the top-1 rotation.
Each day, scale the whole book by (target_daily_vol / strategy's own trailing vol),
computed only from returns through yesterday (no lookahead)."""
import pandas as pd, numpy as np, os

BASE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
        'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
LOOKBACK, GATE_SMA, VOL_WINDOW = 21, 60, 30
TARGET_VOL, MAX_LEVERAGE, FEE = 0.60, 1.0, 0.001
INITIAL_CAPITAL, BARS_PER_YEAR = 10000, 365

def load(s):
    fn=f"data_{s}USDT_1d.csv"
    return pd.read_csv(fn,parse_dates=['timestamp']).set_index('timestamp')['Close'] if os.path.exists(fn) else None
def panel_for(coins):
    cols={s:load(s) for s in coins if load(s) is not None and len(load(s))>LOOKBACK+5}
    p=pd.DataFrame(cols).sort_index(); return p[~p.index.duplicated()]

def run(panel, strat_vol_target=None, vlb=20, lev_cap=1.0):
    """strat_vol_target: annualized target vol for the WHOLE strategy. If set, the
       coin position is scaled by target/trailing_strategy_vol (capped at lev_cap).
       vlb: lookback (days) for the strategy realized-vol estimate."""
    dates=panel.index; rets=panel.pct_change(); btc=panel['BTC']
    warm=max(LOOKBACK,VOL_WINDOW,GATE_SMA)+1
    cap=float(INITIAL_CAPITAL); coin=None; weight=0.0
    eq=pd.Series(np.nan,index=dates)
    strat_ret=[]                       # realized daily strategy returns (post-scaling)
    for i in range(len(dates)):
        # earn on yesterday's position
        if i>0 and coin is not None:
            r=rets[coin].iloc[i]; r=0.0 if pd.isna(r) else float(r)
            dret=weight*r
        else:
            dret=0.0
        cap*=(1+dret)
        if i>0: strat_ret.append(dret)

        target=None
        if i>=warm and btc.iloc[i]>btc.iloc[i-GATE_SMA:i].mean():
            mom=panel.iloc[i]/panel.iloc[i-LOOKBACK]-1
            mom=mom[panel.iloc[i].notna()&panel.iloc[i-LOOKBACK].notna()].dropna(); mom=mom[mom>0]
            if len(mom): target=mom.idxmax()

        nw=0.0
        if target is not None:
            v=rets[target].iloc[i-VOL_WINDOW:i].std()*np.sqrt(BARS_PER_YEAR)
            nw=MAX_LEVERAGE if v<=1e-9 else min(MAX_LEVERAGE,TARGET_VOL/v)
            # strategy-level vol overlay
            if strat_vol_target is not None and len(strat_ret)>=vlb:
                sv=np.std(strat_ret[-vlb:])*np.sqrt(BARS_PER_YEAR)
                scale=lev_cap if sv<=1e-9 else min(lev_cap, strat_vol_target/sv)
                nw*=scale
        if i>=warm:
            turn=abs(nw-weight) if target==coin else (weight+nw)
            cap-=FEE*turn*cap
            coin=target; weight=nw
        eq.iloc[i]=cap
    return eq

def metrics(eq):
    eq=eq.dropna()
    m=eq.resample('ME').last().pct_change().dropna()*100
    yrs=(eq.index[-1]-eq.index[0]).days/365.25
    cagr=(eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1
    dd=(1-eq/eq.cummax()).max()*100
    dr=eq.pct_change().dropna()
    sh=dr.mean()/dr.std()*np.sqrt(BARS_PER_YEAR)
    # within-year monthly dispersion: avg of each year's monthly std
    mm=pd.DataFrame({'r':m}); mm['y']=mm.index.year
    wy_std=mm.groupby('y')['r'].std().mean()
    pos=m[m>0].sum()
    best1=m.max()/pos*100 if pos>0 else 0
    return dict(final=eq.iloc[-1],cagr=cagr*100,dd=dd,mar=cagr*100/dd,sh=sh,
                mstd=m.std(),wystd=wy_std,posM=(m>0).mean()*100,
                worst=m.min(),best=m.max(),best1=best1)

panel=panel_for(BASE)
configs=[
    ("BASELINE (no overlay)",  dict()),
    ("svol 0.40 lb20",         dict(strat_vol_target=0.40,vlb=20)),
    ("svol 0.60 lb20",         dict(strat_vol_target=0.60,vlb=20)),
    ("svol 0.80 lb20",         dict(strat_vol_target=0.80,vlb=20)),
    ("svol 0.60 lb10",         dict(strat_vol_target=0.60,vlb=10)),
    ("svol 0.60 lb40",         dict(strat_vol_target=0.60,vlb=40)),
    ("svol 0.80 lb20 cap1.5",  dict(strat_vol_target=0.80,vlb=20,lev_cap=1.5)),
    ("svol 1.0 lb20 cap2",     dict(strat_vol_target=1.0,vlb=20,lev_cap=2.0)),
]
hdr=f"{'config':<24}{'Final$':>11}{'CAGR':>6}{'DD':>6}{'MAR':>6}{'Shrp':>6}{'mStd':>6}{'inYrStd':>8}{'+mon%':>7}{'wstM':>6}{'bstM':>7}{'best1%':>8}"
print(hdr); print('-'*len(hdr))
for name,kw in configs:
    x=metrics(run(panel,**kw))
    print(f"{name:<24}{x['final']:>11,.0f}{x['cagr']:>6.0f}{x['dd']:>6.0f}{x['mar']:>6.2f}{x['sh']:>6.2f}"
          f"{x['mstd']:>6.0f}{x['wystd']:>8.1f}{x['posM']:>7.0f}{x['worst']:>6.0f}{x['best']:>7.0f}{x['best1']:>8.0f}")
print("\ninYrStd = avg within-year monthly std (LOWER = more balanced months). best1% = share of all gains from single best month.")
