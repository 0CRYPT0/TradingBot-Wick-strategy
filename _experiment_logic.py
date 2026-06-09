"""NEW LOGIC ideas to remove the 'many losing months then one big month' pattern.
Each idea attacks the chop-bleed differently. Metrics focus on monthly evenness."""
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

def eff_ratio(series_window):
    """Kaufman efficiency ratio: |net move| / sum|daily move|. ~1 clean trend, ~0 chop."""
    arr=series_window.values
    net=abs(arr[-1]-arr[0])
    path=np.abs(np.diff(arr)).sum()
    return 0.0 if path<=1e-12 else net/path

def run(panel, mode='momentum', er_gate=None, er_win=21,
        breakout_win=55, trail=0.20, dip_win=3, svol=None, vlb=20):
    """mode: 'momentum'(baseline) | 'breakout'(Donchian high + trailing exit) | 'dip'
       er_gate: if set, require chosen coin's efficiency ratio (over er_win) >= er_gate else CASH.
       svol: strategy-level realized-vol target overlay (scales book)."""
    dates=panel.index; rets=panel.pct_change(); btc=panel['BTC']
    warm=max(LOOKBACK,VOL_WINDOW,GATE_SMA,breakout_win,er_win)+1
    cap=float(INITIAL_CAPITAL); coin=None; weight=0.0; peak=None
    eq=pd.Series(np.nan,index=dates); strat_ret=[]
    for i in range(len(dates)):
        if i>0 and coin is not None:
            r=rets[coin].iloc[i]; dret=weight*(0.0 if pd.isna(r) else float(r))
            cap*=(1+dret)
            if peak is not None:
                peak=max(peak, float(panel[coin].iloc[i]))
        else:
            dret=0.0
        if i>0: strat_ret.append(dret)

        target=None
        in_regime = i>=warm and btc.iloc[i]>btc.iloc[i-GATE_SMA:i].mean()
        if in_regime:
            now=panel.iloc[i]; past=now/panel.iloc[i-LOOKBACK]-1
            valid=now.notna()&panel.iloc[i-LOOKBACK].notna()
            mom=past[valid].dropna(); mom=mom[mom>0]

            if mode=='momentum':
                if len(mom): target=mom.idxmax()

            elif mode=='breakout':
                # among coins at a new `breakout_win`-day high, pick strongest momentum
                cand=[]
                for c in mom.index:
                    win=panel[c].iloc[i-breakout_win:i+1]
                    if panel[c].iloc[i] >= win.max()*0.999:   # at/near new high
                        cand.append(c)
                if coin in (mom.index if coin else []):
                    # keep holding unless trailing stop hit
                    if peak is not None and panel[coin].iloc[i] >= peak*(1-trail):
                        target=coin
                if target is None and cand:
                    target=mom[cand].idxmax()

            elif mode=='dip':
                # uptrend coins (positive 21d mom) but buy the one most pulled-back short-term
                if len(mom):
                    short=panel.iloc[i]/panel.iloc[i-dip_win]-1
                    short=short[mom.index]
                    target=short.idxmin()   # weakest last few days within uptrend = the dip

            # chop gate: require the target itself to be in a clean trend
            if target is not None and er_gate is not None:
                er=eff_ratio(panel[target].iloc[i-er_win:i+1])
                if er < er_gate:
                    target=None

        nw=0.0
        if target is not None:
            v=rets[target].iloc[i-VOL_WINDOW:i].std()*np.sqrt(BARS_PER_YEAR)
            nw=MAX_LEVERAGE if v<=1e-9 else min(MAX_LEVERAGE,TARGET_VOL/v)
            if svol is not None and len(strat_ret)>=vlb:
                sv=np.std(strat_ret[-vlb:])*np.sqrt(BARS_PER_YEAR)
                nw*=(1.0 if sv<=1e-9 else min(1.0, svol/sv))
        if i>=warm:
            turn=abs(nw-weight) if target==coin else (weight+nw)
            cap-=FEE*turn*cap
            if target!=coin:
                coin=target
                peak=float(panel[coin].iloc[i]) if coin is not None else None
            weight=nw
        eq.iloc[i]=cap
    return eq

def metrics(eq):
    eq=eq.dropna()
    m=eq.resample('ME').last().pct_change().dropna()*100
    yrs=(eq.index[-1]-eq.index[0]).days/365.25
    cagr=(eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1
    dd=(1-eq/eq.cummax()).max()*100
    dr=eq.pct_change().dropna(); sh=dr.mean()/dr.std()*np.sqrt(BARS_PER_YEAR)
    mm=pd.DataFrame({'r':m}); mm['y']=mm.index.year
    wystd=mm.groupby('y')['r'].std().mean()
    pos=m[m>0].sum(); best1=m.max()/pos*100 if pos>0 else 0
    bigloss=(m< -10).sum()   # count of brutal losing months
    return dict(final=eq.iloc[-1],cagr=cagr*100,dd=dd,mar=cagr*100/dd,sh=sh,
                wystd=wystd,posM=(m>0).mean()*100,worst=m.min(),best=m.max(),
                best1=best1,bigloss=bigloss)

panel=panel_for(BASE)
configs=[
    ("BASELINE momentum",         dict()),
    ("ER0.40",                    dict(er_gate=0.40)),
    ("ER0.40 + svol0.6",          dict(er_gate=0.40, svol=0.6)),
    ("ER0.35 + svol0.5",          dict(er_gate=0.35, svol=0.5)),
    ("breakout55",                dict(mode='breakout',breakout_win=55,trail=0.20)),
    ("breakout55 + svol0.6",      dict(mode='breakout',breakout_win=55,trail=0.20,svol=0.6)),
    ("breakout55 + ER0.35",       dict(mode='breakout',breakout_win=55,trail=0.20,er_gate=0.35)),
    ("breakout55 + ER0.35 +svol6",dict(mode='breakout',breakout_win=55,trail=0.20,er_gate=0.35,svol=0.6)),
    ("svol0.5 only (prev win)",   dict(svol=0.5)),
]
hdr=f"{'config':<26}{'Final$':>11}{'CAGR':>6}{'DD':>6}{'MAR':>6}{'Shrp':>6}{'inYrStd':>8}{'+mon%':>7}{'wstM':>6}{'bstM':>7}{'best1%':>8}{'mo<-10':>7}"
print(hdr); print('-'*len(hdr))
for name,kw in configs:
    x=metrics(run(panel,**kw))
    print(f"{name:<26}{x['final']:>11,.0f}{x['cagr']:>6.0f}{x['dd']:>6.0f}{x['mar']:>6.2f}{x['sh']:>6.2f}"
          f"{x['wystd']:>8.1f}{x['posM']:>7.0f}{x['worst']:>6.0f}{x['best']:>7.0f}{x['best1']:>8.0f}{x['bigloss']:>7.0f}")
print("\ninYrStd=avg within-year monthly std (lower=balanced) | best1%=share of gains from best month | mo<-10=# months worse than -10%")
