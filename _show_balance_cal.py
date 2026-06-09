import pandas as pd, numpy as np
import importlib.util
spec=importlib.util.spec_from_file_location("bal","_experiment_balance.py")
# avoid running its __main__ prints: load source, strip the bottom run block
src=open("_experiment_balance.py").read().split("panel=panel_for(BASE)")[0]
ns={}; exec(src, ns)
panel=ns['panel_for'](ns['BASE']); run=ns['run']

def cal(eq,label):
    eq=eq.dropna(); mret=eq.resample('ME').last().pct_change()
    mret.iloc[0]=eq.resample('ME').last().iloc[0]/10000-1
    df=pd.DataFrame({'r':mret*100}); df['y']=df.index.year; df['m']=df.index.month
    piv=df.pivot_table(index='y',columns='m',values='r')
    mon=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    print(f"\n=== {label} ===")
    print("year "+"".join(f"{x:>7}" for x in mon)+f"{'YEAR':>8}{'mStd':>6}")
    for y,row in piv.iterrows():
        cells,mult,vals="",1.0,[]
        for k in range(1,13):
            v=row.get(k,np.nan)
            cells+=f"{v:>7.1f}" if pd.notna(v) else f"{'.':>7}"
            if pd.notna(v): mult*=1+v/100; vals.append(v)
        print(f"{y} {cells}{(mult-1)*100:>7.0f}%{np.std(vals):>6.0f}")

cal(run(panel),                                  "BASELINE  top-1")
cal(run(panel,strat_vol_target=0.60,vlb=20),     "svol 0.60  (balanced)")
cal(run(panel,strat_vol_target=0.40,vlb=20),     "svol 0.40  (most even months)")
