import pandas as pd, numpy as np
src=open("_experiment_logic.py").read().split("panel=panel_for(BASE)")[0]
ns={}; exec(src, ns)
panel=ns['panel_for'](ns['BASE']); run=ns['run']
def cal(eq,label):
    eq=eq.dropna(); mret=eq.resample('ME').last().pct_change()
    mret.iloc[0]=eq.resample('ME').last().iloc[0]/10000-1
    df=pd.DataFrame({'r':mret*100}); df['y']=df.index.year; df['m']=df.index.month
    piv=df.pivot_table(index='y',columns='m',values='r')
    mon=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    print(f"\n=== {label} ===")
    print("year "+"".join(f"{x:>6}" for x in mon)+f"{'YEAR':>7}{'mStd':>6}")
    for y,row in piv.iterrows():
        cells,mult,vals="",1.0,[]
        for k in range(1,13):
            v=row.get(k,np.nan)
            cells+=f"{v:>6.0f}" if pd.notna(v) else f"{'.':>6}"
            if pd.notna(v): mult*=1+v/100; vals.append(v)
        print(f"{y} {cells}{(mult-1)*100:>6.0f}%{np.std(vals):>6.0f}")
cal(run(panel),                                              "BASELINE momentum")
cal(run(panel,mode='breakout',breakout_win=55,trail=0.20),  "BREAKOUT 55d trail20  (new logic)")
