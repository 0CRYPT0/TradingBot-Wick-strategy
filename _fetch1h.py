import importlib.util, sys, io, contextlib, os
import pandas as pd

sys.argv = ["stra"]
spec = importlib.util.spec_from_file_location("stra", "stra-sweep-tp.py")
stra = importlib.util.module_from_spec(spec); spec.loader.exec_module(stra)

FN = "data_1h_btc.csv"
if os.path.exists(FN):
    df = pd.read_csv(FN, parse_dates=["timestamp"])
    print(f"📂 cached {len(df):,} 1h candles")
else:
    df = stra.fetch_data_ccxt(stra.EXCHANGE, 'BTC/USDT', '1h', '2023-01-01', '2026-06-03', True)
    df.to_csv(FN, index=False)
    print(f"💾 saved {len(df):,} 1h candles -> {FN}")

print(f"range: {df.timestamp.min()} -> {df.timestamp.max()}")

# baseline on 1h with CURRENT stra-sweep-tp settings
bt = stra.GhostWickBacktest(df, stra.INITIAL_CAPITAL)
with contextlib.redirect_stdout(io.StringIO()):
    r = bt.run()
d = pd.DataFrame(bt.trades); IC = 10000
eq = IC + d.pnl.cumsum(); dd = ((eq.cummax()-eq)/eq.cummax()*100).max()
wins = d[d.result=="WIN"]; losses = d[d.result=="LOSS"]
pf = wins.pnl.sum()/abs(losses.pnl.sum()) if len(losses) else 99
print(f"\n1H BASELINE (current 4h settings, fees on): trades {len(d)}  "
      f"win {(d.result=='WIN').mean()*100:.1f}%  PF {pf:.2f}  "
      f"final ${eq.iloc[-1]:,.0f}  maxDD {dd:.1f}%")
print(f"params: GHOST {stra.GHOST_RATIO} SL {stra.SL_PERCENTAGE} TP {stra.TP_MULTIPLIER} "
      f"RISK_L {stra.RISK_LONG} RISK_S {stra.RISK_SHORT} TREND {stra.USE_TREND_FILTER}")
