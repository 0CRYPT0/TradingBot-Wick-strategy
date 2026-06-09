"""Walk-forward + regime-filter test of the Donchian trend strategy, all symbols."""
import importlib.util, sys, os
import pandas as pd

sys.argv = ["trend"]
spec = importlib.util.spec_from_file_location("trend", "stra-trend.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)

SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT']
SPLIT = '2023-07-01'            # IS before, OOS after (roughly half the bars)


def bt(df, regime):
    T.USE_REGIME_FILTER = regime
    b = T.TrendBacktest(df, 10000)
    return b.run()


def line(tag, r):
    print(f"    {tag:<12} CAGR {r['cagr']:>6.1f}%  maxDD {r['max_dd']:>5.1f}%  "
          f"MAR {r['mar']:>4.2f}  PF {r['profit_factor']:>4.2f}  "
          f"win {r['win_rate']:>4.0f}%  ({r['trades']} tr)")


for sym in SYMBOLS:
    fn = f"data_{sym.replace('/','')}_4h.csv"
    if not os.path.exists(fn):
        print(f"\n■ {sym}: no cache"); continue
    df = pd.read_csv(fn, parse_dates=['timestamp'])
    T.SYMBOL = sym
    print(f"\n■ {sym}")
    for reg in (False, True):
        tag = "regime ON" if reg else "regime OFF"
        print(f"  [{tag}]")
        line("FULL", bt(df, reg))
        line("IN-SAMPLE", bt(df[df.timestamp < SPLIT].reset_index(drop=True), reg))
        line("OUT-SAMPLE", bt(df[df.timestamp >= SPLIT].reset_index(drop=True), reg))

print("\nGood sign: OUT-SAMPLE MAR/PF in the same ballpark as IN-SAMPLE on most symbols.")
