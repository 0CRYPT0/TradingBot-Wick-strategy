"""
Walk-forward + multi-symbol validation for the Scale-Out strategy.
================================================================
The strategy/params were developed on BTC 2023-2025. This harness tests whether
the edge SURVIVES on:
  (a) an UNSEEN time period (2025-2026 = out-of-sample), and
  (b) UNSEEN symbols (ETH/SOL/BNB it was never tuned on).

It runs the SAME fixed strategy (no re-fitting) and reports each split. If the
edge is real, out-of-sample / other-symbol PF should stay meaningfully > ~1.3.
If it collapses to ~1.0, the backtest was curve-fit.

Per-symbol data is cached to data_<SYM>.csv so reruns are reproducible.
Usage:  python walkforward.py
"""
import importlib.util, sys, io, contextlib, os
import pandas as pd

sys.argv = ["scal"]
spec = importlib.util.spec_from_file_location("scal", "stra-scaleout.py")
scal = importlib.util.module_from_spec(spec); spec.loader.exec_module(scal)

SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT']
TIMEFRAME = '4h'
START, END = '2023-01-01', '2026-06-03'
SPLIT = '2025-01-01'            # in-sample < SPLIT <= out-of-sample
IC = 10000


def get_data(symbol):
    fn = f"data_{symbol.replace('/', '')}.csv"
    if os.path.exists(fn):
        return pd.read_csv(fn, parse_dates=['timestamp'])
    # reuse the main cache for BTC if present
    if symbol == 'BTC/USDT' and os.path.exists('binance_data.csv'):
        df = pd.read_csv('binance_data.csv', parse_dates=['timestamp'])
        df.to_csv(fn, index=False)
        return df
    df = scal.fetch_data_ccxt(scal.EXCHANGE, symbol, TIMEFRAME, START, END, scal.USE_FUTURES)
    if df is not None:
        df.to_csv(fn, index=False)
    return df


def backtest(df):
    if df is None or len(df) < 300:
        return None
    bt = scal.ScaleOutBacktest(df, IC)
    with contextlib.redirect_stdout(io.StringIO()):
        bt.run()
    if not bt.trades:
        return None
    d = pd.DataFrame(bt.trades)
    eq = IC + d.pnl.cumsum()
    dd = ((eq.cummax() - eq) / eq.cummax() * 100).max()
    wins = d[d.result == 'WIN']; losses = d[d.result == 'LOSS']
    pf = wins.pnl.sum() / abs(losses.pnl.sum()) if len(losses) else 99
    return dict(n=len(d), wr=(d.result == 'WIN').mean() * 100, pf=pf,
                ret=(eq.iloc[-1] / IC - 1) * 100, dd=dd)


def show(tag, r):
    if r is None:
        print(f"    {tag:<14} (insufficient data)")
    else:
        print(f"    {tag:<14} trades {r['n']:>3}  win {r['wr']:>5.1f}%  "
              f"PF {r['pf']:>4.2f}  ret {r['ret']:>8.1f}%  maxDD {r['dd']:>5.1f}%")


print("=" * 78)
print(f"WALK-FORWARD VALIDATION — Scale-Out | split @ {SPLIT} | partial {scal.PARTIAL_FRAC:.0%}")
print("  BTC = tuned-on (in-sample bias).  ETH/SOL/BNB = never tuned -> the real test.")
print("=" * 78)
for sym in SYMBOLS:
    print(f"\n■ {sym}")
    df = get_data(sym)
    if df is None:
        print("    (no data)"); continue
    show("FULL", backtest(df))
    show("IN-SAMPLE", backtest(df[df.timestamp < SPLIT].reset_index(drop=True)))
    show("OUT-SAMPLE", backtest(df[df.timestamp >= SPLIT].reset_index(drop=True)))

print("\n" + "=" * 78)
print("READ: edge is durable if OUT-SAMPLE PF stays > ~1.3 AND it holds on ETH/SOL/BNB.")
print("      If OOS or other-symbol PF ~1.0, the BTC result was curve-fit.")
print("=" * 78)
