"""
CROSS-SECTIONAL MOMENTUM (rotation) on a crypto universe, DAILY, weekly rebalance.
Rank coins by trailing momentum; hold the top N equal-weight. Dual-momentum option:
only hold a coin if its own momentum is positive (else that slot goes to cash) -
this is the time-series filter we proved matters (don't hold downtrends).
No lookahead: weights set at close of rebalance day earn from the NEXT day.
Benchmarks: BTC buy&hold, equal-weight basket.
"""
import importlib.util, sys, os
import pandas as pd, numpy as np

sys.argv = ["stra"]
spec = importlib.util.spec_from_file_location("stra", "stra-sweep-tp.py")
stra = importlib.util.module_from_spec(spec); spec.loader.exec_module(stra)

UNIVERSE = ['BTC/USDT','ETH/USDT','BNB/USDT','XRP/USDT','ADA/USDT','DOGE/USDT',
            'SOL/USDT','DOT/USDT','LINK/USDT','LTC/USDT','BCH/USDT','ATOM/USDT',
            'ETC/USDT','XLM/USDT','TRX/USDT','AVAX/USDT','MATIC/USDT','UNI/USDT',
            'FIL/USDT','NEAR/USDT']
START, END = '2020-01-01', '2026-06-03'
FEE = 0.0006
REBAL = 7
BEAR = ('2021-11-01', '2022-12-31')


def get(sym):
    fn = f"data_{sym.replace('/','')}_1d.csv"
    if os.path.exists(fn):
        return pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close']
    df = stra.fetch_data_ccxt(stra.EXCHANGE, sym, '1d', START, END, True)
    if df is None or len(df) == 0:
        return None
    df.to_csv(fn, index=False)
    return df.set_index('timestamp')['Close']


print("Building universe...")
cols = {}
for s in UNIVERSE:
    c = get(s)
    if c is not None and len(c) > 200:
        cols[s.split('/')[0]] = c
panel = pd.DataFrame(cols).sort_index()
panel = panel[~panel.index.duplicated()]
print(f"universe: {len(panel.columns)} coins, {len(panel)} days, "
      f"{panel.index[0].date()} -> {panel.index[-1].date()}")
rets = panel.pct_change().fillna(0)


def run(lookback, topN, dual):
    dates = panel.index
    w = pd.Series(0.0, index=panel.columns)
    eq = pd.Series(1.0, index=dates); cur = 1.0; last = -10**9
    for i in range(1, len(dates)):
        d, p = dates[i], dates[i-1]
        cur *= (1 + (w * rets.loc[d]).sum())
        if i - last >= REBAL and i >= lookback + 1:
            mom = panel.loc[d] / panel.iloc[i - lookback] - 1
            elig = mom.dropna()
            if dual:
                elig = elig[elig > 0]                       # absolute filter -> else cash
            pick = elig.sort_values(ascending=False).head(topN).index
            neww = pd.Series(0.0, index=panel.columns)
            if len(pick) > 0:
                neww[pick] = 1.0 / topN                     # equal weight; empty slots = cash
            cur -= FEE * (neww - w).abs().sum() * cur
            w = neww; last = i
        eq.iloc[i] = cur
    return eq


def stats(eq, lo=None, hi=None):
    s = eq[(eq.index >= lo) & (eq.index <= hi)] if lo else eq
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    dd = (1 - s / s.cummax()).max() * 100
    sharpe = s.pct_change().mean() / s.pct_change().std() * np.sqrt(365)
    return cagr * 100, dd, (cagr * 100 / dd if dd else 0), sharpe, s.iloc[-1] / s.iloc[0]


def show(name, eq):
    c, dd, mar, sh, x = stats(eq)
    _, _, _, _, bx = stats(eq, *BEAR)
    print(f"{name:>34} CAGR {c:>6.1f}% maxDD {dd:>5.1f}% MAR {mar:>4.2f} Sharpe {sh:>4.2f} "
          f"{x:>6.1f}x  bear {bx:>5.2f}x")


print(f"\n{'strategy':>34} {'(daily, weekly rebalance, fees on)':>0}")
btc = (1 + rets['BTC']).cumprod(); show("BTC buy & hold", btc)
ew = (1 + rets.mean(axis=1)).cumprod(); show("equal-weight basket", ew)
print("  -- cross-sectional momentum --")
for lb in [30, 60, 90]:
    for n in [3, 5]:
        show(f"top{n} mom{lb} (always in)", run(lb, n, False))
print("  -- DUAL momentum (cash when mom<0) --")
for lb in [30, 60, 90]:
    for n in [3, 5]:
        show(f"top{n} mom{lb} DUAL", run(lb, n, True))
print(f"\nbear x = growth over {BEAR[0]}..{BEAR[1]} (1.0 = flat; BTC was ~0.28x)")
