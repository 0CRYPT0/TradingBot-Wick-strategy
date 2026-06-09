"""
Run the REAL strategy on every available coin (4h data) and pool results.
Question: is the ghost-wick edge real (works across many coins) or BTC-only luck?

Profit is scored with FIXED bet size per trade (no compounding) so every symbol
is weighted fairly and totals are just sums of independent trades.
"""
import sys, glob, io
import pandas as pd
import importlib.util

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

spec = importlib.util.spec_from_file_location("strat", "stra-sweep-tp.py")
strat = importlib.util.module_from_spec(spec); spec.loader.exec_module(strat)
CAP = strat.INITIAL_CAPITAL


def flat_pnl(df, trades):
    idxmap = {t: i for i, t in enumerate(df["timestamp"])}
    total = 0.0; wins = 0; n = 0
    for tr in trades:
        i = idxmap.get(tr["entry_time"])
        if i is None: continue
        c = df.iloc[i]; entry = tr["entry"]
        if tr["direction"] == "LONG":
            stop = c.Low * (1 - strat.SL_PERCENTAGE); risk_amt = CAP * strat.RISK_LONG
        else:
            stop = c.High * (1 + strat.SL_PERCENTAGE); risk_amt = CAP * strat.RISK_SHORT
        sd = abs(entry - stop)
        if sd <= 0: continue
        size = risk_amt / sd
        pnl = (tr["exit"] - entry) * size if tr["direction"] == "LONG" else (entry - tr["exit"]) * size
        pnl -= entry * size * strat.ENTRY_FEE + tr["exit"] * size * strat.EXIT_FEE
        total += pnl; wins += 1 if tr["result"] == "WIN" else 0; n += 1
    return n, wins, total


def run_symbol(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    bt = strat.GhostWickBacktest(df, CAP)
    # silence the engine's prints
    old = sys.stdout; sys.stdout = io.StringIO()
    try:
        bt.run()
    finally:
        sys.stdout = old
    return df, bt.trades


files = sorted(glob.glob("data_*_4h.csv"))
print(f"Running strategy on {len(files)} symbols (flat sizing)\n")
print(f"  {'Symbol':10} {'Trades':>7} {'Win%':>7} {'PnL':>13} {'avgR':>7}")
rows = []
tot_n = tot_w = 0; tot_pnl = 0.0
for f in files:
    sym = f.replace("data_", "").replace("_4h.csv", "")
    df, trades = run_symbol(f)
    n, w, pnl = flat_pnl(df, trades)
    if n == 0: continue
    avgR = pnl / (CAP * 0.1) / n
    rows.append((sym, n, w / n * 100, pnl, avgR))
    tot_n += n; tot_w += w; tot_pnl += pnl
    print(f"  {sym:10} {n:>7} {w/n*100:>6.1f}% {pnl:>13,.0f} {avgR:>+7.2f}")

print("-" * 52)
print(f"  {'POOLED':10} {tot_n:>7} {tot_w/tot_n*100:>6.1f}% {tot_pnl:>13,.0f} "
      f"{tot_pnl/(CAP*0.1)/tot_n:>+7.2f}")
prof = sum(1 for r in rows if r[3] > 0)
print(f"\n  Profitable symbols: {prof}/{len(rows)}  ({prof/len(rows)*100:.0f}%)")
print(f"  Median per-symbol PnL: {pd.Series([r[3] for r in rows]).median():,.0f}")
