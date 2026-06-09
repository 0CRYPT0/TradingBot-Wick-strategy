"""Experiment: does applying the trend filter to LONGs (symmetric) help?
Reuses the real strategy functions/constants; only the run loop is re-implemented
so we can toggle the LONG-side filter."""
import pandas as pd
import importlib

m = importlib.import_module('stra-sweep-tp'.replace('-', '_')) if False else None
# module name has dashes -> import via importlib from file
import importlib.util
spec = importlib.util.spec_from_file_location('strat', 'stra-sweep-tp.py')
strat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strat)

df = pd.read_csv('binance_data.csv', parse_dates=['timestamp'])

def run(long_filter: bool, short_filter: bool, flat=False):
    bt = strat.GhostWickBacktest(df, strat.INITIAL_CAPITAL)
    d = bt.df
    in_trade = False
    last_idx = 0
    for i in range(20, len(d) - 50):
        if in_trade and i - last_idx < 48:
            continue
        in_trade = False
        candle = d.iloc[i]
        if not strat.is_time_allowed(candle['timestamp']):
            continue
        signal = strat.check_signal(candle)
        if not signal:
            continue
        trend_ma = candle['trend_ma']
        # SHORT filter: BULLISH ghost -> SHORT, skip if price above MA (uptrend)
        if short_filter and signal['type'] == 'BULLISH' and pd.notna(trend_ma) and candle['Close'] > trend_ma:
            continue
        # LONG filter: BEARISH ghost -> LONG, skip if price below MA (downtrend)
        if long_filter and signal['type'] == 'BEARISH' and pd.notna(trend_ma) and candle['Close'] < trend_ma:
            continue
        trade = bt.execute_trade(signal, candle, i)
        if trade:
            bt.trades.append(trade)
            if not flat:
                bt.capital += trade['pnl']
            in_trade = True
            last_idx = i
    t = pd.DataFrame(bt.trades)
    longs = t[t.direction == 'LONG']
    return t, longs

def summary(label, t, longs):
    wins = (t.result == 'WIN').sum()
    n = len(t)
    lw = (longs.result == 'WIN').sum()
    ln = len(longs)
    print(f"\n=== {label} ===")
    print(f"  ALL : {n} trades | win% {wins/n*100:4.1f} | netPnL {t.pnl.sum():,.0f} | final ${strat.INITIAL_CAPITAL + t.pnl.sum():,.0f}")
    if ln:
        print(f"  LONG: {ln} trades | win% {lw/ln*100:4.1f} | netPnL {longs.pnl.sum():,.0f}")

# Baseline: short filter only (current code)
t0, l0 = run(long_filter=False, short_filter=True)
summary("BASELINE (SHORT filter only - current)", t0, l0)

# With symmetric long filter too
t1, l1 = run(long_filter=True, short_filter=True)
summary("WITH LONG FILTER (symmetric)", t1, l1)

# How many longs got removed and what was their record?
removed = t0[(t0.direction == 'LONG')].merge(
    t1[t1.direction == 'LONG'][['entry_time']], on='entry_time', how='left', indicator=True)
removed = removed[removed['_merge'] == 'left_only']
if len(removed):
    rw = (removed.result == 'WIN').sum()
    print(f"\n  LONGs removed by filter: {len(removed)} | win% {rw/len(removed)*100:.1f} | their netPnL {removed.pnl.sum():,.0f}")

print("\n" + "#"*60)
print("# FLAT SIZING (no compounding) - clean profit comparison")
print("#"*60)
tf0, lf0 = run(long_filter=False, short_filter=True, flat=True)
summary("BASELINE flat", tf0, lf0)
tf1, lf1 = run(long_filter=True, short_filter=True, flat=True)
summary("WITH LONG FILTER flat", tf1, lf1)
