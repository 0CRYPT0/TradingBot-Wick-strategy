"""
Test a VOLATILITY-ADAPTIVE stop (SL = k * ATR) vs the fixed 1.5% stop,
over the full 2020-2026 history.

Entries are fixed (strategy cooldown is measured from entry index, and max
hold < cooldown), so we reuse the 213 entries from trades_sweep_tp.csv and
only re-simulate the EXIT with each stop rule. Profit is measured in R
(risk multiples) with flat sizing, the only sane metric across a $4k->$100k
price range.
"""
import pandas as pd, numpy as np, importlib.util
spec = importlib.util.spec_from_file_location("strat", "stra-sweep-tp.py")
strat = importlib.util.module_from_spec(spec); spec.loader.exec_module(strat)

px = pd.read_csv("binance_data.csv", parse_dates=["timestamp"])
idxmap = {t: i for i, t in enumerate(px["timestamp"])}
# ATR(14) from past candles (no lookahead)
tr_range = pd.concat([px.High - px.Low,
                      (px.High - px.Close.shift()).abs(),
                      (px.Low - px.Close.shift()).abs()], axis=1).max(axis=1)
px["ATR"] = tr_range.rolling(14).mean()

trades = pd.read_csv("trades_sweep_tp.csv", parse_dates=["entry_time"])
MAXHOLD = 47
TPM = strat.TP_MULTIPLIER


def stop_for(rule, c, direction):
    """Return the stop price for a given rule at entry candle c."""
    if rule[0] == "fixed":
        pct = rule[1]
        return c.Low * (1 - pct) if direction == "LONG" else c.High * (1 + pct)
    else:  # ("atr", k)
        k = rule[1]; atr = c.ATR
        if pd.isna(atr):
            return c.Low * (1 - 0.015) if direction == "LONG" else c.High * (1 + 0.015)
        return (c.Low - k * atr) if direction == "LONG" else (c.High + k * atr)


def simulate(rule):
    out = []
    for _, t in trades.iterrows():
        i = idxmap.get(t.entry_time)
        if i is None:
            continue
        c = px.iloc[i]; d = t.direction; entry = t.entry
        stop = stop_for(rule, c, d)
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        # target: sweep level unchanged; fallback rebuilt from new stop distance
        if t.tp_source == "SWEEP":
            target = t.target
        else:
            target = entry + risk * TPM if d == "LONG" else entry - risk * TPM
        end = min(i + MAXHOLD, len(px) - 1)
        exit_px = None
        for j in range(i + 1, end + 1):
            cd = px.iloc[j]
            if d == "LONG":
                if cd.Low <= stop: exit_px = stop; break       # stop first (conservative)
                if cd.High >= target: exit_px = target; break
            else:
                if cd.High >= stop: exit_px = stop; break
                if cd.Low <= target: exit_px = target; break
        if exit_px is None:
            exit_px = px.iloc[end].Close
        size = (strat.INITIAL_CAPITAL * 0.1) / risk
        pnl = (exit_px - entry) * size if d == "LONG" else (entry - exit_px) * size
        pnl -= entry * size * strat.ENTRY_FEE + exit_px * size * strat.EXIT_FEE
        out.append(dict(yr=t.entry_time.year, R=pnl / (strat.INITIAL_CAPITAL * 0.1),
                        win=exit_px != stop if False else (pnl > 0)))
    return pd.DataFrame(out)


rules = [("fixed", 0.015), ("atr", 1.0), ("atr", 1.5), ("atr", 2.0), ("atr", 2.5)]
results = {}
for r in rules:
    name = f"fixed 1.5%" if r[0] == "fixed" else f"{r[1]}xATR"
    results[name] = simulate(r)

years = sorted(px.yr.unique()) if "yr" in px else sorted(results[list(results)[0]].yr.unique())
print("WIN RATE by year (and overall avgR / totalR):\n")
hdr = "  year  " + "".join(f"{n:>12}" for n in results)
print(hdr)
for y in sorted(results[list(results)[0]].yr.unique()):
    row = f"  {y}  "
    for n, f in results.items():
        s = f[f.yr == y]
        row += f"{(s.win.mean()*100 if len(s) else 0):>10.0f}% "
    print(row)
print("  " + "-" * (len(hdr) - 2))
for label, agg in [("avgR/trade", lambda f: f.R.mean()), ("TOTAL R", lambda f: f.R.sum()),
                   ("win% all", lambda f: f.win.mean()*100)]:
    row = f"  {label:<7}"
    for n, f in results.items():
        row += f"{agg(f):>11.2f} "
    print(row)
print("\n(2020-2022 were the high-volatility losing years under the fixed stop.)")
