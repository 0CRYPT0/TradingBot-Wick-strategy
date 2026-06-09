"""
Test different EXIT rules on the SAME entries.
(The strategy's cooldown is measured from entry index, and max hold < cooldown,
 so the set of entries does NOT depend on the exit rule -> clean comparison.)

Each exit rule is simulated candle-by-candle over the 4h data.
Convention (same as original code): if a candle touches both stop and target,
assume the STOP is hit first (conservative).

Profit is measured with FIXED bet size (no compounding) so rules compare fairly.
"""
import pandas as pd, numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("strat", "stra-sweep-tp.py")
strat = importlib.util.module_from_spec(spec); spec.loader.exec_module(strat)

px = pd.read_csv("binance_data.csv", parse_dates=["timestamp"])
idxmap = {t: i for i, t in enumerate(px["timestamp"])}
tr = pd.read_csv("trades_sweep_tp.csv", parse_dates=["entry_time"])
MAXHOLD = 47
CAP = strat.INITIAL_CAPITAL

# Build the fixed entry list (same for every exit rule)
entries = []
for _, t in tr.iterrows():
    i = idxmap[t.entry_time]; c = px.iloc[i]
    entry = t.entry
    if t.direction == "LONG":
        stop = c.Low * (1 - strat.SL_PERCENTAGE)
    else:
        stop = c.High * (1 + strat.SL_PERCENTAGE)
    risk = abs(entry - stop)
    if risk <= 0:
        continue
    size = (CAP * (strat.RISK_LONG if t.direction == "LONG" else strat.RISK_SHORT)) / risk
    entries.append(dict(i=i, dir=t.direction, entry=entry, stop=stop,
                        target=t.target, risk=risk, size=size))


def fees(entry, exit_px, size):
    return entry * size * strat.ENTRY_FEE + exit_px * size * strat.EXIT_FEE


def simulate(rule, **kw):
    """rule(state, candle) -> ('exit', price) or ('hold', new_stop). Returns trades df."""
    out = []
    for e in entries:
        i, d, entry, stop0, target, risk, size = (e["i"], e["dir"], e["entry"],
                                                  e["stop"], e["target"], e["risk"], e["size"])
        stop = stop0
        hwm = entry  # high-water mark in favorable direction
        exit_px = None; result = None
        end = min(i + MAXHOLD, len(px) - 1)
        for j in range(i + 1, end + 1):
            cd = px.iloc[j]
            hi, lo = cd.High, cd.Low
            # favorable extreme so far this candle
            if d == "LONG":
                # stop check first (conservative)
                if lo <= stop:
                    exit_px = stop; result = "WIN" if stop > entry else "LOSS"; break
                if target is not None and hi >= target:
                    exit_px = target; result = "WIN"; break
                hwm = max(hwm, hi)
            else:
                if hi >= stop:
                    exit_px = stop; result = "WIN" if stop < entry else "LOSS"; break
                if target is not None and lo <= target:
                    exit_px = target; result = "WIN"; break
                hwm = min(hwm, lo)
            # update trailing/breakeven stop AFTER the candle closes
            stop = rule(d, entry, stop, hwm, risk, **kw)
        if exit_px is None:  # timeout -> close at last candle's close
            exit_px = px.iloc[end].Close
            result = "TIMEOUT"
        pnl = (exit_px - entry) * size if d == "LONG" else (entry - exit_px) * size
        pnl -= fees(entry, exit_px, size)
        out.append(dict(dir=d, result=result, pnl=pnl, R=pnl / (CAP * 0.1)))
    return pd.DataFrame(out)


# --- exit rules -------------------------------------------------------------
def rule_fixed(d, entry, stop, hwm, risk, **k):
    return stop  # never move (baseline-ish; uses fixed target too)

def rule_breakeven(d, entry, stop, hwm, risk, trigger=1.0, **k):
    fav = (hwm - entry) if d == "LONG" else (entry - hwm)
    if fav >= trigger * risk:
        return entry if d == "LONG" else entry  # move to breakeven
    return stop

def rule_trail(d, entry, stop, hwm, risk, trail=1.0, activate=1.0, **k):
    fav = (hwm - entry) if d == "LONG" else (entry - hwm)
    if fav >= activate * risk:
        new = (hwm - trail * risk) if d == "LONG" else (hwm + trail * risk)
        return max(stop, new) if d == "LONG" else min(stop, new)
    return stop


def summarize(name, df, target_note):
    n = len(df); w = (df.result == "WIN").mean() * 100
    to = (df.result == "TIMEOUT").sum()
    print(f"{name:34s} | win {w:4.1f}% | PnL {df.pnl.sum():>11,.0f} | "
          f"avgR {df.R.mean():+.2f} | timeouts {to:2d} | {target_note}")


print("Same 112 entries, different EXIT rules (flat sizing):\n")
# Baseline = current strategy: fixed sweep target + hard stop
base = simulate(rule_fixed)
summarize("BASELINE (fixed target + hard stop)", base, "keeps sweep TP")

# Protect-only: keep target, but move to breakeven once +1R
be = simulate(rule_breakeven, trigger=1.0)
summarize("Breakeven@1R (keep target)", be, "keeps sweep TP")

# Let winners run: NO fixed target, trail the stop (kill 'target')
for e in entries: e["target"] = None
for tr_d, act in [(1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 2.0), (2.0, 2.0)]:
    res = simulate(rule_trail, trail=tr_d, activate=act)
    summarize(f"Trail {tr_d}R (activate +{act}R), no TP", res, "lets winners run")

# breakeven then trail, no target
beTrail = simulate(rule_trail, trail=1.5, activate=1.0)  # placeholder shown above
