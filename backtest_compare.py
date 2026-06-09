"""
===============================================================================
 BACKTEST COMPARISON  -  Current strategy  vs.  "skip 08:00 & 12:00" filter
===============================================================================
 Runs the REAL strategy logic from stra-sweep-tp.py on the saved data
 (binance_data.csv) so results match your live backtest.

 It runs twice:
   1) CURRENT   -> exactly as the strategy is configured now
   2) FILTERED  -> same, but also skips trades that start at 08:00 and 12:00 UTC

 Then prints a side-by-side comparison + a year-by-year breakdown so you can
 SEE whether the filter helps.

 Run:  python backtest_compare.py
===============================================================================
"""
import sys
import pandas as pd
import importlib.util

# Allow emoji output from the strategy on Windows consoles (cp1252)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---- Load the real strategy module (its filename has dashes) -----------------
spec = importlib.util.spec_from_file_location("strat", "stra-sweep-tp.py")
strat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strat)

# ---- Load saved price data (no re-download needed) ---------------------------
df = pd.read_csv("binance_data.csv", parse_dates=["timestamp"])


def run_backtest(avoid_hours):
    """Run the real strategy, but choose which entry hours (UTC) to skip."""
    strat.AVOID_HOURS = avoid_hours            # tell the strategy which hours to skip
    bt = strat.GhostWickBacktest(df, strat.INITIAL_CAPITAL)
    bt.run()                                   # uses all the real strategy rules
    trades = pd.DataFrame(bt.trades)
    return trades


def equity_and_drawdown(trades, start_capital):
    """Build the equity curve and find the worst drawdown (biggest dip)."""
    equity = start_capital + trades["pnl"].cumsum()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100      # % below the previous high
    return equity, drawdown.min()                # most negative = worst dip


def report(name, trades, start_capital):
    n = len(trades)
    wins = (trades["result"] == "WIN").sum()
    win_pct = wins / n * 100 if n else 0
    equity, max_dd = equity_and_drawdown(trades, start_capital)
    final = equity.iloc[-1] if n else start_capital
    growth = (final / start_capital - 1) * 100
    print(f"\n  {name}")
    print(f"    Trades:        {n}")
    print(f"    Win rate:      {win_pct:.1f}%")
    print(f"    Final equity:  ${final:,.0f}   ({growth:+,.0f}% growth)")
    print(f"    Worst dip:     {max_dd:.1f}%")
    return trades


def flat_result(trades, start_capital):
    """
    Re-score the same trades with a FIXED bet size (no compounding / snowball).
    Every trade risks the same dollar amount, so the total is just the sum of
    independent trades. This isolates the FILTER's real effect from luck of
    trade ordering. Returns (n, win%, total_pnl).
    """
    total = 0.0
    wins = 0
    for _, r in trades.iterrows():
        # rebuild stop the same way the strategy does, to get the bet size
        c = df[df["timestamp"] == r["entry_time"]]
        if c.empty:
            continue
        c = c.iloc[0]
        if r["direction"] == "LONG":
            stop = c["Low"] * (1 - strat.SL_PERCENTAGE)
            risk_amount = start_capital * strat.RISK_LONG
        else:
            stop = c["High"] * (1 + strat.SL_PERCENTAGE)
            risk_amount = start_capital * strat.RISK_SHORT
        stop_dist = abs(r["entry"] - stop)
        size = risk_amount / stop_dist if stop_dist > 0 else 0
        if r["direction"] == "LONG":
            pnl = (r["exit"] - r["entry"]) * size
        else:
            pnl = (r["entry"] - r["exit"]) * size
        pnl -= r["entry"] * size * strat.ENTRY_FEE + r["exit"] * size * strat.EXIT_FEE
        total += pnl
        wins += 1 if r["result"] == "WIN" else 0
    n = len(trades)
    return n, (wins / n * 100 if n else 0), total


def yearly_table(trades, label):
    t = trades.copy()
    t["yr"] = pd.to_datetime(t["entry_time"]).dt.year
    t["win"] = (t["result"] == "WIN").astype(int)
    print(f"\n  {label} - by year:")
    print(f"    {'Year':>6} {'Trades':>8} {'Win%':>7} {'PnL':>14}")
    for y, g in t.groupby("yr"):
        print(f"    {y:>6} {len(g):>8} {g['win'].mean()*100:>6.0f}% {g['pnl'].sum():>14,.0f}")


if __name__ == "__main__":
    print("=" * 70)
    print(" BACKTEST COMPARISON")
    print(" Note: strategy risks 10% per trade and compounds, so a few big")
    print(" winners drive most of the growth. Watch BOTH growth and worst dip.")
    print("=" * 70)

    cap = strat.INITIAL_CAPITAL

    # 1) Current strategy (whatever hours it skips now -> usually none)
    current = run_backtest(avoid_hours=[])
    report("CURRENT (skip no hours)", current, cap)
    yearly_table(current, "CURRENT")

    # 2) Same strategy, but also skip 08:00 and 12:00 UTC entries
    filtered = run_backtest(avoid_hours=[8, 12])
    report("FILTERED (skip 08:00 & 12:00 UTC)", filtered, cap)
    yearly_table(filtered, "FILTERED")

    # ---- FAIR comparison: fixed bet size (no compounding snowball) -----------
    print("\n" + "=" * 70)
    print(" FAIR COMPARISON  (fixed bet size - removes the luck of compounding)")
    print(" This is the honest way to judge the filter itself.")
    print("=" * 70)
    n0, w0, p0 = flat_result(current, cap)
    n1, w1, p1 = flat_result(filtered, cap)
    print(f"\n    {'':22} {'Trades':>8} {'Win%':>8} {'Total PnL':>14}")
    print(f"    {'CURRENT':22} {n0:>8} {w0:>7.1f}% {p0:>14,.0f}")
    print(f"    {'FILTERED (skip 8&12)':22} {n1:>8} {w1:>7.1f}% {p1:>14,.0f}")
    chg = (p1 - p0) / p0 * 100 if p0 else 0
    print(f"\n    -> Filter cuts {n0 - n1} trades, win rate {w0:.0f}% -> {w1:.0f}%,")
    print(f"       profit {p0:,.0f} -> {p1:,.0f}  ({chg:+.0f}%).")
    print("       Trade-off: higher win rate + less exposure, but less profit.")
    print("       (Cooldown lets new trades replace the skipped ones when re-run.)")

    # Save both trade lists so you can inspect them
    current.to_csv("trades_current.csv", index=False)
    filtered.to_csv("trades_filtered.csv", index=False)
    print("\n  Saved: trades_current.csv  and  trades_filtered.csv")
    print("=" * 70)
