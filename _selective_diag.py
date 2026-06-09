"""
Selectivity diagnostic for the Daily Momentum-Follow idea.

Question: is there ANY filter that gives the prior-day-direction signal a real
directional edge -- one that PERSISTS across sub-periods (not curve-fit)?

To isolate the *entry* edge from TP/SL artifacts we measure the pure directional
return: enter at the day's open in the signal direction, exit at the day's close
(no stop, no target), minus round-trip fees. If the signal predicts direction,
this is positive; if not, no exit tuning can save it.

Filters tested (each split into 3 sub-periods for persistence):
  1) Prior-day move magnitude (quartiles)  -> only follow strong/weak days?
  2) Trend alignment (signal vs 20d SMA)    -> only trade with the bigger trend?
  3) Day of week
Pooled across all 1h symbols for statistical power. No look-ahead.
"""

import sys, glob
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

LOOKBACK_DAYS = 1
FEE = 0.0007            # round-trip (0.05% + 0.02%)
SMA_N = 20             # daily trend filter length

# sub-periods (by year) for persistence checking
PERIODS = [('2020-21', 2020, 2021), ('2022-23', 2022, 2023), ('2024-26', 2024, 2026)]


def daily_frame(csv_file):
    df = pd.read_csv(csv_file, usecols=['timestamp', 'Open', 'Close'])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.drop_duplicates('timestamp').sort_values('timestamp')
    df['date'] = df['timestamp'].dt.date
    d = df.groupby('date').agg(Open=('Open', 'first'), Close=('Close', 'last'))
    d.index = pd.to_datetime(d.index)
    return d


def trades_for(d):
    """Return DataFrame of per-day trades with filter columns."""
    d = d.copy()
    d['ret_oc'] = (d['Close'] - d['Open']) / d['Open']          # intraday open->close
    d['prev_dir'] = np.sign(d['Close'].shift(1) - d['Open'].shift(LOOKBACK_DAYS))
    d['prev_mag'] = (d['Close'].shift(1) - d['Open'].shift(LOOKBACK_DAYS)).abs() / d['Open'].shift(LOOKBACK_DAYS)
    d['sma'] = d['Close'].rolling(SMA_N).mean()
    d['trend_dir'] = np.sign(d['Close'].shift(1) - d['sma'].shift(1))   # trend known before today

    d = d.dropna(subset=['prev_dir', 'prev_mag', 'trend_dir'])
    d = d[d['prev_dir'] != 0]

    # net directional return following the prior-day direction, fees in
    d['net'] = d['prev_dir'] * d['ret_oc'] - FEE
    d['aligned'] = (d['prev_dir'] == d['trend_dir'])
    d['dow'] = d.index.dayofweek            # 0=Mon
    d['year'] = d.index.year
    return d[['net', 'prev_mag', 'aligned', 'dow', 'year']]


def stat(x):
    x = np.asarray(x)
    if len(x) == 0:
        return "   n=0"
    return f"{x.mean()*10000:+6.1f}bps  win{(x>0).mean()*100:4.1f}%  n={len(x)}"


def by_period(df, mask):
    out = []
    for name, y0, y1 in PERIODS:
        sub = df[mask & (df['year'] >= y0) & (df['year'] <= y1)]['net']
        out.append(f"{name}:{sub.mean()*10000:+6.1f}" if len(sub) else f"{name}:  n/a")
    return "  ".join(out)


if __name__ == "__main__":
    files = sorted(glob.glob('data_*_1h.csv'))
    print(f"Pooling {len(files)} symbols...\n")
    allt = pd.concat([trades_for(daily_frame(f)) for f in files], ignore_index=True)
    print(f"Total day-trades: {len(allt):,}\n")

    print("=" * 78)
    print(f"BASELINE (trade every day, follow prior day):  {stat(allt['net'])}")
    print(f"   persistence:  {by_period(allt, np.ones(len(allt), bool))}")
    print("=" * 78)

    # 1) prior-day move magnitude quartiles
    print("\n[1] By PRIOR-DAY move magnitude (quartiles):")
    q = pd.qcut(allt['prev_mag'], 4, labels=['Q1 small', 'Q2', 'Q3', 'Q4 big'])
    for label in ['Q1 small', 'Q2', 'Q3', 'Q4 big']:
        m = (q == label)
        print(f"   {label:9} {stat(allt[m]['net'])}")
        print(f"             persist: {by_period(allt, m.values)}")

    # 2) trend alignment
    print("\n[2] By TREND alignment (signal vs 20d SMA):")
    for label, m in [('aligned ', allt['aligned'].values), ('counter ', (~allt['aligned']).values)]:
        print(f"   {label} {stat(allt[m]['net'])}")
        print(f"             persist: {by_period(allt, m)}")

    # 3) day of week
    print("\n[3] By DAY OF WEEK:")
    names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    for dow in range(7):
        m = (allt['dow'] == dow).values
        print(f"   {names[dow]} {stat(allt[m]['net'])}")
        print(f"        persist: {by_period(allt, m)}")

    print("\n(Positive AND positive in all 3 periods = candidate real edge.)")
