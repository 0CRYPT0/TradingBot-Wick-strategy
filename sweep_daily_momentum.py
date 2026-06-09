"""
TP x SL sweep for the Daily Momentum-Follow strategy, across all 1h symbols.

Primary metric = NET EXPECTANCY PER TRADE (bps of notional, after fees).
This is leverage-independent: positive = real edge, negative = bleeds out
no matter the position size. Same no-look-ahead engine as
stra-daily-momentum.py (direction from already-closed days, SL counted
before TP on ambiguous bars).
"""

import sys
import glob
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# ---- fixed params ----
LOOKBACK_DAYS = 1
ENTRY_FEE = 0.0005
EXIT_FEE = 0.0002
HOLD_HOURS = None  # close at end of day

# ---- grid ----
TP_GRID = [0.003, 0.004, 0.005, 0.006, 0.008]
SL_GRID = [0.003, 0.004, 0.005, 0.006, 0.008, 0.010]


def prep(csv_file):
    """Return list of day-blocks: each = (direction_basis arrays). Precompute
    daily open/close and per-day numpy OHLC arrays for a fast inner loop."""
    df = pd.read_csv(csv_file, usecols=['timestamp', 'Open', 'High', 'Low', 'Close'])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
    df['date'] = df['timestamp'].dt.date

    daily = df.groupby('date').agg(dOpen=('Open', 'first'), dClose=('Close', 'last'))
    dates = list(daily.index)
    dOpen = daily['dOpen'].values
    dClose = daily['dClose'].values

    bars = {}
    for d, g in df.groupby('date'):
        bars[d] = (g['Open'].values, g['High'].values, g['Low'].values, g['Close'].values)
    return dates, dOpen, dClose, bars


def backtest(prepped, tp, sl):
    dates, dOpen, dClose, bars = prepped
    rets = []      # net per-trade return (fraction of notional)
    wins = 0
    n = 0
    for di in range(LOOKBACK_DAYS, len(dates)):
        net_move = dClose[di - 1] - dOpen[di - LOOKBACK_DAYS]
        if net_move == 0:
            continue
        long = net_move > 0
        o, h, l, c = bars[dates[di]]
        if len(o) == 0:
            continue
        entry = o[0]
        if long:
            target = entry * (1 + tp)
            stop = entry * (1 - sl)
        else:
            target = entry * (1 - tp)
            stop = entry * (1 + sl)

        m = len(o) if HOLD_HOURS is None else min(HOLD_HOURS + 1, len(o))
        exit_price = None
        is_win = False
        for bi in range(m):
            if long:
                if l[bi] <= stop:
                    exit_price = stop; break
                if h[bi] >= target:
                    exit_price = target; is_win = True; break
            else:
                if h[bi] >= stop:
                    exit_price = stop; break
                if l[bi] <= target:
                    exit_price = target; is_win = True; break
        if exit_price is None:
            exit_price = c[m - 1]
            is_win = (long and exit_price > entry) or (not long and exit_price < entry)

        gross = (exit_price - entry) / entry if long else (entry - exit_price) / entry
        fee = ENTRY_FEE + EXIT_FEE * (exit_price / entry)
        rets.append(gross - fee)
        n += 1
        if is_win:
            wins += 1

    if n == 0:
        return None
    rets = np.array(rets)
    pos = rets[rets > 0].sum()
    neg = -rets[rets < 0].sum()
    pf = pos / neg if neg > 0 else float('inf')
    return {
        'n': n,
        'win': wins / n * 100,
        'exp_bps': rets.mean() * 10000,   # net expectancy per trade in bps
        'total': rets.sum() * 100,        # total return % at constant 1x notional
        'pf': pf,
    }


if __name__ == "__main__":
    files = sorted(glob.glob('data_*_1h.csv'))
    print(f"Loading {len(files)} symbols ...")
    prepped = {}
    for f in files:
        sym = f.replace('data_', '').replace('_1h.csv', '')
        prepped[sym] = prep(f)
    print("Done. Sweeping (fees in)...\n")

    # aggregate across symbols per (tp, sl) cell
    print("NET EXPECTANCY PER TRADE (bps, after fees) — averaged across symbols")
    print("Positive = edge.  Rows = TP, Cols = SL\n")
    header = "  TP\\SL |" + "".join(f"{sl*100:6.1f}%" for sl in SL_GRID)
    print(header)
    print("  " + "-" * (len(header) - 2))
    best = None
    for tp in TP_GRID:
        row = f"  {tp*100:4.1f}% |"
        for sl in SL_GRID:
            exps, wr = [], []
            for sym, p in prepped.items():
                r = backtest(p, tp, sl)
                if r:
                    exps.append(r['exp_bps']); wr.append(r['win'])
            avg = np.mean(exps)
            row += f"{avg:6.1f} "
            if best is None or avg > best[0]:
                best = (avg, tp, sl, np.mean(wr))
        print(row)

    print(f"\nBest cell: TP={best[1]*100:.1f}%  SL={best[2]*100:.1f}%  "
          f"-> {best[0]:.1f} bps/trade  (avg win {best[3]:.1f}%)")

    # per-symbol detail at the best cell
    bt, bs = best[1], best[2]
    print(f"\nPer-symbol at best cell (TP={bt*100:.1f}%, SL={bs*100:.1f}%):")
    print(f"  {'SYM':10} {'trades':>7} {'win%':>7} {'exp(bps)':>9} {'totRet%':>9} {'PF':>6}")
    pos_syms = 0
    for sym, p in prepped.items():
        r = backtest(p, bt, bs)
        if r:
            flag = '+' if r['exp_bps'] > 0 else ' '
            if r['exp_bps'] > 0:
                pos_syms += 1
            print(f"{flag} {sym:10} {r['n']:>7} {r['win']:>6.1f}% {r['exp_bps']:>9.1f} "
                  f"{r['total']:>9.1f} {r['pf']:>6.2f}")
    print(f"\n  {pos_syms}/{len(prepped)} symbols positive at best cell.")
