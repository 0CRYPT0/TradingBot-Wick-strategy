"""
Daily Momentum-Follow Strategy  (0.3% intraday)
================================================
Idea: most days price moves at least ~0.3% away from the day's open.
We follow the last day(s)' direction, target 0.3%, and solve the
stop-loss dilemma with TWO protections at once:

  1) a WIDE disaster stop (so normal noise can't whipsaw us out), with
     the position sized down so the dollar loss stays small, and
  2) a TIME stop that force-closes at end of day (so a day that runs
     against us can never bleed forever).

No look-ahead:
  - Direction is decided from days that are ALREADY CLOSED before today.
  - TP/SL are only checked on bars at/after entry.
  - If a single bar's range spans BOTH the TP and the SL, we count the
    SL first (conservative -- never flatters the result).

Runs on local 1h CSV data (timestamp,Open,High,Low,Close,Volume) so that
each day = 24 hourly bars and fills are resolved bar-by-bar honestly.
"""

import sys
import pandas as pd
import numpy as np

# Windows consoles default to cp1252; force UTF-8 so emoji output works.
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# ============================================================================
# 📋 PARAMETERS - Edit Here!
# ============================================================================

CSV_FILE        = 'data_BTCUSDT_1h.csv'  # 1h OHLCV file

# Strategy
LOOKBACK_DAYS   = 1        # follow the net direction of the last N closed days
TP_PCT          = 0.003    # take profit = 0.3% from entry
SL_PCT          = 0.010    # WIDE disaster stop = 1.0% (sweep this!)
HOLD_HOURS      = None     # cap holding in hours; None = close at end of day

# Money management
INITIAL_CAPITAL = 10000
RISK_PCT        = 0.02     # risk 2% of capital per trade (sized off the wide SL)

# Fees
ENTRY_FEE       = 0.0005   # 0.05% in
EXIT_FEE        = 0.0002   # 0.02% out

# ============================================================================
# 📥 Load data
# ============================================================================

def load_data(csv_file):
    df = pd.read_csv(csv_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    df['date'] = df['timestamp'].dt.date
    return df


def build_daily(df):
    """Collapse 1h bars into daily candles to read each day's direction."""
    daily = df.groupby('date').agg(
        Open=('Open', 'first'),
        Close=('Close', 'last'),
    )
    daily['up'] = daily['Close'] > daily['Open']
    return daily


# ============================================================================
# 📊 Backtest
# ============================================================================

def run_backtest(df):
    daily = build_daily(df)
    dates = list(daily.index)
    capital = INITIAL_CAPITAL
    trades = []

    # map each date -> its hourly bars (kept in order)
    bars_by_date = {d: g for d, g in df.groupby('date')}

    for di in range(LOOKBACK_DAYS, len(dates)):
        today = dates[di]

        # --- Direction from ALREADY-CLOSED days (no look-ahead) ---
        window = daily.iloc[di - LOOKBACK_DAYS:di]
        net_move = window['Close'].iloc[-1] - window['Open'].iloc[0]
        if net_move == 0:
            continue
        direction = 'LONG' if net_move > 0 else 'SHORT'

        day_bars = bars_by_date[today].reset_index(drop=True)
        if len(day_bars) == 0:
            continue

        # --- Entry at the first bar's open ---
        entry = float(day_bars.iloc[0]['Open'])
        entry_time = day_bars.iloc[0]['timestamp']

        if direction == 'LONG':
            target = entry * (1 + TP_PCT)
            stop = entry * (1 - SL_PCT)
        else:
            target = entry * (1 - TP_PCT)
            stop = entry * (1 + SL_PCT)

        # Position sizing off the WIDE stop -> fixed dollar risk
        stop_distance = abs(entry - stop)
        size = (capital * RISK_PCT) / stop_distance if stop_distance > 0 else 0

        # --- Walk the day's bars and resolve the exit ---
        max_bars = len(day_bars) if HOLD_HOURS is None else min(HOLD_HOURS + 1, len(day_bars))
        exit_price = None
        result = None
        worst = 0.0  # MAE: worst adverse move (fraction of entry) before exit

        for bi in range(max_bars):
            bar = day_bars.iloc[bi]
            high = float(bar['High'])
            low = float(bar['Low'])

            # track maximum adverse excursion
            if direction == 'LONG':
                adverse = (entry - low) / entry
            else:
                adverse = (high - entry) / entry
            worst = max(worst, adverse)

            # SL checked first (conservative) then TP
            if direction == 'LONG':
                if low <= stop:
                    exit_price, result = stop, 'LOSS'
                    break
                if high >= target:
                    exit_price, result = target, 'WIN'
                    break
            else:
                if high >= stop:
                    exit_price, result = stop, 'LOSS'
                    break
                if low <= target:
                    exit_price, result = target, 'WIN'
                    break

        # --- Time stop: close at last allowed bar's close ---
        if exit_price is None:
            last_bar = day_bars.iloc[max_bars - 1]
            exit_price = float(last_bar['Close'])
            result = 'TIMEOUT'

        # --- PnL with fees ---
        if direction == 'LONG':
            gross = (exit_price - entry) * size
        else:
            gross = (entry - exit_price) * size
        fees = entry * size * ENTRY_FEE + exit_price * size * EXIT_FEE
        pnl = gross - fees
        capital += pnl

        trades.append({
            'entry_time': entry_time,
            'direction': direction,
            'entry': entry,
            'exit': exit_price,
            'pnl': pnl,
            'result': result,
            'mae_pct': worst * 100,
        })

    return trades, capital


# ============================================================================
# 📊 Results
# ============================================================================

def report(trades, final_capital):
    if not trades:
        print("\n⚠️ No trades.")
        return

    wins = [t for t in trades if t['result'] == 'WIN']
    losses = [t for t in trades if t['result'] == 'LOSS']
    timeouts = [t for t in trades if t['result'] == 'TIMEOUT']

    total_pnl = sum(t['pnl'] for t in trades)
    win_rate = len(wins) / len(trades) * 100
    gross_win = sum(t['pnl'] for t in wins)
    gross_loss = abs(sum(t['pnl'] for t in losses + timeouts if t['pnl'] < 0)) or 1
    pf = gross_win / gross_loss
    roi = (final_capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    # max drawdown
    equity, peak, max_dd = INITIAL_CAPITAL, INITIAL_CAPITAL, 0.0
    for t in trades:
        equity += t['pnl']
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak * 100 if peak > 0 else 0)

    mae_win = np.mean([t['mae_pct'] for t in wins]) if wins else 0
    mae_loss = np.mean([t['mae_pct'] for t in losses]) if losses else 0

    print("\n" + "=" * 70)
    print("📊 DAILY MOMENTUM (0.3% intraday)  RESULTS")
    print("=" * 70)
    print(f"   Initial:   ${INITIAL_CAPITAL:>14,.2f}")
    print(f"   Final:     ${final_capital:>14,.2f}")
    print(f"   ROI:       {roi:>14.2f}%")
    print(f"   Total PnL: ${total_pnl:>14,.2f}")
    print(f"\n   Trades:    {len(trades):>6}   Win%: {win_rate:.1f}%   PF: {pf:.2f}x")
    print(f"   Wins {len(wins)} | Losses {len(losses)} | Timeouts {len(timeouts)}")
    print(f"   Max DD:    {max_dd:.2f}%")
    print(f"\n   📏 MAE (how far price went against us BEFORE exit):")
    print(f"      winners avg: {mae_win:.2f}%   |   losers avg: {mae_loss:.2f}%   (SL set at {SL_PCT*100:.2f}%)")
    print("      -> if winners' MAE << SL, the stop is wide enough (not whipsawing).")
    print("=" * 70)


if __name__ == "__main__":
    print(f"\n📥 Loading {CSV_FILE} ...")
    df = load_data(CSV_FILE)
    print(f"   {len(df):,} hourly bars | {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"\n📋 LOOKBACK_DAYS={LOOKBACK_DAYS}  TP={TP_PCT*100}%  SL={SL_PCT*100}%  "
          f"RISK={RISK_PCT*100}%  fees={ENTRY_FEE*100}/{EXIT_FEE*100}%")

    trades, final_capital = run_backtest(df)
    report(trades, final_capital)

    if trades:
        pd.DataFrame(trades).to_csv('trades_daily_momentum.csv', index=False)
        print("\n💾 trades_daily_momentum.csv saved\n")
