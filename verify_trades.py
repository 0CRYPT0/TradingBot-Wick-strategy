"""
Verify every trade in trades_sweep_tp_leverage.csv against data_BTCUSDT_4h.csv.
Re-runs the exact strategy logic (ghost wick, SL/TP walk-forward, PnL) and
reports any discrepancy between recorded and re-derived values.
"""

import pandas as pd
import numpy as np

# ── strategy parameters (must match stra-sweep-tp-leverage.py) ──────────────
GHOST_RATIO          = 5.0
MIN_WICK_ABSOLUTE    = 10
USE_COMBINED         = False
MIN_WICK_PERCENTAGE  = 0.003
SL_PERCENTAGE        = 0.015
TP_MULTIPLIER        = 6
SWEEP_LOOKBACK       = 10
SWEEP_SCAN_LIMIT     = 10
SWEEP_WICK_RATIO     = 0.1
RISK_LONG            = 0.9
RISK_SHORT           = 0.9
INITIAL_CAPITAL      = 1000.0
ENTRY_FEE            = 0.001
EXIT_FEE             = 0.001
USE_LEVERAGE         = True
LEVERAGE             = 10
MODEL_LIQUIDATION    = False
USE_TREND_FILTER     = True
TREND_MA_PERIOD      = 200
AVOID_DAYS           = ['Friday', 'Saturday']
AVOID_HOURS          = []
TIMEOUT_CANDLES      = 48   # max candles after entry (exclusive)

PRICE_TOL  = 0.05           # allowed price difference in $
PNL_TOL    = 0.50           # allowed PnL difference in $

# ── helpers ─────────────────────────────────────────────────────────────────

def detect_ghost_wick(candle):
    body        = abs(candle['Close'] - candle['Open'])
    upper_wick  = candle['High']  - max(candle['Open'], candle['Close'])
    lower_wick  = min(candle['Open'], candle['Close']) - candle['Low']
    if body < 1:
        return None
    if upper_wick > body * GHOST_RATIO and candle['Close'] < candle['Open']:
        return {'type': 'BEARISH', 'wick': upper_wick}
    if lower_wick > body * GHOST_RATIO and candle['Close'] > candle['Open']:
        return {'type': 'BULLISH', 'wick': lower_wick}
    return None

def check_signal(candle):
    ghost = detect_ghost_wick(candle)
    if not ghost:
        return None
    min_wick = (max(candle['Close'] * MIN_WICK_PERCENTAGE, MIN_WICK_ABSOLUTE)
                if USE_COMBINED else MIN_WICK_ABSOLUTE)
    return ghost if ghost['wick'] > min_wick else None

def is_time_allowed(ts):
    return ts.hour not in AVOID_HOURS and ts.strftime('%A') not in AVOID_DAYS

def find_last_sweep_level(df, idx, direction):
    current_price = df.iloc[idx]['Close']
    scan_start    = max(SWEEP_LOOKBACK, idx - SWEEP_SCAN_LIMIT)
    if direction == 'LONG':
        for j in range(idx - 1, scan_start - 1, -1):
            candle    = df.iloc[j]
            prev_high = df['High'].iloc[max(0, j - SWEEP_LOOKBACK):j].max() if j > 0 else 0
            upper_wick = candle['High'] - max(candle['Open'], candle['Close'])
            body       = abs(candle['Close'] - candle['Open'])
            if (candle['High'] > prev_high and body > 0
                    and upper_wick >= body * SWEEP_WICK_RATIO
                    and candle['High'] > current_price):
                return candle['High']
    else:
        for j in range(idx - 1, scan_start - 1, -1):
            candle   = df.iloc[j]
            prev_low = df['Low'].iloc[max(0, j - SWEEP_LOOKBACK):j].min() if j > 0 else float('inf')
            lower_wick = min(candle['Open'], candle['Close']) - candle['Low']
            body       = abs(candle['Close'] - candle['Open'])
            if (candle['Low'] < prev_low and body > 0
                    and lower_wick >= body * SWEEP_WICK_RATIO
                    and candle['Low'] < current_price):
                return candle['Low']
    return None

def pnl_calc(direction, entry, exit_price, size):
    gross = ((exit_price - entry) * size if direction == 'LONG'
             else (entry - exit_price) * size)
    fees  = entry * size * ENTRY_FEE + exit_price * size * EXIT_FEE
    return gross - fees

def sizing(capital, entry, stop):
    stop_dist  = abs(entry - stop)
    risk_amt   = capital * (RISK_LONG if True else RISK_SHORT)   # same value here
    size       = risk_amt / stop_dist if stop_dist > 0 else 0
    max_notional = capital * (LEVERAGE if USE_LEVERAGE else 1.0)
    capped = False
    if size * entry > max_notional:
        size   = max_notional / entry
        capped = True
    return size, capped

# ── load data ────────────────────────────────────────────────────────────────

df = pd.read_csv('data_BTCUSDT_4h.csv', parse_dates=['timestamp'])
df = df.sort_values('timestamp').reset_index(drop=True)
df['trend_ma'] = df['Close'].rolling(TREND_MA_PERIOD).mean()
ts_index = {ts: i for i, ts in enumerate(df['timestamp'])}

trades_df = pd.read_csv('trades_sweep_tp_leverage.csv', parse_dates=['entry_time', 'exit_time'])

# ── verify ───────────────────────────────────────────────────────────────────

issues   = []
ok_count = 0
capital  = INITIAL_CAPITAL   # track running balance to replicate sizing exactly

print(f"\n{'#':>4}  {'ENTRY TIME':<22} {'DIR':<6} {'CHECK':<8}  NOTES")
print("-" * 90)

for _, rec in trades_df.iterrows():
    num        = int(rec['number'])
    entry_time = rec['entry_time']
    rec_dir    = rec['direction']
    rec_entry  = rec['entry']
    rec_exit   = rec['exit']
    rec_target = rec['target']
    rec_result = rec['result']
    rec_pnl    = rec['pnl']

    problems = []

    # ── locate the entry candle ──────────────────────────────────────────────
    idx = ts_index.get(entry_time)
    if idx is None:
        problems.append(f"entry candle {entry_time} NOT FOUND in data")
        issues.append((num, entry_time, rec_dir, problems))
        capital += rec_pnl
        print(f"{num:>4}  {str(entry_time):<22} {rec_dir:<6} {'FAIL':<8}  {' | '.join(problems)}")
        continue

    candle = df.iloc[idx]

    # ── verify entry price ──────────────────────────────────────────────────
    if abs(candle['Close'] - rec_entry) > PRICE_TOL:
        problems.append(f"entry price: recorded={rec_entry:.2f} candle_close={candle['Close']:.2f}")

    # ── verify ghost wick signal ─────────────────────────────────────────────
    signal = check_signal(candle)
    if signal is None:
        problems.append("no ghost wick signal on entry candle")
    else:
        expected_dir = 'LONG' if signal['type'] == 'BEARISH' else 'SHORT'
        if expected_dir != rec_dir:
            problems.append(f"direction: recorded={rec_dir} signal={expected_dir}")

        # trend filter check
        if USE_TREND_FILTER and signal['type'] == 'BULLISH':
            trend_ma = candle['trend_ma']
            if pd.notna(trend_ma) and candle['Close'] > trend_ma:
                problems.append("trend filter should have BLOCKED this SHORT trade")

    # ── recompute stop / target ──────────────────────────────────────────────
    entry = candle['Close']
    if rec_dir == 'LONG':
        stop   = candle['Low'] * (1 - SL_PERCENTAGE)
        sweep  = find_last_sweep_level(df, idx, 'LONG')
        if sweep and sweep > entry:
            target, tp_src = sweep, 'SWEEP'
        else:
            target, tp_src = entry + (entry - stop) * TP_MULTIPLIER, 'FALLBACK'
    else:
        stop   = candle['High'] * (1 + SL_PERCENTAGE)
        sweep  = find_last_sweep_level(df, idx, 'SHORT')
        if sweep and sweep < entry:
            target, tp_src = sweep, 'SWEEP'
        else:
            target, tp_src = entry - (stop - entry) * TP_MULTIPLIER, 'FALLBACK'

    if abs(target - rec_target) > PRICE_TOL:
        problems.append(f"target: recorded={rec_target:.2f} derived={target:.2f} (tp_src={tp_src})")

    # ── walk forward: find exit ──────────────────────────────────────────────
    size, capped = sizing(capital, entry,
                          candle['Low'] * (1 - SL_PERCENTAGE) if rec_dir == 'LONG'
                          else candle['High'] * (1 + SL_PERCENTAGE))

    found_exit_price  = None
    found_exit_time   = None
    found_result      = None

    for fi in range(idx + 1, min(idx + TIMEOUT_CANDLES, len(df))):
        fc = df.iloc[fi]
        if rec_dir == 'LONG':
            if fc['Low'] <= stop:
                found_exit_price = stop
                found_exit_time  = fc['timestamp']
                found_result     = 'LOSS'
                break
            if fc['High'] >= target:
                found_exit_price = target
                found_exit_time  = fc['timestamp']
                found_result     = 'WIN'
                break
        else:
            if fc['High'] >= stop:
                found_exit_price = stop
                found_exit_time  = fc['timestamp']
                found_result     = 'LOSS'
                break
            if fc['Low'] <= target:
                found_exit_price = target
                found_exit_time  = fc['timestamp']
                found_result     = 'WIN'
                break

    if found_exit_price is None:
        exit_idx         = min(idx + TIMEOUT_CANDLES - 1, len(df) - 1)
        found_exit_price = df.iloc[exit_idx]['Close']
        found_exit_time  = df.iloc[exit_idx]['timestamp']
        found_result     = 'TIMEOUT'

    # ── compare exit ─────────────────────────────────────────────────────────
    if found_result != rec_result:
        problems.append(f"result: recorded={rec_result} derived={found_result}")

    if abs(found_exit_price - rec_exit) > PRICE_TOL:
        problems.append(f"exit price: recorded={rec_exit:.4f} derived={found_exit_price:.4f}")

    if found_exit_time != rec['exit_time']:
        problems.append(f"exit time: recorded={rec['exit_time']} derived={found_exit_time}")

    # ── compare PnL ──────────────────────────────────────────────────────────
    derived_pnl = pnl_calc(rec_dir, entry, found_exit_price, size)
    if abs(derived_pnl - rec_pnl) > PNL_TOL:
        problems.append(f"PnL: recorded={rec_pnl:.4f} derived={derived_pnl:.4f} "
                        f"(size={size:.6f} capped={capped})")

    # ── update running capital ────────────────────────────────────────────────
    capital += rec_pnl   # use recorded PnL so sizing stays in sync with original run

    status = 'OK' if not problems else 'FAIL'
    if problems:
        issues.append((num, entry_time, rec_dir, problems))
        print(f"{num:>4}  {str(entry_time):<22} {rec_dir:<6} {'FAIL':<8}  {problems[0]}")
        for p in problems[1:]:
            print(f"{'':>4}  {'':22} {'':6} {'':8}  {p}")
    else:
        ok_count += 1
        print(f"{num:>4}  {str(entry_time):<22} {rec_dir:<6} {'OK':<8}")

# ── summary ──────────────────────────────────────────────────────────────────
total = len(trades_df)
print("\n" + "=" * 90)
print(f"RESULT: {ok_count}/{total} trades verified OK   |   {len(issues)} with issues")
if issues:
    print(f"\nFailing trades: {[i[0] for i in issues]}")
print("=" * 90)
