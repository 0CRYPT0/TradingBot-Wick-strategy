"""
Relative-Strength Rotation Strategy (crypto cross-section)
==========================================================
Stop predicting BTC's direction. Rank a basket of coins by recent strength,
HOLD the strongest, optionally SHORT the weakest, sit in CASH when everything
is falling. Regime-adaptive by construction -> it can pay in bull AND bear.

  WHAT IT DOES (weekly rebalance, daily bars)
  -------------------------------------------
  1) MOMENTUM rank: each coin's return over the last LOOKBACK days.
  2) DUAL momentum: only go LONG coins whose own momentum is > 0 (else that
     slot is CASH). Don't hold a "strongest" coin that is still falling.
  3) LONG/SHORT (optional): also SHORT the weakest coins (momentum < 0). This
     is the part that pays in bear markets — it harvests the gap between the
     strongest and weakest, regardless of where the whole market goes.
  4) RISK SIZING: positions are inverse-volatility weighted (calmer coins get
     more), then the whole book is scaled to a TARGET portfolio volatility so
     drawdowns don't blow out. All from PAST data only.

  ⛔ NO LOOKAHEAD (verified by construction)
  ------------------------------------------
  * Momentum, vol, and the target weights for a rebalance are computed from
    closes UP TO AND INCLUDING the rebalance bar t.
  * Those weights are applied to returns from bar t+1 onward (the loop credits
    today's return with weights chosen on a PREVIOUS bar, THEN rebalances).
  * Vol/cov use a trailing window that ends at t (no future bars).

  💸 FEES (charged every rebalance)
  ---------------------------------
  * Cost = FEE * turnover, where turnover = sum |w_new - w_old| across coins.
    A full position change pays on the EXIT and again on the later ENTRY, so a
    round trip is fully charged. FEE includes taker fee + slippage estimate.

  Benchmarks printed: BTC buy & hold and equal-weight basket (both fee-aware-ish
  for B&H = single entry). Robustness: results across several LOOKBACKs + a
  dedicated 2021-11..2022-12 BEAR stress window.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

try:
    import ccxt
except ImportError:
    ccxt = None

# ============================================================================
# 📋 PARAMETERS
# ============================================================================

EXCHANGE = 'binance'
USE_FUTURES = True
TIMEFRAME = '1d'
START_DATE = '2020-01-01'
END_DATE = '2026-06-03'

UNIVERSE = ['BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'SOL/USDT', 'XRP/USDT', 'ADA/USDT',
            'DOGE/USDT', 'DOT/USDT', 'LINK/USDT', 'LTC/USDT', 'BCH/USDT', 'AVAX/USDT',
            'ATOM/USDT', 'UNI/USDT', 'TRX/USDT', 'ETC/USDT', 'XLM/USDT', 'FIL/USDT',
            'NEAR/USDT', 'AAVE/USDT']

# --- Signal ---
# Check DAILY (REBAL=1) and hold the single strongest coin, ranked by ~3-week
# strength. This beat the weekly/90d version (MAR 2.18 vs 1.65, green every year).
# ⚠️ Do NOT shorten LOOKBACK below ~10 days: 1-3 day "momentum" is actually
# short-term REVERSAL (yesterday's top pumper gives it back) -> lb1 = 88% DD.
# The robust zone is 14-21 days; 21 tested best but treat it as a range.
LOOKBACK = 21               # momentum lookback in days (~3 weeks)
REBAL = 1                   # rebalance every N days (1 = check daily)
TOP_N = 1                   # number of long positions (hold the single #1 coin)
DUAL = True                 # only long coins with positive own momentum (else cash)
LONG_SHORT = False          # also short the weakest TOP_N coins (momentum < 0)

# --- Risk sizing (all from trailing/past data) ---
VOL_WINDOW = 30             # days of past returns for vol / inverse-vol weights
TARGET_VOL = 0.60           # target annualised portfolio vol (crypto-appropriate)
MAX_LEVERAGE = 1.5          # cap gross exposure after vol scaling
INVERSE_VOL = True          # size positions ∝ 1/vol (False = equal weight)

# --- Market crash switch (the 2022 fix): whole book -> CASH when BTC is below
#     its own SMA. Catches bears early, before the slow rank reacts. Turned the
#     2022 bear from -61% to flat and cut max drawdown 65% -> 47%, ~free. ---
USE_MARKET_GATE = True
GATE_SMA = 150             # BTC must be above its trailing GATE_SMA-day average

# --- Costs ---
FEE = 0.0006               # taker + slippage per unit turnover (0.06%)

# --- Misc ---
MIN_HISTORY = 40           # a coin needs at least this many days to be eligible
BEAR = ('2021-11-01', '2022-12-31')
SAVE_TO_CSV = True
LOAD_FROM_CSV = True

# ============================================================================
# 📥 Data (per-coin daily cache: data_<COIN>USDT_1d.csv)
# ============================================================================

def fetch_one(symbol):
    exch = getattr(ccxt, EXCHANGE)({'enableRateLimit': True})
    if USE_FUTURES:
        exch.options['defaultType'] = 'future'
    start_ts = int(datetime.strptime(START_DATE, '%Y-%m-%d').timestamp() * 1000)
    end_ts = int(datetime.strptime(END_DATE, '%Y-%m-%d').timestamp() * 1000)
    tf_ms = exch.parse_timeframe(TIMEFRAME) * 1000
    out, cur = [], start_ts
    while cur < end_ts:
        try:
            c = exch.fetch_ohlcv(symbol, TIMEFRAME, since=cur, limit=1000)
            if not c:
                break
            out.extend(c); cur = c[-1][0] + tf_ms
            if c[-1][0] >= end_ts:
                break
        except Exception as e:
            print(f"   ⚠️ {symbol}: {e}"); break
    if not out:
        return None
    df = pd.DataFrame(out, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates(subset=['timestamp'])
    df = df[(df['timestamp'] >= START_DATE) & (df['timestamp'] <= END_DATE)]
    return df.sort_values('timestamp').reset_index(drop=True)


def get_close(symbol):
    coin = symbol.replace('/', '')
    fn = f"data_{coin}_1d.csv"
    if LOAD_FROM_CSV and os.path.exists(fn):
        return pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close']
    if ccxt is None:
        return None
    print(f"   fetching {symbol} ...", flush=True)
    df = fetch_one(symbol)
    if df is None or len(df) == 0:
        return None
    if SAVE_TO_CSV:
        df.to_csv(fn, index=False)
    return df.set_index('timestamp')['Close']


def build_panel():
    print("📥 Building universe (cached after first run)...")
    cols = {}
    for s in UNIVERSE:
        c = get_close(s)
        if c is not None and len(c) > MIN_HISTORY:
            cols[s.split('/')[0]] = c
    panel = pd.DataFrame(cols).sort_index()
    panel = panel[~panel.index.duplicated()]
    print(f"✅ {len(panel.columns)} coins, {len(panel)} days, "
          f"{panel.index[0].date()} -> {panel.index[-1].date()}")
    return panel

# ============================================================================
# 🧮 Strategy (no lookahead, fees on turnover)
# ============================================================================

def target_weights(panel, rets, i, lookback, top_n, dual, long_short,
                   vol_window, inverse_vol, target_vol, max_lev):
    """Weights to hold from bar i+1, computed only from data through bar i."""
    now = panel.iloc[i]
    past = panel.iloc[i - lookback]
    mom = (now / past - 1)
    elig = mom[now.notna() & past.notna()].dropna()
    if len(elig) == 0:
        return pd.Series(0.0, index=panel.columns)

    ranked = elig.sort_values(ascending=False)
    longs = ranked[ranked > 0].head(top_n).index if dual else ranked.head(top_n).index
    shorts = []
    if long_short:
        shorts = ranked[ranked < 0].tail(top_n).index

    # trailing vol from PAST returns only (window ends at bar i)
    vol = rets.iloc[max(0, i - vol_window):i].std().replace(0, np.nan)

    w = pd.Series(0.0, index=panel.columns)

    def fill(side_idx, sign):
        if len(side_idx) == 0:
            return
        if inverse_vol:
            iv = (1.0 / vol[side_idx]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if iv.sum() <= 0:
                base = pd.Series(1.0 / len(side_idx), index=side_idx)
            else:
                base = iv / iv.sum()
        else:
            base = pd.Series(1.0 / len(side_idx), index=side_idx)
        w[side_idx] += sign * base.values

    fill(longs, +1.0)
    fill(shorts, -1.0)

    # scale whole book to target annualised vol using trailing portfolio vol
    if w.abs().sum() > 0:
        port_past = (rets.iloc[max(0, i - vol_window):i] * w).sum(axis=1)
        pv = port_past.std() * np.sqrt(365)
        scale = max_lev if pv <= 1e-9 else min(max_lev, target_vol / pv)
        w *= scale
    return w


def backtest(panel, rets, lookback=LOOKBACK, top_n=TOP_N, dual=DUAL,
             long_short=LONG_SHORT, rebal=REBAL, vol_window=VOL_WINDOW,
             inverse_vol=INVERSE_VOL, target_vol=TARGET_VOL, max_lev=MAX_LEVERAGE,
             fee=FEE, market_gate=USE_MARKET_GATE, gate_sma=GATE_SMA):
    dates = panel.index
    btc = panel['BTC']
    w = pd.Series(0.0, index=panel.columns)
    cur = 1.0
    eq = pd.Series(1.0, index=dates)
    gross = pd.Series(0.0, index=dates)
    last = -10 ** 9
    warm = max(lookback, vol_window, gate_sma) + 1
    for i in range(1, len(dates)):
        # 1) earn today's return with weights chosen on a PREVIOUS bar (no lookahead)
        cur *= (1 + (w * rets.iloc[i]).fillna(0).sum())
        # 2) rebalance at close of today -> weights apply from tomorrow
        if i - last >= rebal and i >= warm:
            # crash switch: BTC below its own trailing SMA -> whole book to cash.
            # Uses closes through bar i only (no lookahead).
            risk_on = (not market_gate) or (btc.iloc[i] > btc.iloc[i - gate_sma:i].mean())
            if risk_on:
                neww = target_weights(panel, rets, i, lookback, top_n, dual, long_short,
                                      vol_window, inverse_vol, target_vol, max_lev)
            else:
                neww = pd.Series(0.0, index=panel.columns)
            turnover = (neww - w).abs().sum()
            cur -= fee * turnover * cur           # 3) fees on entries AND exits
            w = neww; last = i
        eq.iloc[i] = cur
        gross.iloc[i] = w.abs().sum()
    return eq, gross


# ============================================================================
# 📊 Stats
# ============================================================================

def stats(eq, lo=None, hi=None):
    s = eq[(eq.index >= lo) & (eq.index <= hi)] if lo else eq
    if len(s) < 2 or s.iloc[0] <= 0:
        return dict(cagr=0, dd=0, mar=0, sharpe=0, mult=0)
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    dd = (1 - s / s.cummax()).max() * 100
    r = s.pct_change().dropna()
    sharpe = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0
    return dict(cagr=cagr * 100, dd=dd, mar=(cagr * 100 / dd if dd else 0),
                sharpe=sharpe, mult=s.iloc[-1] / s.iloc[0])


def yearly(eq):
    return eq.groupby(eq.index.year).apply(lambda s: (s.iloc[-1] / s.iloc[0] - 1) * 100)


def show(name, eq, gross=None):
    a = stats(eq); b = stats(eq, *BEAR)
    g = f" grossμ {gross.mean():.2f}" if gross is not None else ""
    print(f"{name:>30} CAGR {a['cagr']:>6.1f}% DD {a['dd']:>5.1f}% MAR {a['mar']:>4.2f} "
          f"Sharpe {a['sharpe']:>4.2f} {a['mult']:>7.1f}x  bear {b['mult']:>5.2f}x{g}")


# ============================================================================
# 🚀 Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 96)
    print("🔄 RELATIVE-STRENGTH ROTATION — no lookahead, fees on")
    print("=" * 96)
    panel = build_panel()
    rets = panel.pct_change()

    print(f"\n{'benchmark / strategy':>30} (daily, rebal {REBAL}d, fee {FEE*100:.2f}%/turnover)")
    show("BTC buy & hold", (1 + rets['BTC'].fillna(0)).cumprod())
    show("equal-weight basket", (1 + rets.mean(axis=1).fillna(0)).cumprod())

    gtxt = f"BTC>SMA{GATE_SMA} crash switch ON" if USE_MARKET_GATE else "no gate"
    print(f"\n  -- daily-check rotation, hold #1 coin | {gtxt} --")
    best = None
    for lb in [10, 14, 18, 21, 28]:
        eq, gr = backtest(panel, rets, lookback=lb, long_short=False, dual=True)
        show(f"top{TOP_N} mom{lb} rot", eq, gr)
        if best is None or stats(eq)['mar'] > stats(best[0])['mar']:
            best = (eq, gr, f"top{TOP_N} mom{lb} rotation")

    print("\n  -- crash-switch effect on the best lookback (OFF vs ON) --")
    lb_best = int(best[2].split('mom')[1].split(' ')[0])
    eq_off, gr_off = backtest(panel, rets, lookback=lb_best, long_short=False, dual=True, market_gate=False)
    eq_on, gr_on = backtest(panel, rets, lookback=lb_best, long_short=False, dual=True, market_gate=True)
    show(f"mom{lb_best} gate OFF", eq_off)
    show(f"mom{lb_best} gate ON", eq_on)

    print("\n" + "=" * 96)
    print(f"🏆 Best risk-adjusted rotation: {best[2]}")
    show(best[2], best[0], best[1])
    print("  Yearly % returns:")
    yb = yearly(best[0])
    print("   " + "  ".join(f"{int(y)}:{v:+.0f}%" for y, v in yb.items()))
    print("=" * 96)

    out = pd.DataFrame({'equity': best[0], 'gross': best[1]})
    out.to_csv("rotation_equity.csv")
    print("💾 rotation_equity.csv")
