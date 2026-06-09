"""
BACKTEST — Daily Relative-Strength Rotation  (simple version)
=============================================================
The whole strategy, every day:
  1) If BTC is BELOW its 150-day average  -> hold CASH.
  2) Else rank ~20 coins by their last-21-day return and HOLD THE SINGLE
     STRONGEST one (must be positive, else CASH).
  3) Size it to a target volatility (calmer coin = bigger size), capped at
     MAX_LEVERAGE. That's it. Long-only, spot-friendly, no shorting.

NO LOOKAHEAD: every decision uses closes up to & including today; the chosen
coin earns from tomorrow. FEES are charged on every switch (sell + buy).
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
# 📋 CONFIG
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

LOOKBACK = 21              # rank coins by their last-21-day return
GATE_SMA = 60             # only invest when BTC is above its 150-day average
VOL_WINDOW = 30            # trailing window for the volatility estimate
TARGET_VOL = 0.60          # target annual vol of the position (lower = calmer)
MAX_LEVERAGE = 1.0         # 1.0 = spot (never more than fully invested)
FEE = 0.001               # taker + slippage per unit turnover (0.06%)

INITIAL_CAPITAL = 10000
BEAR = ('2021-11-01', '2022-12-31')   # bear-market stress window

_BARS = {'1d': 365, '12h': 730, '8h': 1095, '6h': 1460, '4h': 2190,
         '2h': 4380, '1h': 8760, '30m': 17520, '15m': 35040, '5m': 105120}
BARS_PER_YEAR = _BARS.get(TIMEFRAME, 365)

# ============================================================================
# 📥 Data — per-coin cache: data_<COIN>USDT_<TIMEFRAME>.csv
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
    fn = f"data_{symbol.replace('/', '')}_{TIMEFRAME}.csv"
    if os.path.exists(fn):
        return pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close']
    if ccxt is None:
        return None
    print(f"   fetching {symbol} ...", flush=True)
    df = fetch_one(symbol)
    if df is None or len(df) == 0:
        return None
    df.to_csv(fn, index=False)
    return df.set_index('timestamp')['Close']


def build_panel():
    print("📥 Loading universe (cached after first run)...")
    cols = {}
    for s in UNIVERSE:
        c = get_close(s)
        if c is not None and len(c) > LOOKBACK + 5:
            cols[s.split('/')[0]] = c
    panel = pd.DataFrame(cols).sort_index()
    panel = panel[~panel.index.duplicated()]
    print(f"✅ {len(panel.columns)} coins, {len(panel)} days, "
          f"{panel.index[0].date()} -> {panel.index[-1].date()}")
    return panel

# ============================================================================
# 🔁 The backtest  (one position at a time — simple)
# ============================================================================

def run_backtest(panel):
    dates = panel.index
    rets = panel.pct_change()
    btc = panel['BTC']
    warm = max(LOOKBACK, VOL_WINDOW, GATE_SMA) + 1

    capital = float(INITIAL_CAPITAL)
    coin = None            # coin currently held (None = cash)
    weight = 0.0           # fraction of capital in that coin
    equity = pd.Series(np.nan, index=dates)
    held_log, trades = [], []
    open_t = None

    for i in range(len(dates)):
        d = dates[i]
        # 1) EARN today's return on yesterday's position (no lookahead)
        if i > 0 and coin is not None:
            r = rets[coin].iloc[i]
            r = 0.0 if pd.isna(r) else float(r)
            before = capital
            capital *= (1 + weight * r)
            if open_t is not None:
                open_t['pnl'] += capital - before

        # 2) DECIDE at today's close
        target, reason = None, 'cash'
        if i >= warm:
            if btc.iloc[i] <= btc.iloc[i - GATE_SMA:i].mean():
                reason = 'BTC below 150d -> cash'
            else:
                mom = panel.iloc[i] / panel.iloc[i - LOOKBACK] - 1
                mom = mom[panel.iloc[i].notna() & panel.iloc[i - LOOKBACK].notna()].dropna()
                mom = mom[mom > 0]
                if len(mom) == 0:
                    reason = 'no coin trending up -> cash'
                else:
                    target = mom.idxmax()
                    reason = f'strongest +{mom[target]*100:.0f}% / {LOOKBACK}d'

        # 3) size the target to target-vol, capped at MAX_LEVERAGE
        new_weight = 0.0
        if target is not None:
            v = rets[target].iloc[i - VOL_WINDOW:i].std() * np.sqrt(BARS_PER_YEAR)
            new_weight = MAX_LEVERAGE if v <= 1e-9 else min(MAX_LEVERAGE, TARGET_VOL / v)

        # 4) fees on the change, and log the trade when the coin changes
        if i >= warm:
            turnover = abs(new_weight - weight) if target == coin else (weight + new_weight)
            capital -= FEE * turnover * capital
            if target != coin:
                if open_t is not None:                         # close the old coin
                    open_t['exit_date'] = d
                    open_t['exit_price'] = float(panel[coin].iloc[i])
                    open_t['exit_reason'] = reason if target is None else f'rotated -> {target}'
                    trades.append(open_t); open_t = None
                if target is not None:                          # open the new coin
                    open_t = {'coin': target, 'entry_date': d,
                              'entry_price': float(panel[target].iloc[i]),
                              'size_pct': round(new_weight * 100, 1), 'pnl': 0.0,
                              'exit_reason': ''}
                coin = target
            weight = new_weight

        equity.iloc[i] = capital
        held_log.append((d, coin if coin else 'CASH', round(weight, 3), reason))

    if open_t is not None:
        open_t['exit_date'] = dates[-1]
        open_t['exit_price'] = float(panel[coin].iloc[-1])
        open_t['exit_reason'] = 'still open (end)'
        trades.append(open_t)

    return equity, pd.DataFrame(held_log, columns=['date', 'coin', 'weight', 'reason']), _trades_df(trades)


def _trades_df(trades):
    if not trades:
        return pd.DataFrame()
    df = pd.DataFrame(trades)
    df['days'] = (df['exit_date'] - df['entry_date']).dt.days + 1
    df['move_%'] = ((df['exit_price'] / df['entry_price'] - 1) * 100).round(2)
    df['pnl_$'] = df['pnl'].round(2)
    df['result'] = np.where(df['pnl_$'] > 0, 'WIN', 'LOSS')
    return df[['coin', 'entry_date', 'exit_date', 'days', 'entry_price',
               'exit_price', 'move_%', 'size_pct', 'pnl_$', 'result', 'exit_reason']]

# ============================================================================
# 📊 Stats / reporting
# ============================================================================

def stats(eq, lo=None, hi=None):
    s = eq[(eq.index >= lo) & (eq.index <= hi)] if lo else eq
    s = s.dropna()
    if len(s) < 2 or s.iloc[0] <= 0:
        return dict(cagr=0, dd=0, mar=0, sharpe=0, mult=0)
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    dd = (1 - s / s.cummax()).max() * 100
    r = s.pct_change().dropna()
    sharpe = r.mean() / r.std() * np.sqrt(BARS_PER_YEAR) if r.std() > 0 else 0
    return dict(cagr=cagr * 100, dd=dd, mar=(cagr * 100 / dd if dd else 0),
                sharpe=sharpe, mult=s.iloc[-1] / s.iloc[0])


def calendar(eq):
    eq = eq.dropna()
    mret = eq.resample('ME').last().pct_change()
    mret.iloc[0] = eq.resample('ME').last().iloc[0] / INITIAL_CAPITAL - 1
    df = pd.DataFrame({'r': mret * 100})
    df['y'] = df.index.year; df['m'] = df.index.month
    piv = df.pivot_table(index='y', columns='m', values='r')
    mon = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    print("\n📅 MONTHLY RETURNS (%)")
    print("year " + "".join(f"{x:>7}" for x in mon) + f"{'YEAR':>8}")
    for y, row in piv.iterrows():
        cells, mult = "", 1.0
        for k in range(1, 13):
            v = row.get(k, np.nan)
            cells += f"{v:>7.1f}" if pd.notna(v) else f"{'·':>7}"
            if pd.notna(v):
                mult *= 1 + v / 100
        print(f"{y} {cells}{(mult-1)*100:>7.0f}%")


def main():
    print("=" * 78)
    print("🔄 DAILY ROTATION — hold the strongest coin, cash in downtrends")
    print(f"   {len(UNIVERSE)} coins | top {LOOKBACK}d strength | BTC>{GATE_SMA}d gate "
          f"| vol {TARGET_VOL:.0%} lev {MAX_LEVERAGE} | fee {FEE*100:.2f}%")
    print("=" * 78)
    panel = build_panel()
    rets = panel.pct_change()
    eq, held, trades = run_backtest(panel)
    btc_eq = INITIAL_CAPITAL * (1 + rets['BTC'].fillna(0)).cumprod()

    a, b = stats(eq), stats(btc_eq)
    print(f"\n{'':<16}{'STRATEGY':>14}{'BTC hold':>14}")
    print(f"{'Final $':<16}{eq.dropna().iloc[-1]:>14,.0f}{btc_eq.iloc[-1]:>14,.0f}")
    print(f"{'CAGR':<16}{a['cagr']:>13.1f}%{b['cagr']:>13.1f}%")
    print(f"{'Max drawdown':<16}{a['dd']:>13.1f}%{b['dd']:>13.1f}%")
    print(f"{'MAR':<16}{a['mar']:>14.2f}{b['mar']:>14.2f}")
    print(f"{'Sharpe':<16}{a['sharpe']:>14.2f}{b['sharpe']:>14.2f}")
    print(f"{'2022 bear':<16}{stats(eq, *BEAR)['mult']:>13.2f}x{stats(btc_eq, *BEAR)['mult']:>13.2f}x")

    yb = eq.groupby(eq.index.year).apply(lambda s: (s.dropna().iloc[-1] / s.dropna().iloc[0] - 1) * 100)
    print("\nYearly %: " + "  ".join(f"{int(y)}:{v:+.0f}" for y, v in yb.items()))

    if len(trades):
        wins = trades[trades.result == 'WIN']
        pf = wins['pnl_$'].sum() / abs(trades[trades.result == 'LOSS']['pnl_$'].sum() or 1)
        print(f"\nTrades {len(trades)} | win {len(wins)/len(trades)*100:.0f}% | PF {pf:.2f} | "
              f"avg hold {trades['days'].mean():.0f}d | cash {round((held.coin=='CASH').mean()*100)}% of days")

    calendar(eq)

    eq.to_frame('equity').to_csv("rotation_equity.csv")
    held.to_csv("rotation_holdings.csv", index=False)
    trades.to_csv("rotation_trades.csv", index=False)
    print("\n💾 rotation_equity.csv | rotation_holdings.csv | rotation_trades.csv")
    plot(eq, btc_eq, held)
    print("=" * 78)


def plot(eq, btc_eq, held):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    eq = eq.dropna(); dd = (eq / eq.cummax() - 1) * 100
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})
    ax1.plot(eq.index, eq, color='#0b8457', lw=1.5, label='Rotation')
    ax1.plot(btc_eq.index, btc_eq, color='#f7931a', lw=1.2, alpha=.8, label='BTC hold')
    ax1.set_yscale('log'); ax1.legend(); ax1.grid(alpha=.25, which='both')
    ax1.set_title('Daily rotation vs BTC ($10k start, fees on, no lookahead)')
    ax2.fill_between(dd.index, dd, 0, color='#c0392b', alpha=.5)
    ax2.set_ylabel('Drawdown %'); ax2.grid(alpha=.25)
    fig.tight_layout(); fig.savefig("rotation_curve.png", dpi=130)
    print("📈 rotation_curve.png saved")


if __name__ == "__main__":
    main()
