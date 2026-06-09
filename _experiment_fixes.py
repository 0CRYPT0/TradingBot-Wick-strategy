"""
Re-run the rotation strategy with candidate loss-reduction tweaks and compare.
Reuses cached data_<COIN>_1d.csv panels. No lookahead preserved.
"""
import pandas as pd, numpy as np, os

UNIVERSE = ['BTC/USDT','ETH/USDT','BNB/USDT','SOL/USDT','XRP/USDT','ADA/USDT',
            'DOGE/USDT','DOT/USDT','LINK/USDT','LTC/USDT','BCH/USDT','AVAX/USDT',
            'ATOM/USDT','UNI/USDT','TRX/USDT','ETC/USDT','XLM/USDT','FIL/USDT',
            'NEAR/USDT','AAVE/USDT']
LOOKBACK, GATE_SMA, VOL_WINDOW = 21, 150, 30
TARGET_VOL, MAX_LEVERAGE, FEE = 0.60, 1.0, 0.001
INITIAL_CAPITAL = 10000
BARS_PER_YEAR = 365

def build_panel():
    cols = {}
    for s in UNIVERSE:
        fn = f"data_{s.replace('/','')}_1d.csv"
        if os.path.exists(fn):
            c = pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close']
            if len(c) > LOOKBACK + 5:
                cols[s.split('/')[0]] = c
    p = pd.DataFrame(cols).sort_index()
    return p[~p.index.duplicated()]

def run(panel, min_hold=0, rank_buffer=0.0, stop_loss=None,
        gate_sma=GATE_SMA, coin_sma=None):
    """min_hold: days you must keep a coin before rotating (unless stopped).
       rank_buffer: new coin must beat held coin's momentum by this frac to switch.
       stop_loss: if trade move from entry <= -stop_loss, force exit to cash.
       gate_sma: BTC regime SMA length.
       coin_sma: require a coin to trade above its own N-day SMA (entry filter +
                 trailing exit on the held coin)."""
    dates = panel.index
    rets = panel.pct_change()
    btc = panel['BTC']
    warm = max(LOOKBACK, VOL_WINDOW, gate_sma, coin_sma or 0) + 1
    capital = float(INITIAL_CAPITAL)
    coin, weight = None, 0.0
    equity = pd.Series(np.nan, index=dates)
    days_held, entry_price = 0, None
    n_switch = 0

    for i in range(len(dates)):
        if i > 0 and coin is not None:
            r = rets[coin].iloc[i]
            capital *= (1 + weight * (0.0 if pd.isna(r) else float(r)))

        target, in_uptrend = None, False
        if i >= warm:
            if btc.iloc[i] > btc.iloc[i - gate_sma:i].mean():
                in_uptrend = True
                mom = panel.iloc[i] / panel.iloc[i - LOOKBACK] - 1
                mom = mom[panel.iloc[i].notna() & panel.iloc[i - LOOKBACK].notna()].dropna()
                mom = mom[mom > 0]
                # per-coin trend filter: only coins above their own SMA are eligible
                if coin_sma is not None and len(mom):
                    sma = panel.iloc[i - coin_sma:i].mean()
                    mom = mom[panel.iloc[i][mom.index] > sma[mom.index]]
                if len(mom):
                    best = mom.idxmax()
                    if coin is not None and coin in mom.index:
                        held_mom = mom[coin]
                        if mom[best] < held_mom * (1 + rank_buffer) and days_held < 9999:
                            best = coin
                    if coin is not None and days_held < min_hold and coin in mom.index:
                        best = coin
                    target = best

        # stop loss check (uses today's close vs entry, acts at close -> next day flat)
        if stop_loss is not None and coin is not None and entry_price is not None:
            if panel[coin].iloc[i] / entry_price - 1 <= -stop_loss:
                target = None

        new_weight = 0.0
        if target is not None:
            v = rets[target].iloc[i - VOL_WINDOW:i].std() * np.sqrt(BARS_PER_YEAR)
            new_weight = MAX_LEVERAGE if v <= 1e-9 else min(MAX_LEVERAGE, TARGET_VOL / v)

        if i >= warm:
            turnover = abs(new_weight - weight) if target == coin else (weight + new_weight)
            capital -= FEE * turnover * capital
            if target != coin:
                n_switch += 1
                coin = target
                days_held = 0
                entry_price = panel[target].iloc[i] if target is not None else None
            else:
                days_held += 1
            weight = new_weight
        equity.iloc[i] = capital
    return equity, n_switch

def stats(s):
    s = s.dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    dd = (1 - s / s.cummax()).max() * 100
    r = s.pct_change().dropna()
    sharpe = r.mean() / r.std() * np.sqrt(BARS_PER_YEAR) if r.std() > 0 else 0
    return cagr * 100, dd, (cagr * 100 / dd if dd else 0), sharpe, s.iloc[-1]

panel = build_panel()
print(f"panel: {len(panel.columns)} coins, {len(panel)} days, {panel.index[0].date()}->{panel.index[-1].date()}\n")

configs = [
    ("BASELINE (daily rotate)",      dict()),
    ("coin>own 50d SMA",             dict(coin_sma=50)),
    ("coin>own 30d SMA",             dict(coin_sma=30)),
    ("coin>own 20d SMA",             dict(coin_sma=20)),
    ("coin>own 100d SMA",            dict(coin_sma=100)),
    ("faster BTC gate 100d",         dict(gate_sma=100)),
    ("faster BTC gate 50d",          dict(gate_sma=50)),
    ("coin>50SMA + gate100",         dict(coin_sma=50, gate_sma=100)),
    ("coin>50SMA + stop12",          dict(coin_sma=50, stop_loss=0.12)),
    ("coin>30SMA + buffer15",        dict(coin_sma=30, rank_buffer=0.15)),
]

print(f"{'config':<32}{'Final$':>12}{'CAGR%':>8}{'MaxDD%':>8}{'MAR':>7}{'Shrp':>6}{'switches':>10}")
print('-' * 83)
for name, kw in configs:
    eq, ns = run(panel, **kw)
    cagr, dd, mar, sh, fin = stats(eq)
    print(f"{name:<32}{fin:>12,.0f}{cagr:>8.1f}{dd:>8.1f}{mar:>7.2f}{sh:>6.2f}{ns:>10}")
