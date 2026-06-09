"""Effect of universe size on the rotation strategy. Gate=60, all else constant."""
import pandas as pd, numpy as np, os

BASE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
        'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
EXTRA = ['NEO','IOTA','ALGO','VET','THETA','XTZ','ZEC','DASH','WAVES','BAT',
         'QTUM','ONT','ZIL','RVN','ICX','OMG','KAVA','BAND','IOST','ENJ',
         'MANA','SAND','CHZ','ANKR','FTM','EGLD','KSM','RUNE','SUSHI','YFI',
         'CRV','SNX','COMP','MKR','GRT','1INCH','AXS','GALA','ROSE','ONE',
         'AR','DYDX','IMX','GMT','APE','OP','ARB','INJ','LDO','SUI','SEI',
         'APT','ORDI','WLD','JUP']

LOOKBACK, GATE_SMA, VOL_WINDOW = 21, 60, 30
TARGET_VOL, MAX_LEVERAGE, FEE = 0.60, 1.0, 0.001
INITIAL_CAPITAL, BARS_PER_YEAR = 10000, 365
BEAR = ('2021-11-01', '2022-12-31')

def load(sym):
    fn = f"data_{sym}USDT_1d.csv"
    if not os.path.exists(fn):
        return None
    return pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close']

def panel_for(coins):
    cols = {}
    for s in coins:
        c = load(s)
        if c is not None and len(c) > LOOKBACK + 5:
            cols[s] = c
    p = pd.DataFrame(cols).sort_index()
    return p[~p.index.duplicated()]

def run(panel):
    dates = panel.index
    rets = panel.pct_change()
    btc = panel['BTC']
    warm = max(LOOKBACK, VOL_WINDOW, GATE_SMA) + 1
    capital, coin, weight = float(INITIAL_CAPITAL), None, 0.0
    equity = pd.Series(np.nan, index=dates)
    nsw = 0
    for i in range(len(dates)):
        if i > 0 and coin is not None:
            r = rets[coin].iloc[i]
            capital *= (1 + weight * (0.0 if pd.isna(r) else float(r)))
        target = None
        if i >= warm and btc.iloc[i] > btc.iloc[i - GATE_SMA:i].mean():
            mom = panel.iloc[i] / panel.iloc[i - LOOKBACK] - 1
            mom = mom[panel.iloc[i].notna() & panel.iloc[i - LOOKBACK].notna()].dropna()
            mom = mom[mom > 0]
            if len(mom):
                target = mom.idxmax()
        nw = 0.0
        if target is not None:
            v = rets[target].iloc[i - VOL_WINDOW:i].std() * np.sqrt(BARS_PER_YEAR)
            nw = MAX_LEVERAGE if v <= 1e-9 else min(MAX_LEVERAGE, TARGET_VOL / v)
        if i >= warm:
            turn = abs(nw - weight) if target == coin else (weight + nw)
            capital -= FEE * turn * capital
            if target != coin:
                nsw += 1; coin = target
            weight = nw
        equity.iloc[i] = capital
    return equity, nsw

def stats(s, lo=None, hi=None):
    if lo:
        s = s[(s.index >= lo) & (s.index <= hi)]
    s = s.dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
    dd = (1 - s / s.cummax()).max() * 100
    r = s.pct_change().dropna()
    sh = r.mean() / r.std() * np.sqrt(BARS_PER_YEAR) if r.std() > 0 else 0
    return cagr * 100, dd, (cagr * 100 / dd if dd else 0), sh, s.iloc[-1], s.iloc[-1] / s.iloc[0]

# build progressively larger universes (align to a common start once warm)
sizes = [20, 30, 40, 55, 75]
print(f"{'universe':>9}{'coins':>7}{'Final$':>12}{'CAGR%':>8}{'MaxDD%':>8}{'MAR':>7}{'Shrp':>6}{'2022bear':>10}{'switch':>8}")
print('-' * 75)
for n in sizes:
    coins = BASE + EXTRA[:max(0, n - 20)]
    p = panel_for(coins)
    eq, nsw = run(p)
    cagr, dd, mar, sh, fin, _ = stats(eq)
    bearmult = stats(eq, *BEAR)[5]
    print(f"{n:>9}{len(p.columns):>7}{fin:>12,.0f}{cagr:>8.1f}{dd:>8.1f}{mar:>7.2f}{sh:>6.2f}{bearmult:>9.2f}x{nsw:>8}")
