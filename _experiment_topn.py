"""Does holding the top-N strongest coins (vs top-1) smooth monthly returns?
Reports MONTHLY-balance metrics, not just CAGR/DD."""
import pandas as pd, numpy as np, os

BASE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
        'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
LOOKBACK, GATE_SMA, VOL_WINDOW = 21, 60, 30
TARGET_VOL, MAX_LEVERAGE, FEE = 0.60, 1.0, 0.001
INITIAL_CAPITAL, BARS_PER_YEAR = 10000, 365

def load(s):
    fn = f"data_{s}USDT_1d.csv"
    return pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')['Close'] if os.path.exists(fn) else None

def panel_for(coins):
    cols = {s: load(s) for s in coins if load(s) is not None and len(load(s)) > LOOKBACK + 5}
    p = pd.DataFrame(cols).sort_index()
    return p[~p.index.duplicated()]

def run(panel, topn=1, weighting='voltarget'):
    """Hold the top-N momentum coins. weighting:
       'voltarget' = each coin sized by TARGET_VOL/vol then /N (book-capped at MAX_LEV)
       'equal'     = 1/N each (book = MAX_LEV)."""
    dates = panel.index
    rets = panel.pct_change()
    btc = panel['BTC']
    warm = max(LOOKBACK, VOL_WINDOW, GATE_SMA) + 1
    capital = float(INITIAL_CAPITAL)
    cur_w = {}                      # coin -> weight currently held
    equity = pd.Series(np.nan, index=dates)
    for i in range(len(dates)):
        if i > 0 and cur_w:
            day = 0.0
            for c, w in cur_w.items():
                r = rets[c].iloc[i]
                day += w * (0.0 if pd.isna(r) else float(r))
            capital *= (1 + day)

        tgt_w = {}
        if i >= warm and btc.iloc[i] > btc.iloc[i - GATE_SMA:i].mean():
            mom = panel.iloc[i] / panel.iloc[i - LOOKBACK] - 1
            mom = mom[panel.iloc[i].notna() & panel.iloc[i - LOOKBACK].notna()].dropna()
            mom = mom[mom > 0]
            picks = list(mom.sort_values(ascending=False).index[:topn])
            for c in picks:
                if weighting == 'equal':
                    w = MAX_LEVERAGE / len(picks)
                else:
                    v = rets[c].iloc[i - VOL_WINDOW:i].std() * np.sqrt(BARS_PER_YEAR)
                    w = (MAX_LEVERAGE if v <= 1e-9 else min(MAX_LEVERAGE, TARGET_VOL / v)) / topn
                tgt_w[c] = w

        if i >= warm:
            # turnover = sum of absolute weight changes across union of coins
            allc = set(cur_w) | set(tgt_w)
            turn = sum(abs(tgt_w.get(c, 0.0) - cur_w.get(c, 0.0)) for c in allc)
            capital -= FEE * turn * capital
            cur_w = tgt_w
        equity.iloc[i] = capital
    return equity

def monthly_metrics(eq):
    eq = eq.dropna()
    m = eq.resample('ME').last().pct_change().dropna() * 100
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    dd = (1 - eq / eq.cummax()).max() * 100
    dr = eq.pct_change().dropna()
    sharpe = dr.mean() / dr.std() * np.sqrt(BARS_PER_YEAR)
    downside = dr[dr < 0].std()
    sortino = dr.mean() / downside * np.sqrt(BARS_PER_YEAR) if downside > 0 else 0
    # monthly balance
    posmonths = (m > 0).mean() * 100
    worst = m.min(); best = m.max()
    mstd = m.std()
    # concentration: share of total log-growth from the single best month
    # use sum of positive monthly returns; how much best month contributes
    pos_sum = m[m > 0].sum()
    top1_share = best / pos_sum * 100 if pos_sum > 0 else 0
    top3_share = m.nlargest(3).sum() / pos_sum * 100 if pos_sum > 0 else 0
    return dict(cagr=cagr*100, dd=dd, mar=cagr*100/dd, sharpe=sharpe, sortino=sortino,
                final=eq.iloc[-1], posM=posmonths, worstM=worst, bestM=best,
                mstd=mstd, t1=top1_share, t3=top3_share)

def run_tv(panel, topn, tv):
    global TARGET_VOL
    old = TARGET_VOL; TARGET_VOL = tv
    eq = run(panel, topn=topn)
    TARGET_VOL = old
    return eq

panel = panel_for(BASE)
configs = [
    ("top-1 tv0.6 (BASE)", dict(topn=1)),
    ("top-3 tv0.6",        dict(topn=3, tv=0.6)),
    ("top-3 tv0.9",        dict(topn=3, tv=0.9)),
    ("top-3 tv1.2",        dict(topn=3, tv=1.2)),
    ("top-3 tv1.5",        dict(topn=3, tv=1.5)),
    ("top-3 tv2.0",        dict(topn=3, tv=2.0)),
    ("top-2 tv1.2",        dict(topn=2, tv=1.2)),
    ("top-5 tv1.5",        dict(topn=5, tv=1.5)),
]
hdr = f"{'config':<20}{'Final$':>11}{'CAGR':>7}{'DD':>6}{'MAR':>6}{'Shrp':>6}{'Sort':>6}{'+mon%':>7}{'wstM':>7}{'bstM':>7}{'mStd':>6}{'best1%':>8}{'best3%':>8}"
print(hdr); print('-' * len(hdr))
for name, kw in configs:
    if 'tv' in kw:
        eq = run_tv(panel, kw['topn'], kw['tv'])
    else:
        eq = run(panel, **kw)
    mm = monthly_metrics(eq)
    print(f"{name:<20}{mm['final']:>11,.0f}{mm['cagr']:>7.0f}{mm['dd']:>6.0f}{mm['mar']:>6.2f}"
          f"{mm['sharpe']:>6.2f}{mm['sortino']:>6.2f}{mm['posM']:>7.0f}{mm['worstM']:>7.0f}"
          f"{mm['bestM']:>7.0f}{mm['mstd']:>6.0f}{mm['t1']:>8.0f}{mm['t3']:>8.0f}")
print("\n+mon%=share of positive months | best1%/best3%=share of all gains from top 1 / top 3 months (lower=more balanced)")
