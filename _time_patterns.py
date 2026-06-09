"""
EXPLORE time-of-day / day-of-week structure in the universe (1h bars, UTC).
Find WHEN returns are reliably positive/negative before designing a strategy.
"""
import pandas as pd, numpy as np, os

UNIVERSE = ['BTC','ETH','BNB','SOL','XRP','ADA','DOGE','DOT','LINK','LTC','BCH',
            'AVAX','ATOM','UNI','TRX','ETC','XLM','FIL','NEAR','AAVE']
TF = '1h'

frames = []
for s in UNIVERSE:
    fn = f"data_{s}USDT_{TF}.csv"
    if not os.path.exists(fn): continue
    df = pd.read_csv(fn, parse_dates=['timestamp']).set_index('timestamp')
    df['ret'] = df['Close'].pct_change()
    df['coin'] = s
    frames.append(df[['ret','Open','High','Low','Close','coin']])
big = pd.concat(frames).dropna(subset=['ret'])
big['hour'] = big.index.hour
big['dow']  = big.index.dayofweek         # 0=Mon .. 6=Sun
print(f"{len(frames)} coins, {len(big):,} hourly bars, "
      f"{big.index.min().date()} -> {big.index.max().date()}\n")

def tstat(x):
    x = x.values
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else 0

# ---- HOUR OF DAY (UTC) ----
print("HOUR OF DAY (UTC)  — mean hourly return, t-stat, win%")
g = big.groupby('hour')['ret']
tab = pd.DataFrame({'mean_bp': g.mean()*1e4, 't': g.apply(tstat), 'win%': (big.assign(p=big.ret>0).groupby('hour')['p'].mean()*100)})
tab = tab.round(2)
for h, r in tab.iterrows():
    bar = '#' * int(abs(r['mean_bp'])/2)
    print(f"  {h:02d}:00  {r['mean_bp']:>7.1f}bp  t={r['t']:>6.2f}  win {r['win%']:>5.1f}%  {bar}")

# ---- DAY OF WEEK ----
print("\nDAY OF WEEK  — mean DAILY return (sum of hours), t-stat")
days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
# daily return per coin per date
big['date'] = big.index.normalize()
daily = big.groupby(['coin','date'])['ret'].apply(lambda r: (1+r).prod()-1).reset_index()
daily['dow'] = pd.to_datetime(daily['date']).dt.dayofweek
gd = daily.groupby('dow')['ret']
for dw in range(7):
    r = gd.get_group(dw)
    print(f"  {days[dw]}  mean {r.mean()*100:>6.2f}%  t={tstat(r):>6.2f}  win {(r>0).mean()*100:>5.1f}%  n={len(r)}")

# ---- BEST/WORST hour blocks (consecutive) ----
print("\nCUMULATIVE mean return by hour (to spot a session drift):")
cum = (tab['mean_bp']).cumsum()
print("  peak drift hour:", int(cum.idxmax()), " trough:", int(cum.idxmin()))
