"""Fetch extra coins (1d) into data_<COIN>USDT_1d.csv, same format as backtest."""
import pandas as pd, os, ccxt
from datetime import datetime

EXCHANGE, TIMEFRAME = 'binance', '1d'
START_DATE, END_DATE = '2020-01-01', '2026-06-03'

# extra liquid USDT perps beyond the base 20
EXTRA = ['EOS','NEO','IOTA','ALGO','VET','THETA','XTZ','ZEC','DASH','WAVES',
         'BAT','QTUM','ONT','ZIL','RVN','ICX','OMG','KAVA','BAND','IOST',
         'ENJ','MANA','SAND','CHZ','ANKR','MATIC','FTM','EGLD','KSM','RUNE',
         'SUSHI','YFI','CRV','SNX','COMP','MKR','GRT','1INCH','AXS','GALA',
         'ROSE','ONE','AR','DYDX','IMX','GMT','APE','OP','ARB','INJ',
         'RNDR','LDO','SUI','SEI','TIA','APT','ORDI','PEPE','WLD','JUP']

def fetch_one(symbol):
    exch = getattr(ccxt, EXCHANGE)({'enableRateLimit': True})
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
            print(f"   x {symbol}: {e}"); return None
    if not out:
        return None
    df = pd.DataFrame(out, columns=['timestamp','Open','High','Low','Close','Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates(subset=['timestamp'])
    df = df[(df['timestamp'] >= START_DATE) & (df['timestamp'] <= END_DATE)]
    return df.sort_values('timestamp').reset_index(drop=True)

got, skip = [], []
for sym in EXTRA:
    fn = f"data_{sym}USDT_1d.csv"
    if os.path.exists(fn):
        got.append(sym); continue
    df = fetch_one(f"{sym}/USDT")
    if df is None or len(df) < 30:
        skip.append(sym); continue
    df.to_csv(fn, index=False)
    got.append(sym)
    print(f"   {sym}: {len(df)} days, {df.timestamp.iloc[0].date()}->{df.timestamp.iloc[-1].date()}")
print(f"\nfetched/cached {len(got)}, skipped {len(skip)}: {skip}")
