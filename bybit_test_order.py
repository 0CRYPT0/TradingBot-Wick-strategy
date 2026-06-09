"""
Test opening a position on Bybit demo.
Places 0.001 BTC LONG, sets SL/TP, prints position, then closes it.
"""

import os, sys, time
sys.stdout.reconfigure(encoding='utf-8')
from pybit.unified_trading import HTTP

def _load_env(path='.env'):
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_env()

session = HTTP(
    testnet=False,
    demo=True,
    api_key=os.environ['APIKey'],
    api_secret=os.environ['APISecret'],
)

SYMBOL   = 'BTCUSDT'
CATEGORY = 'linear'
QTY      = '0.001'      # minimum size
LEVERAGE = '10'

def _f(v):
    try: return float(v)
    except: return 0.0

# ── 1. get current price ──────────────────────────────────────────────────────
ticker = session.get_tickers(category=CATEGORY, symbol=SYMBOL)
price  = _f(ticker['result']['list'][0]['lastPrice'])
print(f"\n[1] Current {SYMBOL} price: ${price:,.2f}")

# ── 2. set leverage ───────────────────────────────────────────────────────────
from pybit.exceptions import InvalidRequestError
try:
    resp = session.set_leverage(
        category=CATEGORY, symbol=SYMBOL,
        buyLeverage=LEVERAGE, sellLeverage=LEVERAGE,
    )
    print(f"[2] Set leverage: OK")
except InvalidRequestError as e:
    if '110043' in str(e):
        print(f"[2] Set leverage: already at {LEVERAGE}x (OK)")
    else:
        raise

# ── 3. place LONG market order ────────────────────────────────────────────────
resp = session.place_order(
    category=CATEGORY,
    symbol=SYMBOL,
    side='Buy',
    orderType='Market',
    qty=QTY,
    timeInForce='GoodTillCancel',
)
print(f"[3] Place order: retCode={resp['retCode']}  msg={resp['retMsg']}")
if resp['retCode'] != 0:
    print("    Order failed — stopping.")
    exit(1)
order_id = resp['result']['orderId']
print(f"    orderId: {order_id}")

# wait for fill
time.sleep(2)

# get fill price
hist = session.get_order_history(category=CATEGORY, symbol=SYMBOL, orderId=order_id)
fill_price = _f(hist['result']['list'][0].get('avgPrice', 0)) if hist['result']['list'] else 0
print(f"    Fill price: ${fill_price:,.2f}")

# ── 4. set SL / TP ────────────────────────────────────────────────────────────
sl = round(fill_price * 0.985, 2)    # 1.5% below fill
tp = round(fill_price * 1.030, 2)    # 3.0% above fill
resp = session.set_trading_stop(
    category=CATEGORY,
    symbol=SYMBOL,
    stopLoss=str(sl),
    takeProfit=str(tp),
    slTriggerBy='MarkPrice',
    tpTriggerBy='MarkPrice',
    positionIdx=0,
)
print(f"[4] Set SL/TP: retCode={resp['retCode']}  msg={resp['retMsg']}")
print(f"    SL=${sl:,.2f}  TP=${tp:,.2f}")

# ── 5. check open position ────────────────────────────────────────────────────
time.sleep(1)
pos_resp = session.get_positions(category=CATEGORY, symbol=SYMBOL)
positions = [p for p in pos_resp['result']['list'] if _f(p.get('size')) > 0]
if positions:
    p = positions[0]
    print(f"\n[5] Open position:")
    print(f"    Side:          {p['side']}")
    print(f"    Size:          {p['size']} BTC")
    print(f"    Entry price:   ${_f(p['avgPrice']):,.2f}")
    print(f"    Mark price:    ${_f(p['markPrice']):,.2f}")
    print(f"    Unrealised PnL:${_f(p['unrealisedPnl']):+,.2f}")
    print(f"    Stop Loss:     ${_f(p['stopLoss']):,.2f}")
    print(f"    Take Profit:   ${_f(p['takeProfit']):,.2f}")
    print(f"    Leverage:      {p['leverage']}x")
else:
    print("[5] No open position found")

# ── 6. close position ─────────────────────────────────────────────────────────
print("\nClosing position in 5 seconds... (Ctrl+C to cancel)")
time.sleep(5)

resp = session.place_order(
    category=CATEGORY,
    symbol=SYMBOL,
    side='Sell',
    orderType='Market',
    qty=QTY,
    reduceOnly=True,
    timeInForce='GoodTillCancel',
)
print(f"[6] Close order: retCode={resp['retCode']}  msg={resp['retMsg']}")
if resp['retCode'] != 0:
    print("    Close failed!")
    exit(1)

time.sleep(4)

# ── 7. check closed PnL ───────────────────────────────────────────────────────
closed = session.get_closed_pnl(category=CATEGORY, symbol=SYMBOL, limit=1)
if closed['result']['list']:
    rec = closed['result']['list'][0]
    print(f"\n[7] Closed PnL:")
    print(f"    Realised PnL:  ${_f(rec['closedPnl']):+,.4f} USDT")
    print(f"    Exit price:    ${_f(rec['avgExitPrice']):,.2f}")
    print(f"    Entry price:   ${_f(rec['avgEntryPrice']):,.2f}")

print("\n✅ Test complete\n")
