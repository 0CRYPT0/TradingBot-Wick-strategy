"""
Ghost Wick Strategy - Sweep TP (Leverage Control) → Live Monitor

1. Runs the full backtest on historical data.
2. After backtest, polls Binance every 4H candle close for new signals.
3. Sends Telegram alerts when a setup fires, and again when the trade closes.
"""

import os, sys, time, math, requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import ccxt
from pybit.unified_trading import HTTP as BybitHTTP

# force UTF-8 output on Windows so emoji in print() don't crash
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ── .env loader ───────────────────────────────────────────────────────────────
def _load_env(path='.env'):
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_env()
TG_TOKEN   = os.environ.get('TG_TOKEN', '')
TG_CHAT_ID = os.environ.get('TG_CHAT_ID', '')
API_KEY    = os.environ.get('APIKey', '')
API_SECRET = os.environ.get('APISecret', '')

# ============================================================================
# PARAMETERS  (keep in sync with stra-sweep-tp-leverage.py)
# ============================================================================
EXCHANGE             = 'binance'
SYMBOL               = 'BTC/USDT'
TIMEFRAME            = '4h'
START_DATE           = '2025-01-01'
END_DATE             = '2026-06-09'
USE_FUTURES          = True

GHOST_RATIO          = 5.0
MIN_WICK_PERCENTAGE  = 0.003
MIN_WICK_ABSOLUTE    = 10
USE_COMBINED         = False

SWEEP_LOOKBACK       = 10
SWEEP_SCAN_LIMIT     = 10
SWEEP_WICK_RATIO     = 0.1
TP_MULTIPLIER        = 6
SL_PERCENTAGE        = 0.015

RISK_SHORT           = 0.9
RISK_LONG            = 0.9
INITIAL_CAPITAL      = 1000.0
ENTRY_FEE            = 0.001
EXIT_FEE             = 0.001

USE_LEVERAGE         = True
LEVERAGE             = 10
MODEL_LIQUIDATION    = False
MAINTENANCE_MARGIN   = 0.005

AVOID_HOURS          = []
AVOID_DAYS           = ['Friday', 'Saturday']
USE_TREND_FILTER     = True
TREND_MA_PERIOD      = 200

TIMEOUT_CANDLES      = 48   # max candles to hold (exclusive)
TF_SECONDS           = 4 * 3600
CANDLE_BUFFER_SEC    = 5   # wait 60 s after candle close before fetching

# ── Bybit execution settings ──────────────────────────────────────────────────
BYBIT_SYMBOL   = 'BTCUSDT'
BYBIT_CATEGORY = 'linear'
BYBIT_QTY_STEP = 0.001      # min qty step for BTCUSDT perp (3 decimal places)

# ============================================================================
# TELEGRAM
# ============================================================================

def tg_send(msg: str):
    if not TG_TOKEN or not TG_CHAT_ID:
        print("[TG] token/chat missing — skipping")
        return
    url  = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    data = {"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}
    try:
        r = requests.post(url, data=data, timeout=10)
        if not r.ok:
            print(f"[TG] error {r.status_code}: {r.text[:120]}")
    except Exception as e:
        print(f"[TG] request failed: {e}")

# ============================================================================
# CCXT DATA FETCH
# ============================================================================

def _make_exchange():
    ex = getattr(ccxt, EXCHANGE)({'enableRateLimit': True})
    if USE_FUTURES:
        ex.options['defaultType'] = 'future'
    return ex

def fetch_data_ccxt(start_date, end_date, verbose=True):
    if verbose:
        print(f"\n📥 Fetching {SYMBOL} {TIMEFRAME} {start_date} → {end_date} ...")
    ex = _make_exchange()
    start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
    end_ts   = int(datetime.strptime(end_date,   '%Y-%m-%d').timestamp() * 1000)
    tf_ms    = ex.parse_timeframe(TIMEFRAME) * 1000
    candles, cur = [], start_ts
    while cur < end_ts:
        batch = ex.fetch_ohlcv(SYMBOL, TIMEFRAME, since=cur, limit=1000)
        if not batch:
            break
        candles.extend(batch)
        cur = batch[-1][0] + tf_ms
        if batch[-1][0] >= end_ts:
            break
    if not candles:
        return None
    df = pd.DataFrame(candles, columns=['timestamp','Open','High','Low','Close','Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
    df = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]
    if verbose:
        print(f"   ✅ {len(df):,} candles  ({df['timestamp'].min()} → {df['timestamp'].max()})")
    return df

def fetch_latest_candles(n=300):
    """Fetch the last n closed candles for live signal detection."""
    ex = _make_exchange()
    candles = ex.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=n + 1)
    df = pd.DataFrame(candles, columns=['timestamp','Open','High','Low','Close','Volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
    # drop the last row — it's the still-forming candle
    return df.iloc[:-1].reset_index(drop=True)

# ============================================================================
# STRATEGY LOGIC
# ============================================================================

def is_time_allowed(ts):
    return ts.hour not in AVOID_HOURS and ts.strftime('%A') not in AVOID_DAYS

def detect_ghost_wick(candle):
    body        = abs(candle['Close'] - candle['Open'])
    upper_wick  = candle['High'] - max(candle['Open'], candle['Close'])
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

def find_last_sweep_level(df, idx, direction):
    current_price = df.iloc[idx]['Close']
    scan_start    = max(SWEEP_LOOKBACK, idx - SWEEP_SCAN_LIMIT)
    if direction == 'LONG':
        for j in range(idx - 1, scan_start - 1, -1):
            c          = df.iloc[j]
            prev_high  = df['High'].iloc[max(0, j - SWEEP_LOOKBACK):j].max() if j > 0 else 0
            upper_wick = c['High'] - max(c['Open'], c['Close'])
            body       = abs(c['Close'] - c['Open'])
            if (c['High'] > prev_high and body > 0
                    and upper_wick >= body * SWEEP_WICK_RATIO
                    and c['High'] > current_price):
                return c['High']
    else:
        for j in range(idx - 1, scan_start - 1, -1):
            c         = df.iloc[j]
            prev_low  = df['Low'].iloc[max(0, j - SWEEP_LOOKBACK):j].min() if j > 0 else float('inf')
            lower_wick = min(c['Open'], c['Close']) - c['Low']
            body       = abs(c['Close'] - c['Open'])
            if (c['Low'] < prev_low and body > 0
                    and lower_wick >= body * SWEEP_WICK_RATIO
                    and c['Low'] < current_price):
                return c['Low']
    return None

def compute_trade_params(df, idx, signal):
    candle = df.iloc[idx]
    entry  = candle['Close']
    if signal['type'] == 'BEARISH':
        direction = 'LONG'
        stop      = candle['Low'] * (1 - SL_PERCENTAGE)
        sweep     = find_last_sweep_level(df, idx, 'LONG')
        if sweep and sweep > entry:
            target, tp_src = sweep, 'SWEEP'
        else:
            target, tp_src = entry + (entry - stop) * TP_MULTIPLIER, 'FALLBACK'
    else:
        direction = 'SHORT'
        stop      = candle['High'] * (1 + SL_PERCENTAGE)
        sweep     = find_last_sweep_level(df, idx, 'SHORT')
        if sweep and sweep < entry:
            target, tp_src = sweep, 'SWEEP'
        else:
            target, tp_src = entry - (stop - entry) * TP_MULTIPLIER, 'FALLBACK'
    return direction, entry, stop, target, tp_src

def compute_size(capital, entry, stop, direction='LONG'):
    stop_dist    = abs(entry - stop)
    risk_amt     = capital * (RISK_LONG if direction == 'LONG' else RISK_SHORT)
    size         = risk_amt / stop_dist if stop_dist > 0 else 0
    max_notional = capital * (LEVERAGE if USE_LEVERAGE else 1.0)
    capped = False
    if size * entry > max_notional:
        size   = max_notional / entry
        capped = True
    return size, capped

def pnl_calc(direction, entry, exit_price, size):
    gross = ((exit_price - entry) * size if direction == 'LONG'
             else (entry - exit_price) * size)
    fees  = entry * size * ENTRY_FEE + exit_price * size * EXIT_FEE
    return gross - fees

# ============================================================================
# BACKTEST ENGINE  (identical logic to stra-sweep-tp-leverage.py)
# ============================================================================

class GhostWickBacktest:
    def __init__(self, df, initial_capital):
        self.df = df.copy()
        self.df['trend_ma'] = self.df['Close'].rolling(TREND_MA_PERIOD).mean()
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.trades = []
        self.trade_number = 0

    def run(self):
        print("\n🤖 Running backtest...")
        in_trade, last_trade_idx = False, 0
        for i in range(20, len(self.df) - 50):
            if in_trade and i - last_trade_idx < TIMEOUT_CANDLES:
                continue
            in_trade = False
            candle = self.df.iloc[i]
            if not is_time_allowed(candle['timestamp']):
                continue
            if self.capital <= 0:
                print("💀 Account wiped — stopping.")
                break
            signal = check_signal(candle)
            if signal and USE_TREND_FILTER and signal['type'] == 'BULLISH':
                ma = candle['trend_ma']
                if pd.notna(ma) and candle['Close'] > ma:
                    continue
            if signal:
                trade = self._execute(signal, candle, i)
                if trade:
                    self.trades.append(trade)
                    self.capital += trade['pnl']
                    in_trade, last_trade_idx = True, i
        print(f"✅ {len(self.trades)} trades completed")
        return self

    def _execute(self, signal, candle, idx):
        self.trade_number += 1
        direction, entry, stop, target, tp_src = compute_trade_params(self.df, idx, signal)
        risk_pct    = RISK_LONG if direction == 'LONG' else RISK_SHORT
        risk_amount = self.capital * risk_pct
        stop_dist   = abs(entry - stop)
        size        = risk_amount / stop_dist if stop_dist > 0 else 0
        max_notional = self.capital * (LEVERAGE if USE_LEVERAGE else 1.0)
        capped = False
        if size * entry > max_notional:
            size   = max_notional / entry
            capped = True
        used_lev = (size * entry) / self.capital if self.capital > 0 else 0

        liq_price = None
        if MODEL_LIQUIDATION and USE_LEVERAGE and LEVERAGE > 1:
            liq_move = (1.0 / LEVERAGE) - MAINTENANCE_MARGIN
            if liq_move > 0:
                liq_price = entry * (1 - liq_move) if direction == 'LONG' else entry * (1 + liq_move)

        return self._track(idx, entry, stop, target, direction, size,
                           candle['timestamp'], tp_src, used_lev, capped, liq_price)

    def _track(self, entry_idx, entry, stop, target, direction, size,
               entry_time, tp_src, used_lev, capped, liq_price):
        for i in range(entry_idx + 1, min(entry_idx + TIMEOUT_CANDLES, len(self.df))):
            c = self.df.iloc[i]
            if direction == 'LONG':
                if liq_price and liq_price > stop and c['Low'] <= liq_price:
                    return self._build(entry_time, c['timestamp'], direction, entry,
                                       liq_price, target, tp_src, size, 'LIQUIDATED', used_lev, capped)
                if c['Low'] <= stop:
                    return self._build(entry_time, c['timestamp'], direction, entry,
                                       stop, target, tp_src, size, 'LOSS', used_lev, capped)
                if c['High'] >= target:
                    return self._build(entry_time, c['timestamp'], direction, entry,
                                       target, target, tp_src, size, 'WIN', used_lev, capped)
            else:
                if liq_price and liq_price < stop and c['High'] >= liq_price:
                    return self._build(entry_time, c['timestamp'], direction, entry,
                                       liq_price, target, tp_src, size, 'LIQUIDATED', used_lev, capped)
                if c['High'] >= stop:
                    return self._build(entry_time, c['timestamp'], direction, entry,
                                       stop, target, tp_src, size, 'LOSS', used_lev, capped)
                if c['Low'] <= target:
                    return self._build(entry_time, c['timestamp'], direction, entry,
                                       target, target, tp_src, size, 'WIN', used_lev, capped)
        exit_idx   = min(entry_idx + TIMEOUT_CANDLES - 1, len(self.df) - 1)
        exit_price = self.df.iloc[exit_idx]['Close']
        return self._build(entry_time, self.df.iloc[exit_idx]['timestamp'], direction, entry,
                           exit_price, target, tp_src, size, 'TIMEOUT', used_lev, capped)

    def _build(self, entry_time, exit_time, direction, entry, exit_price,
               target, tp_src, size, result, used_lev, capped):
        pnl = pnl_calc(direction, entry, exit_price, size)
        return {
            'number':     self.trade_number,
            'entry_time': entry_time,
            'exit_time':  exit_time,
            'direction':  direction,
            'entry':      entry,
            'exit':       exit_price,
            'target':     target,
            'tp_source':  tp_src,
            'leverage':   used_lev,
            'capped':     capped,
            'pnl':        pnl,
            'result':     result,
            'size':       size,
        }

# ============================================================================
# BYBIT TRADER
# ============================================================================

class BybitTrader:
    def __init__(self):
        self.session = BybitHTTP(
            testnet=False,
            demo=True,
            api_key=API_KEY,
            api_secret=API_SECRET,
        )

    @staticmethod
    def _f(val, default=0.0):
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def get_usdt_balance(self):
        resp = self.session.get_wallet_balance(accountType='UNIFIED')
        if resp['retCode'] != 0:
            raise RuntimeError(f"balance error: {resp['retMsg']}")
        for coin in resp['result']['list'][0]['coin']:
            if coin['coin'] == 'USDT':
                return self._f(coin['equity'])
        return 0.0

    def set_leverage(self):
        from pybit.exceptions import InvalidRequestError
        try:
            self.session.set_leverage(
                category=BYBIT_CATEGORY,
                symbol=BYBIT_SYMBOL,
                buyLeverage=str(LEVERAGE),
                sellLeverage=str(LEVERAGE),
            )
        except InvalidRequestError as e:
            if '110043' not in str(e):   # 110043 = already set, not an error
                raise RuntimeError(f"set_leverage error: {e}") from e

    def place_entry(self, direction, qty):
        """Place market order. Returns (order_id, avg_fill_price)."""
        resp = self.session.place_order(
            category=BYBIT_CATEGORY,
            symbol=BYBIT_SYMBOL,
            side='Buy' if direction == 'LONG' else 'Sell',
            orderType='Market',
            qty=str(qty),
            timeInForce='GoodTillCancel',
        )
        if resp['retCode'] != 0:
            raise RuntimeError(f"place_order error: {resp['retMsg']}")
        order_id = resp['result']['orderId']
        time.sleep(2)
        fill = self._get_fill_price(order_id)
        return order_id, fill

    def _get_fill_price(self, order_id):
        resp = self.session.get_order_history(
            category=BYBIT_CATEGORY,
            symbol=BYBIT_SYMBOL,
            orderId=order_id,
        )
        if resp['retCode'] == 0 and resp['result']['list']:
            return self._f(resp['result']['list'][0].get('avgPrice'))
        return 0.0

    def set_sl_tp(self, direction, sl_price, tp_price):
        resp = self.session.set_trading_stop(
            category=BYBIT_CATEGORY,
            symbol=BYBIT_SYMBOL,
            stopLoss=str(round(sl_price, 2)),
            takeProfit=str(round(tp_price, 2)),
            slTriggerBy='MarkPrice',
            tpTriggerBy='MarkPrice',
            positionIdx=0,
        )
        if resp['retCode'] != 0:
            raise RuntimeError(f"set_trading_stop error: {resp['retMsg']}")

    def get_position(self):
        """Returns position dict if open, None if flat."""
        resp = self.session.get_positions(
            category=BYBIT_CATEGORY,
            symbol=BYBIT_SYMBOL,
        )
        if resp['retCode'] != 0:
            return None
        for p in resp['result']['list']:
            if self._f(p.get('size')) > 0:
                return {
                    'size':           self._f(p['size']),
                    'side':           p.get('side'),
                    'entry_price':    self._f(p.get('avgPrice')),
                    'unrealised_pnl': self._f(p.get('unrealisedPnl')),
                    'sl':             self._f(p.get('stopLoss')),
                    'tp':             self._f(p.get('takeProfit')),
                }
        return None

    def close_position(self, direction, qty):
        """Market-close the full position (timeout). Returns fill price."""
        resp = self.session.place_order(
            category=BYBIT_CATEGORY,
            symbol=BYBIT_SYMBOL,
            side='Sell' if direction == 'LONG' else 'Buy',
            orderType='Market',
            qty=str(qty),
            reduceOnly=True,
            timeInForce='GoodTillCancel',
        )
        if resp['retCode'] != 0:
            raise RuntimeError(f"close_position error: {resp['retMsg']}")
        order_id = resp['result']['orderId']
        time.sleep(2)
        return self._get_fill_price(order_id)

    def get_last_closed_pnl(self):
        """Fetch the most recent closed P&L record for this symbol."""
        resp = self.session.get_closed_pnl(
            category=BYBIT_CATEGORY,
            symbol=BYBIT_SYMBOL,
            limit=1,
        )
        if resp['retCode'] == 0 and resp['result']['list']:
            rec = resp['result']['list'][0]
            return {
                'realised_pnl': self._f(rec.get('closedPnl')),
                'exit_price':   self._f(rec.get('avgExitPrice')),
            }
        return None


# ============================================================================
# LIVE MONITOR
# ============================================================================

def _next_4h_close_ts() -> float:
    """Returns the Unix timestamp (UTC) of the next 4H candle close."""
    now = time.time()
    return math.ceil(now / TF_SECONDS) * TF_SECONDS

def _sleep_until_next_candle():
    target = _next_4h_close_ts() + CANDLE_BUFFER_SEC
    wait   = target - time.time()
    if wait > 0:
        next_dt = datetime.fromtimestamp(target, tz=timezone.utc)
        print(f"\n⏳ Waiting for next 4H candle close → {next_dt.strftime('%Y-%m-%d %H:%M')} UTC "
              f"({wait/60:.1f} min)")
        time.sleep(wait)

def _fmt_signal_msg(direction, entry, stop, target, tp_src, candle_time, trade_num, qty):
    sl_pct   = abs(entry - stop) / entry * 100
    sl_dist  = abs(entry - stop)
    rr       = abs(target - entry) / sl_dist if sl_dist > 0 else 0
    dir_tag  = "🟢 LONG" if direction == 'LONG' else "🔴 SHORT"
    tp_label = "🎯 Sweep" if tp_src == 'SWEEP' else "📐 Fallback"
    return (
        f"<b>⚡ SIGNAL #{trade_num} — {BYBIT_SYMBOL} {TIMEFRAME}</b>\n\n"
        f"Direction:  {dir_tag}\n"
        f"Entry:      ${entry:,.2f}\n"
        f"Stop:       ${stop:,.2f}  (−{sl_pct:.2f}%)\n"
        f"Target:     ${target:,.2f}  ({tp_label})\n"
        f"R:R:        1 : {rr:.2f}\n"
        f"Qty:        {qty} BTC\n\n"
        f"⏱ Candle:   {candle_time.strftime('%Y-%m-%d %H:%M')} UTC\n"
        f"✅ Order placed on Bybit demo"
    )

def _fmt_close_msg(trade, result, realised_pnl, exit_price):
    emoji   = {"WIN": "✅", "LOSS": "❌", "TIMEOUT": "⏱", "LIQUIDATED": "💀"}.get(result, "❓")
    by_tag  = "Bybit SL/TP" if result in ('WIN', 'LOSS') else "timeout — market closed"
    dir_tag = "🟢 LONG" if trade['direction'] == 'LONG' else "🔴 SHORT"
    return (
        f"<b>{emoji} TRADE #{trade['number']} CLOSED — {result}</b>\n\n"
        f"Direction:  {dir_tag}\n"
        f"Entry:      ${trade['entry']:,.2f}\n"
        f"Exit:       ${exit_price:,.2f}  ({by_tag})\n"
        f"Realised PnL: ${realised_pnl:+,.2f} USDT\n\n"
        f"Opened:     {trade['entry_time'].strftime('%Y-%m-%d %H:%M')} UTC\n"
        f"Closed:     {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC"
    )

def run_live(backtest: GhostWickBacktest):
    """Enter live monitoring after backtest completes."""
    print("\n" + "="*60)
    print("🔴 ENTERING LIVE MODE")
    print("="*60)

    trader = BybitTrader()

    # verify connection and show live balance
    try:
        live_balance = trader.get_usdt_balance()
        print(f"   Bybit demo balance: ${live_balance:,.2f} USDT")
    except Exception as e:
        print(f"[!] Bybit connection failed: {e}")
        return

    tg_send(
        f"<b>🤖 Ghost Wick Bot LIVE</b>\n"
        f"Monitoring {BYBIT_SYMBOL} {TIMEFRAME} on Bybit demo\n"
        f"Backtest: {len(backtest.trades)} trades\n"
        f"Live balance: ${live_balance:,.2f} USDT"
    )

    trade_number   = backtest.trade_number
    active_trade   = None
    last_signal_ts = backtest.trades[-1]['entry_time'] if backtest.trades else None
    last_processed_ts = None

    while True:
        _sleep_until_next_candle()

        try:
            df = fetch_latest_candles(n=300)
        except Exception as e:
            print(f"⚠️ Candle fetch error: {e} — retrying next candle")
            continue

        df['trend_ma'] = df['Close'].rolling(TREND_MA_PERIOD).mean()
        latest    = df.iloc[-1]
        latest_ts = latest['timestamp']

        if latest_ts == last_processed_ts:
            continue
        last_processed_ts = latest_ts
        latest_idx        = len(df) - 1

        print(f"\n📊 {latest_ts}  Close=${latest['Close']:,.2f}")

        # ── monitor active trade ───────────────────────────────────────────
        if active_trade is not None:
            t = active_trade

            try:
                pos = trader.get_position()
            except Exception as e:
                print(f"   ⚠️ get_position error: {e}")
                continue

            candles_held = df[df['timestamp'] > t['entry_time']].shape[0]

            if pos is None:
                # position closed by Bybit (SL or TP hit)
                closed = trader.get_last_closed_pnl()
                exit_price    = closed['exit_price']    if closed else t['entry']
                realised_pnl  = closed['realised_pnl']  if closed else 0.0
                result = 'WIN' if realised_pnl >= 0 else 'LOSS'
                print(f"   {'✅' if result=='WIN' else '❌'} Trade #{t['number']} {result} "
                      f"exit=${exit_price:,.2f}  pnl=${realised_pnl:+,.2f}")
                tg_send(_fmt_close_msg(t, result, realised_pnl, exit_price))
                active_trade   = None
                last_signal_ts = t['entry_time']

            elif candles_held >= TIMEOUT_CANDLES:
                # timeout — close at market
                print(f"   ⏱ Trade #{t['number']} TIMEOUT after {candles_held} candles — closing")
                try:
                    exit_price = trader.close_position(t['direction'], t['qty'])
                except Exception as e:
                    print(f"   [!] close_position failed: {e}")
                    tg_send(f"⚠️ Trade #{t['number']} timeout but auto-close FAILED: {e}\nClose manually!")
                    continue
                closed       = trader.get_last_closed_pnl()
                realised_pnl = closed['realised_pnl'] if closed else 0.0
                exit_price   = closed['exit_price']   if closed else exit_price
                print(f"   ⏱ closed at ${exit_price:,.2f}  pnl=${realised_pnl:+,.2f}")
                tg_send(_fmt_close_msg(t, 'TIMEOUT', realised_pnl, exit_price))
                active_trade   = None
                last_signal_ts = t['entry_time']

            else:
                print(f"   📌 In trade #{t['number']} {t['direction']}  "
                      f"entry=${t['entry']:,.2f}  sl=${t['stop']:,.2f}  tp=${t['target']:,.2f}  "
                      f"upnl=${pos['unrealised_pnl']:+,.2f}  held={candles_held}/{TIMEOUT_CANDLES}")
            continue

        # ── cooldown check ─────────────────────────────────────────────────
        if last_signal_ts is not None:
            past = df[df['timestamp'] > last_signal_ts].shape[0]
            if past < TIMEOUT_CANDLES:
                print(f"   ⏳ Cooldown {past}/{TIMEOUT_CANDLES} candles")
                continue

        # ── signal detection ───────────────────────────────────────────────
        if not is_time_allowed(latest_ts):
            print(f"   ⏰ Blocked: {latest_ts.strftime('%A %H:%M')}")
            continue

        signal = check_signal(latest)
        if signal and USE_TREND_FILTER and signal['type'] == 'BULLISH':
            ma = latest['trend_ma']
            if pd.notna(ma) and latest['Close'] > ma:
                print(f"   📉 Trend filter blocked SHORT")
                signal = None

        if not signal:
            print(f"   — No signal")
            continue

        # ── compute sizing using live balance ──────────────────────────────
        direction, entry, stop, target, tp_src = compute_trade_params(df, latest_idx, signal)

        try:
            live_balance = trader.get_usdt_balance()
        except Exception as e:
            print(f"   [!] balance fetch failed: {e}")
            continue

        size, _ = compute_size(live_balance, entry, stop, direction)
        # round down to BYBIT_QTY_STEP (never exceed intended size)
        qty = math.floor(size / BYBIT_QTY_STEP) * BYBIT_QTY_STEP
        qty = round(qty, 3)

        if qty < BYBIT_QTY_STEP:
            print(f"   [!] qty {qty} BTC below minimum — skipping")
            continue

        trade_number += 1

        # ── place order on Bybit ───────────────────────────────────────────
        try:
            trader.set_leverage()
            _, fill_price = trader.place_entry(direction, qty)
            # use actual fill price for SL/TP (adjusts for slippage)
            if fill_price > 0:
                entry = fill_price
            trader.set_sl_tp(direction, stop, target)
        except Exception as e:
            print(f"   [!] Order failed: {e}")
            tg_send(f"⚠️ Signal #{trade_number} detected but order FAILED:\n{e}")
            trade_number -= 1
            continue

        active_trade = {
            'number':     trade_number,
            'entry_time': latest_ts,
            'direction':  direction,
            'entry':      entry,
            'stop':       stop,
            'target':     target,
            'tp_source':  tp_src,
            'qty':        qty,
        }
        last_signal_ts = latest_ts

        print(f"\n🚨 SIGNAL #{trade_number} {direction}  entry=${entry:,.2f}  "
              f"sl=${stop:,.2f}  tp=${target:,.2f}  qty={qty}  tp_src={tp_src}")
        tg_send(_fmt_signal_msg(direction, entry, stop, target, tp_src, latest_ts, trade_number, qty))

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🔄 GHOST WICK — Sweep TP (Leverage) + Live Monitor")
    print("="*70)

    # ── backtest ─────────────────────────────────────────────────────────────
    saved = 'data_BTCUSDT_4h.csv'
    if os.path.exists(saved):
        print(f"\n[*] Loading saved data: {saved}")
        df = pd.read_csv(saved, parse_dates=['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        # filter to backtest date range, same as original script
        df = df[(df['timestamp'] >= START_DATE) & (df['timestamp'] <= END_DATE)].reset_index(drop=True)
        print(f"    {len(df):,} candles  ({df['timestamp'].min()} -> {df['timestamp'].max()})")
    else:
        df = fetch_data_ccxt(START_DATE, END_DATE)
        if df is None:
            print("[!] Failed to fetch data")
            exit(1)
        df.to_csv(saved, index=False)

    backtest = GhostWickBacktest(df, INITIAL_CAPITAL)
    backtest.run()

    wins   = [t for t in backtest.trades if t['result'] == 'WIN']
    losses = [t for t in backtest.trades if t['result'] == 'LOSS']
    total_pnl = sum(t['pnl'] for t in backtest.trades)
    roi = (backtest.capital - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100
    print(f"\n📊 Backtest summary:")
    print(f"   Trades: {len(backtest.trades)}  |  Wins: {len(wins)}  |  Losses: {len(losses)}")
    print(f"   Win rate: {len(wins)/len(backtest.trades)*100:.1f}%  |  PnL: ${total_pnl:,.2f}  |  ROI: {roi:.1f}%")

    # ── live ─────────────────────────────────────────────────────────────────
    run_live(backtest)
