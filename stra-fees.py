"""
Ghost Wick Strategy Backtester
Now with CCXT - Fetches real data from Binance Futures
Simple and Easy to Edit
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import ccxt

# ============================================================================
# 📋 PARAMETERS - Edit Here!
# ============================================================================

# Data Source Settings
EXCHANGE = 'binance'           # Exchange name
SYMBOL = 'BTC/USDT'            # Trading pair (format: BTC/USDT)
TIMEFRAME = '4h'               # Timeframe: 1m, 5m, 15m, 1h, 4h, 1d
START_DATE = '2023-01-01'      # YYYY-MM-DD
END_DATE = '2026-04-05'        # YYYY-MM-DD
USE_FUTURES = True             # True for futures, False for spot

# Strategy Parameters
GHOST_RATIO = 5.0              # Ghost wick must be > body * this ratio
MIN_WICK_PERCENTAGE = 0.003    # 0.3% of price (0.003 = 0.3%)
MIN_WICK_ABSOLUTE = 10         # Minimum $10
USE_COMBINED = False            # True = max(percentage, absolute) | False = absolute only

TP_MULTIPLIER = 6              # Take Profit = 2x Stop Loss trade -------------> 5-4
SL_PERCENTAGE = 0.01          # Stop Loss = 0.5% (0.005 = 0.5%)

RISK_SHORT = 0.02              # Risk 5% per SHORT 
RISK_LONG = 0.02               # Risk 5% per LONG trade           # Risk 5% per LONG trade              # Risk 5% per LONG trade

INITIAL_CAPITAL = 10000        # Starting capital


# Trading Fees
ENTRY_FEE = 0.001#0.0005             # Entry fee = 0.05% (0.0005 = 0.05%)
EXIT_FEE =0.001 #0.0026              # Exit fee = 0.02% (0.0002 = 0.02%)

# ============================================================================
# ⏰ TIME AND DAY FILTERS
# ============================================================================

# Hours to avoid (24-hour format)
AVOID_HOURS = []

# Days to avoid
AVOID_DAYS = ['Friday',"Saturday",]

# ============================================================================

# Optional: Save data to CSV for future use
SAVE_TO_CSV = True             # Save downloaded data to CSV
CSV_FILENAME = 'binance_data.csv'  # Filename for saved data

# ============================================================================
# 📥 Fetch Data from CCXT
# ============================================================================

def fetch_data_ccxt(exchange_name, symbol, timeframe, start_date, end_date, use_futures=True):
    """Fetch OHLCV data from exchange using CCXT"""
    print(f"\n📥 Fetching data from {exchange_name.upper()}...")
    print(f"   Symbol: {symbol}")
    print(f"   Timeframe: {timeframe}")
    print(f"   Type: {'Futures' if use_futures else 'Spot'}")
    print(f"   Date range: {start_date} to {end_date}")
    
    try:
        # Initialize exchange
        exchange_class = getattr(ccxt, exchange_name)
        exchange = exchange_class({
            'enableRateLimit': True,
        })
        
        # Set to futures if needed
        if use_futures:
            exchange.options['defaultType'] = 'future'
        
        # Convert dates to timestamps
        start_ts = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp() * 1000)
        end_ts = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp() * 1000)
        
        # Calculate timeframe in ms
        timeframe_ms = exchange.parse_timeframe(timeframe) * 1000
        
        all_candles = []
        current_ts = start_ts
        
        print("\n   Downloading... ", end='')
        
        while current_ts < end_ts:
            try:
                # Fetch candles
                candles = exchange.fetch_ohlcv(
                    symbol, 
                    timeframe, 
                    since=current_ts,
                    limit=1000  # Max candles per request
                )
                
                if not candles:
                    break
                
                all_candles.extend(candles)
                
                # Update timestamp for next batch
                current_ts = candles[-1][0] + timeframe_ms
                
                # Progress indicator
                progress = (current_ts - start_ts) / (end_ts - start_ts) * 100
                print(f"{progress:.0f}%... ", end='', flush=True)
                
                # Stop if we've reached the end
                if candles[-1][0] >= end_ts:
                    break
                    
            except Exception as e:
                print(f"\n⚠️ Error fetching batch: {e}")
                break
        
        print("Done!")
        
        if not all_candles:
            print("❌ No data received!")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(all_candles, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['timestamp'])
        
        # Filter by date range
        df = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        print(f"\n✅ Downloaded {len(df):,} candles")
        print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"   Price range: ${df['Low'].min():,.2f} - ${df['High'].max():,.2f}")
        
        return df
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return None

# ============================================================================
# ⏰ Time Filter Functions
# ============================================================================

def is_time_allowed(timestamp):
    """Check if the timestamp is allowed for trading"""
    # Check if hour is in avoid list
    if timestamp.hour in AVOID_HOURS:
        return False
    
    # Check if day is in avoid list
    if timestamp.strftime('%A') in AVOID_DAYS:
        return False
    
    return True

# ============================================================================
# 🤖 Strategy Logic
# ============================================================================

def detect_ghost_wick(candle):
    """Detect ghost wick pattern"""
    body = abs(candle['Close'] - candle['Open'])
    upper_wick = candle['High'] - max(candle['Open'], candle['Close'])
    lower_wick = min(candle['Open'], candle['Close']) - candle['Low']
    
    if body < 1:
        return None
    
    # Bearish ghost (upper wick)
    if upper_wick > body * GHOST_RATIO and candle['Close'] < candle['Open']:
        return {'type': 'BEARISH', 'wick': upper_wick}
    
    # Bullish ghost (lower wick)  
    if lower_wick > body * GHOST_RATIO and candle['Close'] > candle['Open']:
        return {'type': 'BULLISH', 'wick': lower_wick}
    
    return None

def check_signal(candle):
    """Check if signal is valid"""
    ghost = detect_ghost_wick(candle)
    
    if not ghost:
        return None
    
    # Calculate minimum wick size
    if USE_COMBINED:
        min_wick = max(candle['Close'] * MIN_WICK_PERCENTAGE, MIN_WICK_ABSOLUTE)
    else:
        min_wick = MIN_WICK_ABSOLUTE
    
    if ghost['wick'] > min_wick:
        return ghost
    
    return None

# ============================================================================
# 📊 Backtest Engine
# ============================================================================

class GhostWickBacktest:
    def __init__(self, df, initial_capital):
        self.df = df
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.trades = []
        self.trade_number = 0
        
    def run(self):
        """Run backtest"""
        print("\n🤖 Running backtest...")
        
        in_trade = False
        last_trade_idx = 0
        
        for i in range(20, len(self.df) - 50):
            if in_trade and i - last_trade_idx < 48:
                continue
            
            in_trade = False
            candle = self.df.iloc[i]
            
            # Check if time is allowed for trading
            if not is_time_allowed(candle['timestamp']):
                continue
            
            signal = check_signal(candle)
            
            if signal:
                trade = self.execute_trade(signal, candle, i)
                if trade:
                    self.trades.append(trade)
                    self.capital += trade['pnl']
                    in_trade = True
                    last_trade_idx = i
        
        print(f"\n✅ Completed {len(self.trades)} trades")
        return self.analyze_results()
    
    def execute_trade(self, signal, candle, idx):
        """Execute a trade"""
        self.trade_number += 1
        entry = candle['Close']
        
        # Reverse direction (Ghost Bearish → LONG, Ghost Bullish → SHORT)
        if signal['type'] == 'BEARISH':
            direction = 'LONG'
            stop = candle['Low'] * (1 - SL_PERCENTAGE)
            target = entry + (entry - stop) * TP_MULTIPLIER
            risk_pct = RISK_LONG
        else:
            direction = 'SHORT'
            stop = candle['High'] * (1 + SL_PERCENTAGE)
            target = entry - (stop - entry) * TP_MULTIPLIER
            risk_pct = RISK_SHORT
        
        # Position sizing
        risk_amount = self.capital * risk_pct
        stop_distance = abs(entry - stop)
        size = risk_amount / stop_distance if stop_distance > 0 else 0
        
        # Track trade outcome
        return self.track_trade(idx, entry, stop, target, direction, size, candle['timestamp'])
    
    def track_trade(self, entry_idx, entry, stop, target, direction, size, entry_time):
        """Track trade to exit"""
        for i in range(entry_idx+1, min(entry_idx + 48, len(self.df))):
            candle = self.df.iloc[i]
            
            if direction == 'LONG':
                if candle['Low'] <= stop:
                    pnl = (stop - entry) * size
                    # Deduct fees: entry fee + exit fee
                    entry_fee = entry * size * ENTRY_FEE
                    exit_fee = stop * size * EXIT_FEE
                    pnl = pnl - entry_fee - exit_fee
                    return {
                        'number': self.trade_number,
                        'entry_time': entry_time,
                        'exit_time': candle['timestamp'],
                        'direction': direction,
                        'entry': entry,
                        'exit': stop,
                        'pnl': pnl,
                        'result': 'LOSS'
                    }
                if candle['High'] >= target:
                    pnl = (target - entry) * size
                    # Deduct fees: entry fee + exit fee
                    entry_fee = entry * size * ENTRY_FEE
                    exit_fee = target * size * EXIT_FEE
                    pnl = pnl - entry_fee - exit_fee
                    return {
                        'number': self.trade_number,
                        'entry_time': entry_time,
                        'exit_time': candle['timestamp'],
                        'direction': direction,
                        'entry': entry,
                        'exit': target,
                        'pnl': pnl,
                        'result': 'WIN'
                    }
            else:  # SHORT
                if candle['High'] >= stop:
                    pnl = (entry - stop) * size
                    # Deduct fees: entry fee + exit fee
                    entry_fee = entry * size * ENTRY_FEE
                    exit_fee = stop * size * EXIT_FEE
                    pnl = pnl - entry_fee - exit_fee
                    return {
                        'number': self.trade_number,
                        'entry_time': entry_time,
                        'exit_time': candle['timestamp'],
                        'direction': direction,
                        'entry': entry,
                        'exit': stop,
                        'pnl': pnl,
                        'result': 'LOSS'
                    }
                if candle['Low'] <= target:
                    pnl = (entry - target) * size
                    # Deduct fees: entry fee + exit fee
                    entry_fee = entry * size * ENTRY_FEE
                    exit_fee = target * size * EXIT_FEE
                    pnl = pnl - entry_fee - exit_fee
                    return {
                        'number': self.trade_number,
                        'entry_time': entry_time,
                        'exit_time': candle['timestamp'],
                        'direction': direction,
                        'entry': entry,
                        'exit': target,
                        'pnl': pnl,
                        'result': 'WIN'
                    }
        
        # Timeout - close at market
        exit_idx = min(entry_idx + 47, len(self.df) - 1)
        exit_price = self.df.iloc[exit_idx]['Close']
        pnl = (exit_price - entry) * size if direction == 'LONG' else (entry - exit_price) * size
        
        # Deduct fees: entry fee + exit fee
        entry_fee = entry * size * ENTRY_FEE
        exit_fee = exit_price * size * EXIT_FEE
        pnl = pnl - entry_fee - exit_fee
        
        return {
            'number': self.trade_number,
            'entry_time': entry_time,
            'exit_time': self.df.iloc[exit_idx]['timestamp'],
            'direction': direction,
            'entry': entry,
            'exit': exit_price,
            'pnl': pnl,
            'result': 'TIMEOUT'
        }
    
    def analyze_results(self):
        """Analyze backtest results"""
        if not self.trades:
            print("\n⚠️ No trades found!")
            return None
        
        wins = [t for t in self.trades if t['result'] == 'WIN']
        losses = [t for t in self.trades if t['result'] == 'LOSS']
        
        total_pnl = sum(t['pnl'] for t in self.trades)
        win_rate = len(wins) / len(self.trades) * 100
        
        total_wins_pnl = sum(t['pnl'] for t in wins) if wins else 0
        total_losses_pnl = abs(sum(t['pnl'] for t in losses)) if losses else 1
        profit_factor = total_wins_pnl / total_losses_pnl if total_losses_pnl > 0 else 0
        
        roi = (self.capital - self.initial_capital) / self.initial_capital * 100
        
        # Drawdown
        equity = [self.initial_capital]
        for trade in self.trades:
            equity.append(equity[-1] + trade['pnl'])
        
        peak = equity[0]
        max_dd = 0
        max_dd_pct = 0
        for value in equity:
            if value > peak:
                peak = value
            dd = (peak - value) / peak * 100 if peak > 0 else 0
            if dd > max_dd_pct:
                max_dd_pct = dd
                max_dd = peak - value
        
        return {
            'total_trades': len(self.trades),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'profit_factor': profit_factor,
            'initial_capital': self.initial_capital,
            'final_capital': self.capital,
            'roi': roi,
            'avg_win': np.mean([t['pnl'] for t in wins]) if wins else 0,
            'avg_loss': np.mean([t['pnl'] for t in losses]) if losses else 0,
            'max_drawdown': max_dd,
            'max_drawdown_pct': max_dd_pct
        }

# ============================================================================
# 📊 Print Results
# ============================================================================

def print_results(results, trades):
    """Print backtest results"""
    print("\n" + "="*80)
    print("📊 BACKTEST RESULTS")
    print("="*80)
    
    print(f"\n💰 Capital:")
    print(f"   Initial:  ${results['initial_capital']:>15,.2f}")
    print(f"   Final:    ${results['final_capital']:>15,.2f}")
    print(f"   PnL:      ${results['total_pnl']:>15,.2f}")
    print(f"   ROI:      {results['roi']:>15.2f}%")
    
    print(f"\n📈 Trades:")
    print(f"   Total:    {results['total_trades']:>15,}")
    print(f"   Wins:     {results['wins']:>15,} ({results['win_rate']:.1f}%)")
    print(f"   Losses:   {results['losses']:>15,}")
    
    print(f"\n📊 Performance:")
    print(f"   Avg Win:  ${results['avg_win']:>15,.2f}")
    print(f"   Avg Loss: ${results['avg_loss']:>15,.2f}")
    print(f"   PF:       {results['profit_factor']:>16.2f}x")
    
    print(f"\n📉 Risk:")
    print(f"   Max DD:   ${results['max_drawdown']:>15,.2f} ({results['max_drawdown_pct']:.2f}%)")
    
    # Last 10 trades
    print(f"\n📋 Last 10 Trades:")
    print("-"*80)
    for trade in trades[-10:]:
        emoji = "✅" if trade['result'] == 'WIN' else "❌" if trade['result'] == 'LOSS' else "⏱️"
        print(f"{emoji} #{trade['number']:>4} {trade['direction']:>5} | "
              f"{trade['entry_time'].strftime('%Y-%m-%d')} | "
              f"${trade['entry']:>10,.2f} → ${trade['exit']:>10,.2f} | "
              f"PnL: ${trade['pnl']:>+10,.2f}")
    
    print("="*80)

# ============================================================================
# 🚀 Main Execution
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🔄 GHOST WICK STRATEGY BACKTESTER - CCXT Edition")
    print("="*80)
    
    print(f"\n📋 Parameters:")
    print(f"   Exchange:         {EXCHANGE.upper()}")
    print(f"   Symbol:           {SYMBOL}")
    print(f"   Timeframe:        {TIMEFRAME}")
    print(f"   Type:             {'Futures' if USE_FUTURES else 'Spot'}")
    print(f"   Date Range:       {START_DATE} to {END_DATE}")
    print(f"   Ghost Ratio:      {GHOST_RATIO}x")
    print(f"   Min Wick:         {MIN_WICK_PERCENTAGE*100}% or ${MIN_WICK_ABSOLUTE} (Combined: {USE_COMBINED})")
    print(f"   TP Multiplier:    {TP_MULTIPLIER}x")
    print(f"   SL:               {SL_PERCENTAGE*100}%")
    print(f"   Risk SHORT:       {RISK_SHORT*100}%")
    print(f"   Risk LONG:        {RISK_LONG*100}%")
    print(f"   Initial Capital:  ${INITIAL_CAPITAL:,.0f}")
    print(f"   Entry Fee:        {ENTRY_FEE*100}%")
    print(f"   Exit Fee:         {EXIT_FEE*100}%")
    
    print(f"\n⏰ Time Filters:")
    print(f"   Avoid Hours:      {AVOID_HOURS}")
    print(f"   Avoid Days:       {AVOID_DAYS}")
    
    # Fetch data
    df = fetch_data_ccxt(EXCHANGE, SYMBOL, TIMEFRAME, START_DATE, END_DATE, USE_FUTURES)
    
    if df is None or len(df) == 0:
        print("\n❌ Failed to fetch data!")
        exit()
    
    # Save to CSV if requested
    if SAVE_TO_CSV:
        df.to_csv(CSV_FILENAME, index=False)
        print(f"\n💾 Data saved to: {CSV_FILENAME}")
    
    # Run backtest
    backtest = GhostWickBacktest(df, INITIAL_CAPITAL)
    results = backtest.run()
    
    if results:
        print_results(results, backtest.trades)
        
        # Save trades to CSV
        trades_df = pd.DataFrame(backtest.trades)
        filename = f"trades_result.csv"
        trades_df.to_csv(filename, index=False)
        print(f"\n💾 Trades saved to: {filename}")
    
    print("\n✅ Done!\n")