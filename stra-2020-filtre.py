"""
Ghost Wick Strategy - LIVE TRADING BOT
Monitors live candles and sends Telegram signals 1 minute before candle close
"""

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import requests
from threading import Thread
import sys

# ============================================================================
# 🔧 CONFIGURATION - EDIT HERE!
# ============================================================================

# Exchange Settings
EXCHANGE = 'binance'
SYMBOL = 'BTC/USDT'
TIMEFRAME = '1h'  # 1m, 5m, 15m, 1h, 4h
USE_FUTURES = True

# Strategy Parameters
GHOST_RATIO = 5.0
MIN_WICK_PERCENTAGE = 0.003  # 0.3%
MIN_WICK_ABSOLUTE = 10
USE_COMBINED = True

TP_MULTIPLIER = 2
SL_PERCENTAGE = 0.005  # 0.5%

# Time Filters
AVOID_HOURS = [19, 20, 21, 0, 1, 2, 7, 8]
AVOID_DAYS = ['Friday', 'Saturday']

# Telegram Settings
TELEGRAM_BOT_TOKEN = '8491031122:AAFQcwpjmc9i5FpsGuGQ2HRDul4N6MQNCFg'  # Get from @BotFather
TELEGRAM_CHAT_ID = '7333141722'      # Your chat ID

# Signal Timing
SIGNAL_MINUTES_BEFORE_CLOSE = 1  # Send signal 1 min before candle close

# ============================================================================
# 📱 TELEGRAM FUNCTIONS
# ============================================================================

def send_telegram_message(message):
    """Send message to Telegram"""
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        data = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "HTML"
        }
        response = requests.post(url, data=data, timeout=10)
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Telegram error: {e}")
        return False

def format_signal(signal_data):
    """Format trading signal for Telegram"""
    direction = signal_data['direction']
    entry = signal_data['entry']
    tp = signal_data['tp']
    sl = signal_data['sl']
    timestamp = signal_data['timestamp']
    
    emoji = "🟢" if direction == "LONG" else "🔴"
    
    message = f"""
{emoji} <b>GHOST WICK SIGNAL</b> {emoji}

📊 <b>Pair:</b> {SYMBOL}
⏱ <b>Timeframe:</b> {TIMEFRAME}
📍 <b>Direction:</b> {direction}

💰 <b>Entry:</b> ${entry:,.2f}
🎯 <b>Take Profit:</b> ${tp:,.2f}
🛡 <b>Stop Loss:</b> ${sl:,.2f}

📈 <b>Risk/Reward:</b> 1:{TP_MULTIPLIER}
⏰ <b>Time:</b> {timestamp.strftime('%Y-%m-%d %H:%M:%S')}

⚡️ <b>Execute on Binance Futures Demo!</b>
"""
    return message

# ============================================================================
# ⏰ TIME FILTER
# ============================================================================

def is_time_allowed(timestamp):
    """Check if timestamp is allowed for trading"""
    if timestamp.hour in AVOID_HOURS:
        return False
    if timestamp.strftime('%A') in AVOID_DAYS:
        return False
    return True

# ============================================================================
# 🤖 GHOST WICK DETECTION
# ============================================================================

def detect_ghost_wick(candle):
    """Detect ghost wick pattern"""
    body = abs(candle['close'] - candle['open'])
    upper_wick = candle['high'] - max(candle['open'], candle['close'])
    lower_wick = min(candle['open'], candle['close']) - candle['low']
    
    if body < 1:
        return None
    
    # Bearish ghost (upper wick) -> SHORT signal
    if upper_wick > body * GHOST_RATIO and candle['close'] < candle['open']:
        return {'type': 'BEARISH', 'wick': upper_wick}
    
    # Bullish ghost (lower wick) -> LONG signal
    if lower_wick > body * GHOST_RATIO and candle['close'] > candle['open']:
        return {'type': 'BULLISH', 'wick': lower_wick}
    
    return None

def check_signal(candle):
    """Check if signal is valid"""
    ghost = detect_ghost_wick(candle)
    
    if not ghost:
        return None
    
    # Calculate minimum wick size
    if USE_COMBINED:
        min_wick = max(candle['close'] * MIN_WICK_PERCENTAGE, MIN_WICK_ABSOLUTE)
    else:
        min_wick = MIN_WICK_ABSOLUTE
    
    if ghost['wick'] > min_wick:
        return ghost
    
    return None

# ============================================================================
# 📊 CALCULATE TP/SL
# ============================================================================

def calculate_levels(candle, signal_type):
    """Calculate TP and SL levels - INVERSE ENTRY LOGIC"""
    entry = candle['close']
    
    # CRITICAL: Trade INVERSE of the ghost wick!
    # Bearish Ghost (upper wick) → Go LONG
    # Bullish Ghost (lower wick) → Go SHORT
    
    if signal_type == 'BEARISH':
        # BEARISH GHOST → LONG ENTRY
        direction = 'LONG'
        sl = candle['low'] * (1 - SL_PERCENTAGE)  # SL below the wick low
        risk = entry - sl
        tp = entry + (risk * TP_MULTIPLIER)
    else:  # BULLISH
        # BULLISH GHOST → SHORT ENTRY
        direction = 'SHORT'
        sl = candle['high'] * (1 + SL_PERCENTAGE)  # SL above the wick high
        risk = sl - entry
        tp = entry - (risk * TP_MULTIPLIER)
    
    return {
        'direction': direction,
        'entry': entry,
        'tp': tp,
        'sl': sl
    }

# ============================================================================
# 🔴 LIVE CANDLE MONITOR
# ============================================================================

class LiveCandleMonitor:
    def __init__(self):
        # Initialize exchange
        exchange_class = getattr(ccxt, EXCHANGE)
        self.exchange = exchange_class({'enableRateLimit': True})
        
        if USE_FUTURES:
            self.exchange.options['defaultType'] = 'future'
        
        self.last_candle_time = None
        self.signal_sent_for_current_candle = False
        
        # Get timeframe in minutes
        self.timeframe_minutes = self.exchange.parse_timeframe(TIMEFRAME) // 60
        
        print("\n" + "="*80)
        print("🚀 GHOST WICK LIVE TRADING BOT")
        print("="*80)
        print(f"\n📊 Monitoring: {SYMBOL} | {TIMEFRAME}")
        print(f"📱 Telegram: {'✅ Configured' if TELEGRAM_BOT_TOKEN != 'YOUR_BOT_TOKEN_HERE' else '❌ NOT CONFIGURED'}")
        print(f"⏰ Signal timing: {SIGNAL_MINUTES_BEFORE_CLOSE} min before close")
        print(f"⚙️  Ghost Ratio: {GHOST_RATIO}x | TP: {TP_MULTIPLIER}x | SL: {SL_PERCENTAGE*100}%")
        print("="*80 + "\n")
        
        # Send startup message
        if TELEGRAM_BOT_TOKEN != 'YOUR_BOT_TOKEN_HERE':
            startup_msg = f"""
🤖 <b>Bot Started!</b>

📊 Monitoring: {SYMBOL}
⏱ Timeframe: {TIMEFRAME}
🎯 Strategy: Ghost Wick
⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

✅ Waiting for signals...
"""
            send_telegram_message(startup_msg)
    
    def get_current_candle(self):
        """Fetch the current forming candle"""
        try:
            candles = self.exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=2)
            
            if len(candles) >= 1:
                current = candles[-1]
                return {
                    'timestamp': datetime.fromtimestamp(current[0] / 1000),
                    'open': current[1],
                    'high': current[2],
                    'low': current[3],
                    'close': current[4],
                    'volume': current[5]
                }
            return None
        except Exception as e:
            print(f"❌ Error fetching candle: {e}")
            return None
    
    def get_time_until_close(self, candle_time):
        """Calculate time remaining until candle close"""
        next_close = candle_time + timedelta(minutes=self.timeframe_minutes)
        now = datetime.now()
        remaining = (next_close - now).total_seconds()
        return max(0, remaining)
    
    def format_time(self, seconds):
        """Format seconds into readable time"""
        if seconds >= 3600:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            secs = int(seconds % 60)
            return f"{hours}h {minutes}m {secs}s"
        elif seconds >= 60:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            return f"{int(seconds)}s"
    
    def should_send_signal(self, time_remaining):
        """Check if it's time to send signal (1 min before close)"""
        signal_threshold = SIGNAL_MINUTES_BEFORE_CLOSE * 60  # Convert to seconds
        return time_remaining <= signal_threshold
    
    def process_candle(self, candle):
        """Process current candle and check for signals"""
        time_remaining = self.get_time_until_close(candle['timestamp'])
        
        # Progress bar
        total_time = self.timeframe_minutes * 60
        progress = (total_time - time_remaining) / total_time * 100
        bar_length = 40
        filled = int(bar_length * progress / 100)
        bar = "█" * filled + "░" * (bar_length - filled)
        
        # Clear line and print status
        print(f"\r🕐 Current: {candle['timestamp'].strftime('%H:%M')} | "
              f"Close: ${candle['close']:,.2f} | "
              f"[{bar}] {progress:.0f}% | "
              f"⏱ {self.format_time(time_remaining)} ", end='', flush=True)
        
        # Check if it's a new candle
        if self.last_candle_time != candle['timestamp']:
            self.last_candle_time = candle['timestamp']
            self.signal_sent_for_current_candle = False
            print(f"\n\n{'='*80}")
            print(f"🕐 NEW CANDLE: {candle['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"💰 O: ${candle['open']:,.2f} | H: ${candle['high']:,.2f} | "
                  f"L: ${candle['low']:,.2f} | C: ${candle['close']:,.2f}")
            print(f"{'='*80}\n")
        
        # Check for signal near candle close
        if self.should_send_signal(time_remaining) and not self.signal_sent_for_current_candle:
            
            # Check time filter
            if not is_time_allowed(candle['timestamp']):
                print(f"\n⏰ Signal time filtered out (Hour: {candle['timestamp'].hour}, "
                      f"Day: {candle['timestamp'].strftime('%A')})")
                self.signal_sent_for_current_candle = True
                return
            
            # Check for ghost wick
            signal = check_signal(candle)
            
            if signal:
                # Calculate levels with INVERSE logic
                levels = calculate_levels(candle, signal['type'])
                direction = levels['direction']
                
                signal_data = {
                    'direction': direction,
                    'entry': levels['entry'],
                    'tp': levels['tp'],
                    'sl': levels['sl'],
                    'timestamp': candle['timestamp']
                }
                
                print(f"\n\n{'='*80}")
                print(f"🎯 GHOST WICK DETECTED!")
                print(f"{'='*80}")
                print(f"📍 Direction: {direction}")
                print(f"💰 Entry: ${levels['entry']:,.2f}")
                print(f"🎯 TP: ${levels['tp']:,.2f}")
                print(f"🛡 SL: ${levels['sl']:,.2f}")
                print(f"⏰ Time: {candle['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"{'='*80}\n")
                
                # Send Telegram signal
                if TELEGRAM_BOT_TOKEN != 'YOUR_BOT_TOKEN_HERE':
                    message = format_signal(signal_data)
                    if send_telegram_message(message):
                        print("✅ Signal sent to Telegram!")
                    else:
                        print("❌ Failed to send Telegram signal")
                else:
                    print("⚠️ Telegram not configured - skipping alert")
                
                # Save to log
                self.save_signal_log(signal_data)
                
                self.signal_sent_for_current_candle = True
    
    def save_signal_log(self, signal_data):
        """Save signal to CSV log"""
        try:
            log_data = {
                'timestamp': signal_data['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                'direction': signal_data['direction'],
                'entry': signal_data['entry'],
                'tp': signal_data['tp'],
                'sl': signal_data['sl']
            }
            
            df = pd.DataFrame([log_data])
            
            # Append to existing file or create new
            try:
                existing = pd.read_csv('signals_log.csv')
                df = pd.concat([existing, df], ignore_index=True)
            except FileNotFoundError:
                pass
            
            df.to_csv('signals_log.csv', index=False)
            print("💾 Signal logged to signals_log.csv")
            
        except Exception as e:
            print(f"⚠️ Failed to save log: {e}")
    
    def run(self):
        """Main monitoring loop"""
        print("🔄 Starting live monitoring...\n")
        
        while True:
            try:
                candle = self.get_current_candle()
                
                if candle:
                    self.process_candle(candle)
                else:
                    print("\r⚠️ Waiting for data...", end='', flush=True)
                
                # Update every 5 seconds
                time.sleep(5)
                
            except KeyboardInterrupt:
                print("\n\n🛑 Bot stopped by user")
                if TELEGRAM_BOT_TOKEN != 'YOUR_BOT_TOKEN_HERE':
                    send_telegram_message("🛑 <b>Bot Stopped</b>\n\nMonitoring ended.")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                print("🔄 Retrying in 10 seconds...")
                time.sleep(10)

# ============================================================================
# 📊 PRE-LIVE VERIFICATION BACKTEST
# ============================================================================

def run_verification_backtest(days=7):
    """Run quick backtest on recent data to verify strategy works"""
    print("\n" + "="*80)
    print("🔍 RUNNING VERIFICATION BACKTEST")
    print("="*80)
    print(f"📅 Testing last {days} days to verify strategy...")
    
    try:
        # Initialize exchange
        exchange_class = getattr(ccxt, EXCHANGE)
        exchange = exchange_class({'enableRateLimit': True})
        
        if USE_FUTURES:
            exchange.options['defaultType'] = 'future'
        
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Fetch historical data
        print(f"\n📥 Fetching data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")
        
        start_ts = int(start_date.timestamp() * 1000)
        timeframe_ms = exchange.parse_timeframe(TIMEFRAME) * 1000
        
        all_candles = []
        current_ts = start_ts
        
        while current_ts < int(end_date.timestamp() * 1000):
            candles = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, since=current_ts, limit=1000)
            if not candles:
                break
            all_candles.extend(candles)
            current_ts = candles[-1][0] + timeframe_ms
            if candles[-1][0] >= int(end_date.timestamp() * 1000):
                break
        
        if not all_candles:
            print("❌ No data received!")
            return False
        
        # Convert to DataFrame
        df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        print(f"✅ Loaded {len(df)} candles")
        
        # Simulate signal detection
        signals = []
        for idx in range(len(df)):
            candle = df.iloc[idx]
            
            # Check time filter
            if not is_time_allowed(candle['timestamp']):
                continue
            
            # Check for ghost wick
            signal = check_signal(candle)
            
            if signal:
                # Calculate levels with INVERSE logic
                levels = calculate_levels(candle, signal['type'])
                direction = levels['direction']
                
                signals.append({
                    'timestamp': candle['timestamp'],
                    'direction': direction,
                    'entry': levels['entry'],
                    'tp': levels['tp'],
                    'sl': levels['sl']
                })
        
        # Display results
        print("\n" + "="*80)
        print("📊 VERIFICATION RESULTS")
        print("="*80)
        print(f"\n📅 Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        print(f"📈 Candles analyzed: {len(df)}")
        print(f"🎯 Signals detected: {len(signals)}")
        print(f"📊 Average signals per day: {len(signals) / days:.1f}")
        
        if signals:
            print(f"\n📋 Last {min(5, len(signals))} Signals:")
            print("-"*80)
            for sig in signals[-5:]:
                emoji = "🟢" if sig['direction'] == "LONG" else "🔴"
                print(f"{emoji} {sig['timestamp'].strftime('%Y-%m-%d %H:%M')} | {sig['direction']:>5} | "
                      f"Entry: ${sig['entry']:>10,.2f} | TP: ${sig['tp']:>10,.2f} | SL: ${sig['sl']:>10,.2f}")
            print("-"*80)
        else:
            print("\n⚠️ No signals detected in this period")
            print("💡 This could be normal - Ghost Wick patterns are rare")
            print("💡 Try adjusting GHOST_RATIO or MIN_WICK_PERCENTAGE if needed")
        
        print("\n✅ Strategy verification complete!")
        print("="*80)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Verification failed: {e}")
        return False

# ============================================================================
# 🚀 MAIN
# ============================================================================

if __name__ == "__main__":
    # Validate Telegram configuration
    if TELEGRAM_BOT_TOKEN == 'YOUR_BOT_TOKEN_HERE':
        print("\n⚠️ WARNING: Telegram not configured!")
        print("Please set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        print("\nHow to get:")
        print("1. Talk to @BotFather on Telegram to create a bot and get token")
        print("2. Talk to @userinfobot to get your chat ID")
        print("\nBot will run without Telegram alerts...\n")
        
        response = input("Continue without Telegram? (y/n): ")
        if response.lower() != 'y':
            sys.exit()
    
    # Run verification backtest first
    print("\n🔍 Before going live, let's verify the strategy works correctly...")
    
    verification_success = run_verification_backtest(days=7)
    
    if not verification_success:
        print("\n❌ Verification failed. Please check your configuration.")
        sys.exit()
    
    # Ask for confirmation to start live
    print("\n" + "="*80)
    response = input("\n✅ Verification complete! Start live monitoring? (y/n): ")
    if response.lower() != 'y':
        print("\n🛑 Cancelled by user")
        sys.exit()
    
    # Start the bot
    monitor = LiveCandleMonitor()
    monitor.run()