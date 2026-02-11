import pandas as pd
import numpy as np
from datetime import datetime
import sys

def calculate_drawdown(equity_curve):
    """Calculate drawdown from equity curve"""
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - running_max) / running_max * 100
    return drawdown

def analyze_trades_with_monthly_dd_limit(csv_file, max_monthly_dd_percent=10, initial_capital=10000):
    """
    Analyze trading data with monthly drawdown limits
    
    Parameters:
    - csv_file: path to CSV file
    - max_monthly_dd_percent: maximum allowed drawdown per month (%)
    - initial_capital: starting capital
    """
    
    # Read the CSV file
    df = pd.read_csv(csv_file)
    
    # Convert time columns to datetime
    df['entry_time'] = pd.to_datetime(df['entry_time'])
    df['exit_time'] = pd.to_datetime(df['exit_time'])
    
    # Extract month-year for grouping
    df['month'] = df['exit_time'].dt.to_period('M')
    
    # Initialize tracking variables
    results = []
    monthly_stats = []
    
    current_capital = initial_capital
    monthly_start_capital = initial_capital
    monthly_peak_capital = initial_capital
    current_month = None
    monthly_stopped = False
    monthly_trades = []
    
    overall_peak = initial_capital
    
    for idx, trade in df.iterrows():
        trade_month = trade['month']
        
        # Check if we're in a new month
        if current_month != trade_month:
            # Save previous month stats if exists
            if current_month is not None and monthly_trades:
                month_df = pd.DataFrame(monthly_trades)
                monthly_stats.append({
                    'month': current_month,
                    'starting_capital': monthly_start_capital,
                    'ending_capital': current_capital,
                    'pnl': current_capital - monthly_start_capital,
                    'return_pct': ((current_capital - monthly_start_capital) / monthly_start_capital) * 100,
                    'max_dd_pct': month_df['monthly_dd_pct'].min(),
                    'trades_taken': len(monthly_trades),
                    'wins': sum(1 for t in monthly_trades if t['result'] == 'WIN'),
                    'losses': sum(1 for t in monthly_trades if t['result'] == 'LOSS'),
                    'stopped': any(t['monthly_stopped'] for t in monthly_trades)
                })
            
            # Reset for new month
            current_month = trade_month
            monthly_start_capital = current_capital
            monthly_peak_capital = current_capital
            monthly_stopped = False
            monthly_trades = []
        
        # Skip trade if monthly DD limit was hit earlier in the month
        if monthly_stopped:
            results.append({
                **trade.to_dict(),
                'capital_before': current_capital,
                'capital_after': current_capital,
                'trade_taken': False,
                'cumulative_capital': current_capital,
                'monthly_dd_pct': ((current_capital - monthly_peak_capital) / monthly_peak_capital) * 100,
                'monthly_stopped': True,
                'stop_reason': 'Monthly DD limit reached'
            })
            continue
        
        # Execute the trade
        capital_before = current_capital
        current_capital += trade['pnl']
        
        # Update monthly peak
        if current_capital > monthly_peak_capital:
            monthly_peak_capital = current_capital
        
        # Calculate monthly drawdown
        monthly_dd_pct = ((current_capital - monthly_peak_capital) / monthly_peak_capital) * 100
        
        # Check if monthly DD limit is exceeded
        if monthly_dd_pct <= -max_monthly_dd_percent:
            monthly_stopped = True
            stop_reason = f'Monthly DD limit hit: {monthly_dd_pct:.2f}%'
        else:
            stop_reason = None
        
        # Update overall peak
        if current_capital > overall_peak:
            overall_peak = current_capital
        
        trade_result = {
            **trade.to_dict(),
            'capital_before': capital_before,
            'capital_after': current_capital,
            'trade_taken': True,
            'cumulative_capital': current_capital,
            'monthly_dd_pct': monthly_dd_pct,
            'monthly_stopped': monthly_stopped,
            'stop_reason': stop_reason
        }
        
        results.append(trade_result)
        monthly_trades.append(trade_result)
    
    # Save last month stats
    if monthly_trades:
        month_df = pd.DataFrame(monthly_trades)
        monthly_stats.append({
            'month': current_month,
            'starting_capital': monthly_start_capital,
            'ending_capital': current_capital,
            'pnl': current_capital - monthly_start_capital,
            'return_pct': ((current_capital - monthly_start_capital) / monthly_start_capital) * 100,
            'max_dd_pct': month_df['monthly_dd_pct'].min(),
            'trades_taken': len(monthly_trades),
            'wins': sum(1 for t in monthly_trades if t['result'] == 'WIN'),
            'losses': sum(1 for t in monthly_trades if t['result'] == 'LOSS'),
            'stopped': any(t['monthly_stopped'] for t in monthly_trades)
        })
    
    # Convert to DataFrames
    results_df = pd.DataFrame(results)
    monthly_stats_df = pd.DataFrame(monthly_stats)
    
    # Calculate overall statistics
    trades_taken = results_df[results_df['trade_taken'] == True]
    
    if len(trades_taken) > 0:
        total_trades = len(trades_taken)
        winning_trades = len(trades_taken[trades_taken['result'] == 'WIN'])
        losing_trades = len(trades_taken[trades_taken['result'] == 'LOSS'])
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
        
        total_wins = trades_taken[trades_taken['result'] == 'WIN']['pnl'].sum()
        total_losses = abs(trades_taken[trades_taken['result'] == 'LOSS']['pnl'].sum())
        avg_win = trades_taken[trades_taken['result'] == 'WIN']['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = abs(trades_taken[trades_taken['result'] == 'LOSS']['pnl'].mean()) if losing_trades > 0 else 0
        
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        
        # Calculate drawdown
        equity_curve = trades_taken['cumulative_capital'].values
        drawdown = calculate_drawdown(equity_curve)
        max_dd = drawdown.min()
        
        # Calculate overall return
        total_return = ((current_capital - initial_capital) / initial_capital) * 100
        
        # Expectancy
        expectancy = (win_rate/100 * avg_win) - ((100-win_rate)/100 * avg_loss)
        
        overall_stats = {
            'Initial Capital': initial_capital,
            'Final Capital': current_capital,
            'Total PnL': current_capital - initial_capital,
            'Total Return (%)': total_return,
            'Total Trades': total_trades,
            'Trades Taken': len(trades_taken),
            'Trades Skipped': len(results_df[results_df['trade_taken'] == False]),
            'Winning Trades': winning_trades,
            'Losing Trades': losing_trades,
            'Win Rate (%)': win_rate,
            'Profit Factor': profit_factor,
            'Avg Win': avg_win,
            'Avg Loss': avg_loss,
            'Risk/Reward Ratio': avg_win / avg_loss if avg_loss > 0 else float('inf'),
            'Expectancy': expectancy,
            'Max Drawdown (%)': max_dd,
            'Monthly DD Limit (%)': max_monthly_dd_percent,
            'Months with Stops': monthly_stats_df['stopped'].sum()
        }
    else:
        overall_stats = {'Error': 'No trades were taken'}
    
    return results_df, monthly_stats_df, overall_stats


def print_statistics(overall_stats, monthly_stats_df):
    """Print formatted statistics"""
    print("\n" + "="*80)
    print("OVERALL TRADING STATISTICS")
    print("="*80)
    
    for key, value in overall_stats.items():
        if isinstance(value, float):
            if 'Rate' in key or 'Return' in key or 'Drawdown' in key:
                print(f"{key:.<40} {value:>15.2f}%")
            else:
                print(f"{key:.<40} {value:>15.2f}")
        else:
            print(f"{key:.<40} {value:>15}")
    
    print("\n" + "="*80)
    print("MONTHLY BREAKDOWN")
    print("="*80)
    
    print(f"\n{'Month':<15} {'Start $':<12} {'End $':<12} {'PnL':<12} {'Return %':<10} "
          f"{'Max DD %':<10} {'Trades':<8} {'W/L':<8} {'Stopped':<10}")
    print("-" * 110)
    
    for _, month in monthly_stats_df.iterrows():
        stopped_str = "YES" if month['stopped'] else "NO"
        wl_ratio = f"{month['wins']}/{month['losses']}"
        
        print(f"{str(month['month']):<15} "
              f"{month['starting_capital']:<12.2f} "
              f"{month['ending_capital']:<12.2f} "
              f"{month['pnl']:<12.2f} "
              f"{month['return_pct']:<10.2f} "
              f"{month['max_dd_pct']:<10.2f} "
              f"{month['trades_taken']:<8} "
              f"{wl_ratio:<8} "
              f"{stopped_str:<10}")
    
    print("="*80 + "\n")


def main():
    # Configuration
    CSV_FILE = 'trades_result.csv'  # Change this to your CSV file path
    MAX_MONTHLY_DD = 100  # Maximum monthly drawdown percentage
    INITIAL_CAPITAL = 1000  # Starting capital
    
    print(f"\nAnalyzing trades with {MAX_MONTHLY_DD}% monthly drawdown limit...")
    print(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}\n")
    
    # Run analysis
    results_df, monthly_stats_df, overall_stats = analyze_trades_with_monthly_dd_limit(
        CSV_FILE, 
        max_monthly_dd_percent=MAX_MONTHLY_DD,
        initial_capital=INITIAL_CAPITAL
    )
    
    # Print statistics
    print_statistics(overall_stats, monthly_stats_df)
    
    # Save detailed results
    results_df.to_csv('detailed_results.csv', index=False)
    monthly_stats_df.to_csv('monthly_statistics.csv', index=False)
    
    print("Detailed results saved to:")
    print("  - detailed_results.csv (all trades with execution details)")
    print("  - monthly_statistics.csv (monthly summary)")
    

if __name__ == "__main__":
    main()