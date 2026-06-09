import pandas as pd
import numpy as np


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def normalize_result(pnl: float) -> str:
    if pnl > 0:
        return "WIN"
    elif pnl < 0:
        return "LOSS"
    return "BREAKEVEN"


def calculate_drawdown(equity_curve: np.ndarray) -> np.ndarray:
    running_max = np.maximum.accumulate(equity_curve)
    return (equity_curve - running_max) / running_max * 100


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 12) -> float:
    if returns.std() == 0:
        return float("inf")
    return (returns.mean() / returns.std()) * np.sqrt(periods_per_year)


# ─────────────────────────────────────────────
#  Core analyser
# ─────────────────────────────────────────────

def analyze_trades(
    csv_file: str,
    max_monthly_dd_percent: float = 4.0,
    initial_capital: float = 10_000.0,
    dd_basis: str = "peak",   # "peak" or "month_start"
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Pre-trade DD filter:
      Before entering any trade, simulate the worst case — assume the trade
      loses its full PnL amount. If that hypothetical loss would push the
      monthly DD beyond the limit, skip the trade entirely.

      - Winning trades are always taken (their worst case is not a loss).
      - A losing trade is only taken if its loss would NOT breach the limit.
      - No permanent monthly stop — every trade is evaluated independently.

    dd_basis:
      "peak"        – DD measured from highest intra-month equity
      "month_start" – DD measured from equity at the start of the month
    """

    df = pd.read_csv(csv_file)
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"]  = pd.to_datetime(df["exit_time"])

    # Bucket by entry_time so a trade entering Jan but exiting Feb
    # is judged against January's DD limit.
    df["month"] = df["entry_time"].dt.to_period("M")

    results       = []
    monthly_stats = []

    current_capital   = initial_capital
    monthly_start_cap = initial_capital
    monthly_peak_cap  = initial_capital
    current_month     = None
    monthly_trades    = []
    monthly_skipped   = 0
    overall_peak      = initial_capital

    def _flush_month():
        if not monthly_trades:
            return
        m_df = pd.DataFrame(monthly_trades)
        monthly_stats.append({
            "month":            current_month,
            "starting_capital": monthly_start_cap,
            "ending_capital":   current_capital,
            "pnl":              current_capital - monthly_start_cap,
            "return_pct":       (current_capital - monthly_start_cap) / monthly_start_cap * 100,
            "max_dd_pct":       m_df["monthly_dd_pct"].min(),
            "trades_taken":     len(monthly_trades),
            "trades_skipped":   monthly_skipped,
            "wins":             (m_df["norm_result"] == "WIN").sum(),
            "losses":           (m_df["norm_result"] == "LOSS").sum(),
            "dd_limit_hit":     m_df["monthly_dd_pct"].min() <= -max_monthly_dd_percent,
        })

    for _, trade in df.iterrows():
        trade_month = trade["month"]

        # ── New month ────────────────────────────────────────────────────
        if current_month != trade_month:
            _flush_month()
            current_month     = trade_month
            monthly_start_cap = current_capital
            monthly_peak_cap  = current_capital
            monthly_trades    = []
            monthly_skipped   = 0

        # ── DD reference point ───────────────────────────────────────────
        dd_reference = monthly_start_cap if dd_basis == "month_start" else monthly_peak_cap

        # ── Pre-trade DD filter ──────────────────────────────────────────
        # Only losing trades can breach the limit — wins always improve equity.
        # For a losing trade, simulate: what would DD be if this trade loses?
        is_loser = trade["pnl"] < 0

        if is_loser:
            capital_if_loss    = current_capital + trade["pnl"]   # pnl is negative
            # Peak won't change on a loss, so reference stays the same
            dd_if_loss         = (capital_if_loss - dd_reference) / dd_reference * 100

            if dd_if_loss <= -max_monthly_dd_percent:
                monthly_skipped += 1
                results.append({
                    **trade.to_dict(),
                    "norm_result":          "LOSS",
                    "capital_before":       current_capital,
                    "capital_after":        current_capital,
                    "trade_taken":          False,
                    "cumulative_capital":   current_capital,
                    "monthly_dd_pct":       (current_capital - dd_reference) / dd_reference * 100,
                    "monthly_stopped":      False,
                    "stop_reason":          (
                        f"Skipped: loss of {trade['pnl']:.2f} would cause "
                        f"DD of {dd_if_loss:.2f}% (limit {max_monthly_dd_percent}%)"
                    ),
                })
                continue

        # ── Execute the trade ────────────────────────────────────────────
        capital_before   = current_capital
        current_capital += trade["pnl"]
        norm_result      = normalize_result(trade["pnl"])

        if current_capital > monthly_peak_cap:
            monthly_peak_cap = current_capital

        dd_ref_after   = monthly_start_cap if dd_basis == "month_start" else monthly_peak_cap
        monthly_dd_pct = (current_capital - dd_ref_after) / dd_ref_after * 100

        if current_capital > overall_peak:
            overall_peak = current_capital

        record = {
            **trade.to_dict(),
            "norm_result":        norm_result,
            "capital_before":     capital_before,
            "capital_after":      current_capital,
            "trade_taken":        True,
            "cumulative_capital": current_capital,
            "monthly_dd_pct":     monthly_dd_pct,
            "monthly_stopped":    False,
            "stop_reason":        None,
        }
        results.append(record)
        monthly_trades.append(record)

    _flush_month()

    results_df       = pd.DataFrame(results)
    monthly_stats_df = pd.DataFrame(monthly_stats)

    # ── Overall statistics ───────────────────────────────────────────────
    taken = results_df[results_df["trade_taken"]].copy()

    if taken.empty:
        return results_df, monthly_stats_df, {"Error": "No trades were taken"}

    wins   = taken[taken["norm_result"] == "WIN"]
    losses = taken[taken["norm_result"] == "LOSS"]

    total_trades   = len(taken)
    n_wins         = len(wins)
    n_losses       = len(losses)
    win_rate       = n_wins / total_trades * 100

    total_win_pnl  = wins["pnl"].sum()
    total_loss_pnl = losses["pnl"].abs().sum()
    avg_win        = wins["pnl"].mean()         if n_wins   > 0 else 0.0
    avg_loss       = losses["pnl"].abs().mean() if n_losses > 0 else 0.0

    profit_factor  = total_win_pnl / total_loss_pnl if total_loss_pnl > 0 else float("inf")
    rr_ratio       = avg_win / avg_loss              if avg_loss       > 0 else float("inf")
    expectancy     = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss)

    equity_curve = taken["cumulative_capital"].values
    drawdown     = calculate_drawdown(equity_curve)
    max_dd       = drawdown.min()
    total_return = (current_capital - initial_capital) / initial_capital * 100

    monthly_returns = monthly_stats_df["return_pct"] / 100
    sharpe          = sharpe_ratio(monthly_returns)

    overall_stats = {
        "Initial Capital":        initial_capital,
        "Final Capital":          current_capital,
        "Total PnL":              current_capital - initial_capital,
        "Total Return (%)":       total_return,
        "Total Signals":          len(results_df),
        "Trades Taken":           total_trades,
        "Trades Skipped":         len(results_df) - total_trades,
        "Winning Trades":         n_wins,
        "Losing Trades":          n_losses,
        "Breakeven Trades":       total_trades - n_wins - n_losses,
        "Win Rate (%)":           win_rate,
        "Profit Factor":          profit_factor,
        "Avg Win":                avg_win,
        "Avg Loss":               avg_loss,
        "Risk/Reward Ratio":      rr_ratio,
        "Expectancy":             expectancy,
        "Max Drawdown (%)":       max_dd,
        "Sharpe Ratio (monthly)": sharpe,
        "Monthly DD Limit (%)":   max_monthly_dd_percent,
        "DD Basis":               dd_basis,
        "Total Months":           len(monthly_stats_df),
    }

    return results_df, monthly_stats_df, overall_stats


# ─────────────────────────────────────────────
#  Pretty-print
# ─────────────────────────────────────────────

def print_statistics(overall_stats: dict, monthly_stats_df: pd.DataFrame) -> None:
    W = 95

    print("\n" + "=" * W)
    print("OVERALL TRADING STATISTICS")
    print("=" * W)
    for key, value in overall_stats.items():
        if isinstance(value, float):
            if any(kw in key for kw in ("Rate", "Return", "Drawdown", "Sharpe", "Ratio", "Expectancy")):
                print(f"  {key:<44} {value:>12.4f}")
            else:
                print(f"  {key:<44} {value:>12.2f}")
        else:
            print(f"  {key:<44} {str(value):>12}")

    print("\n" + "=" * W)
    print("MONTHLY BREAKDOWN")
    print("=" * W)

    hdr = (
        f"  {'Month':<10} {'Start':>10} {'End':>10} {'PnL':>10} "
        f"{'Ret %':>7} {'MaxDD %':>8} {'Taken':>6} {'Skip':>5} {'W/L':>6} {'DD Hit':>7}"
    )
    print(hdr)
    print("  " + "-" * (W - 2))

    for _, row in monthly_stats_df.iterrows():
        print(
            f"  {str(row['month']):<10}"
            f"  {row['starting_capital']:>9.0f}"
            f"  {row['ending_capital']:>9.0f}"
            f"  {row['pnl']:>+9.0f}"
            f"  {row['return_pct']:>6.1f}%"
            f"  {row['max_dd_pct']:>7.2f}%"
            f"  {int(row['trades_taken']):>5}"
            f"  {int(row['trades_skipped']):>4}"
            f"  {int(row['wins'])}/{int(row['losses'])}"
            f"  {'YES' if row['dd_limit_hit'] else 'no':>7}"
        )

    print("=" * W + "\n")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def main() -> None:
    CSV_FILE        = "trades_sweep_tp_leverage.csv"
    MAX_MONTHLY_DD  = 4000000.0
    INITIAL_CAPITAL = 10_00.0
    DD_BASIS        = "peak"    # "peak" or "month_start"

    print(f"\nAnalysing trades — {MAX_MONTHLY_DD}% monthly DD limit ({DD_BASIS} basis)")
    print(f"Initial capital: ${INITIAL_CAPITAL:,.2f}\n")

    results_df, monthly_stats_df, overall_stats = analyze_trades(
        CSV_FILE,
        max_monthly_dd_percent=MAX_MONTHLY_DD,
        initial_capital=INITIAL_CAPITAL,
        dd_basis=DD_BASIS,
    )

    print_statistics(overall_stats, monthly_stats_df)

    results_df.to_csv("detailed_results.csv", index=False)
    monthly_stats_df.to_csv("monthly_statistics.csv", index=False)

    print("Saved:")
    print("  detailed_results.csv   — every signal with execution details")
    print("  monthly_statistics.csv — monthly summary\n")


if __name__ == "__main__":
    main()