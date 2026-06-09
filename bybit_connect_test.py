"""
Step 1 — Bybit API connection test.
Loads keys from .env, connects to Bybit (mainnet), and prints wallet balance.
"""

import os, sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from pybit.unified_trading import HTTP

# ── load .env ────────────────────────────────────────────────────────────────
def _load_env(path='.env'):
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_env()
API_KEY    = os.environ.get('APIKey', '')
API_SECRET = os.environ.get('APISecret', '')

if not API_KEY or not API_SECRET:
    print("[!] APIKey or APISecret missing in .env")
    exit(1)

# ── connect ──────────────────────────────────────────────────────────────────
session = HTTP(
    testnet=False,
    demo=True,       # Bybit demo trading account
    api_key=API_KEY,
    api_secret=API_SECRET,
)

print("\n=== Bybit API Connection Test ===\n")

# ── wallet balance (Unified Trading Account) ─────────────────────────────────
try:
    resp = session.get_wallet_balance(accountType="UNIFIED")
    if resp['retCode'] != 0:
        print(f"[!] API error: {resp['retMsg']}")
        exit(1)

    def _f(val, default=0.0):
        """Safe float — demo API returns '' for unused fields."""
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    account = resp['result']['list'][0]
    total_equity  = _f(account.get('totalEquity'))
    total_wallet  = _f(account.get('totalWalletBalance'))
    total_margin  = _f(account.get('totalMarginBalance'))
    avail_balance = _f(account.get('totalAvailableBalance'))

    print(f"  Account type:       {account.get('accountType')}")
    print(f"  Total equity:       ${total_equity:,.2f} USDT")
    print(f"  Wallet balance:     ${total_wallet:,.2f} USDT")
    if total_margin:
        print(f"  Margin balance:     ${total_margin:,.2f} USDT")
    if avail_balance:
        print(f"  Available balance:  ${avail_balance:,.2f} USDT")

    # individual coin balances (non-zero only)
    coins    = account.get('coin', [])
    non_zero = [c for c in coins if _f(c.get('walletBalance')) > 0]
    if non_zero:
        print(f"\n  Coins held:")
        for c in non_zero:
            print(f"    {c['coin']:<8}  wallet={_f(c['walletBalance']):,.4f}  "
                  f"equity={_f(c.get('equity')):,.4f}  "
                  f"usd_value=${_f(c.get('usdValue')):,.2f}")

except Exception as e:
    print(f"[!] Exception: {e}")
    exit(1)

print("\n=== Connection OK ===\n")
