import pandas as pd, numpy as np

t = pd.read_csv('rotation_trades.csv', parse_dates=['entry_date', 'exit_date'])
t['pnl'] = t['pnl_$']
t['win'] = t['result'] == 'WIN'
t['dow_entry'] = t['entry_date'].dt.dayofweek
t['year'] = t['entry_date'].dt.year
t['month'] = t['entry_date'].dt.to_period('M').astype(str)

print('=' * 60)
print('OVERALL')
print('=' * 60)
n = len(t)
w = t[t.win]; l = t[~t.win]
print(f'trades={n}  wins={len(w)} ({len(w)/n*100:.0f}%)  losses={len(l)} ({len(l)/n*100:.0f}%)')
print(f'avg win  ${w.pnl.mean():8.1f}   avg loss ${l.pnl.mean():8.1f}')
print(f'med win  ${w.pnl.median():8.1f}   med loss ${l.pnl.median():8.1f}')
print(f'total win ${w.pnl.sum():9.1f}  total loss ${l.pnl.sum():9.1f}  net ${t.pnl.sum():9.1f}')
print(f'PF = {w.pnl.sum()/abs(l.pnl.sum()):.2f}')
print(f'avg hold WIN {w.days.mean():.1f}d   LOSS {l.days.mean():.1f}d')
print(f'avg move%  WIN {w["move_%"].mean():.1f}   LOSS {l["move_%"].mean():.1f}')
print(f'avg size%  WIN {w.size_pct.mean():.1f}   LOSS {l.size_pct.mean():.1f}')

print()
print('=' * 60)
print('LOSS by HOLD DURATION buckets')
print('=' * 60)
bins = [0, 1, 2, 3, 5, 8, 13, 21, 1000]
t['holdb'] = pd.cut(t.days, bins)
g = t.groupby('holdb', observed=True).agg(n=('pnl','size'), winrate=('win','mean'), totpnl=('pnl','sum'), avgpnl=('pnl','mean'))
g['winrate'] = (g['winrate']*100).round(0)
print(g.round(1))

print()
print('=' * 60)
print('LOSS by EXIT REASON')
print('=' * 60)
t['reason_kind'] = np.where(t.exit_reason.str.startswith('rotated'), 'rotated', t.exit_reason)
g2 = t.groupby('reason_kind').agg(n=('pnl','size'), winrate=('win','mean'), totpnl=('pnl','sum'), avgpnl=('pnl','mean'))
g2['winrate'] = (g2['winrate']*100).round(0)
print(g2.round(1))

print()
print('=' * 60)
print('LOSS by COIN')
print('=' * 60)
g3 = t.groupby('coin').agg(n=('pnl','size'), winrate=('win','mean'), totpnl=('pnl','sum')).sort_values('totpnl')
g3['winrate'] = (g3['winrate']*100).round(0)
print(g3.round(1))

print()
print('=' * 60)
print('BY YEAR')
print('=' * 60)
g4 = t.groupby('year').agg(n=('pnl','size'), winrate=('win','mean'), totpnl=('pnl','sum'))
g4['winrate'] = (g4['winrate']*100).round(0)
print(g4.round(1))

print()
print('=' * 60)
print('CONSECUTIVE LOSS STREAKS')
print('=' * 60)
streak = 0; maxs = 0; streak_pnl = 0; worst_streak_pnl = 0
for _, row in t.iterrows():
    if not row.win:
        streak += 1; streak_pnl += row.pnl
        maxs = max(maxs, streak)
        worst_streak_pnl = min(worst_streak_pnl, streak_pnl)
    else:
        streak = 0; streak_pnl = 0
print(f'max consecutive losses: {maxs}')
print(f'worst losing-streak cumulative pnl: ${worst_streak_pnl:.1f}')

print()
print('=' * 60)
print('WORST 12 TRADES')
print('=' * 60)
print(t.nsmallest(12, 'pnl')[['coin','entry_date','days','move_%','size_pct','pnl','exit_reason']].to_string(index=False))

print()
print('=' * 60)
print('SMALL-MOVE LOSSES (rotated out quickly at a small loss = chop/whipsaw)')
print('=' * 60)
chop = l[(l['move_%'].abs() < 5)]
print(f'losses with |move|<5%: {len(chop)} of {len(l)} losses, total ${chop.pnl.sum():.1f}')
print(f'  avg hold {chop.days.mean():.1f}d')
