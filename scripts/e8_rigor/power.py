import numpy as np, pandas as pd
df=pd.read_csv('/tmp/claude-107400005/-home-zehua-oeis-pilot/083ac385-1d68-40ae-a2cc-afd76eba13e5/scratchpad/final.csv')
C=['haiku_direct','haiku_reason','sonnet_direct','sonnet_reason']
print('SD of per-set paired difference vs tenenbaum:')
for c in C:
    s=(df[c]-df.tenenbaum).std(); print(f'  {c:15s} sd={s:.3f}')
sd=np.mean([(df[c]-df.tenenbaum).std() for c in C])
print(f'\npooled sd of paired per-set difference ~ {sd:.3f}')
print('\nsets needed for 80% power, two-sided alpha=.05 (paired t):')
for delta in (0.03,0.05,0.08,0.10,0.15):
    n=(2.8*sd/delta)**2
    print(f'  to detect delta_r={delta:.2f}:  n ~ {n:.0f} sets' + ('  <-- have 255' if n<=255 else '  <-- NOT ENOUGH with 255 sets'))
print('\nwithin-set draw noise: only one accidental duplicate available')
print('  set 2_47_74 sonnet_reason: draws r=0.438 and r=0.083 -> range 0.355 on ONE set')
print('  => averaging K draws per set cuts the draw component by sqrt(K);')
print('     a 20-set x K=10 variance-components pilot is needed to allocate properly.')
