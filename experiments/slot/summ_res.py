# Summarise out/res/*.json by model group: mean +- sd over runs
import json, glob, sys, numpy as np, collections
D = sys.argv[1] if len(sys.argv) > 1 else 'out/res'
grp = collections.defaultdict(list)
for f in sorted(glob.glob(f'{D}/*.json')):
    g = f.split('/')[-1].split('_')[0]; grp[g].append(json.load(open(f)))
ms = lambda v: f'{np.mean(v):.3f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.3f}'
M = ['std', 'swap95', 'swap95_cal', 'swap_full_cal']
for g, R in grp.items():
    print(f'\n### {g} ({len(R)} runs)')
    if 'accuracy' in R[0]:
        print('| variant | ' + ' | '.join(M) + ' |'); print('|---' * (len(M) + 1) + '|')
        for v in R[0]['accuracy']:
            print(f'| {v} | ' + ' | '.join(ms([r['accuracy'][v][m] for r in R]) for m in M) + ' |')
        em = R[0]['entanglement_magic']
        print('\nentanglement/magic:', {k: ms([r['entanglement_magic'][k] for r in R]) for k in em})
        for k in R[0]['pauli_profile']:
            print('pauli', k, [round(float(x), 3) for x in np.mean([r['pauli_profile'][k] for r in R], 0)])
        for dname in R[0]['contrast_share']:
            sh = {k: np.mean([r['contrast_share'][dname][k] for r in R]) for k in R[0]['contrast_share'][dname]}
            agg = collections.defaultdict(float)
            for k, v in sh.items(): agg['RE' if k == 'RE' else k[0]] += v
            byw = collections.defaultdict(float)
            for k, v in sh.items():
                if k != 'RE': byw[int(k[1:])] += v
            print('share', dname, {k: round(v, 3) for k, v in agg.items()}, 'by Pauli weight', {k: round(v, 3) for k, v in sorted(byw.items())})
        P = [r['pom'] for r in R]
        print('POM: p_mean', ms([p['p_mean'] for p in P]), 'delta_mean', ms([p['delta_mean'] for p in P]), 'delta_min', ms([p['delta_min'] for p in P]),
              'certificates (p > 3/4 + delta)', sum(p['n_p_gt_3/4+delta'] for p in P))
    A = [r['anova'] for r in R]
    for part in ('image_driven', 'prior', 'swap_image_driven', 'swap_prior'):
        print('anova', part, {k: ms([a[part][k] for a in A]) for k in A[0][part]})
