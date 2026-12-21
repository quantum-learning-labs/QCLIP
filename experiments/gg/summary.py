"""Overnight summary table of every GG run: python3 experiments/gg/summary.py > out/gg/summary.txt"""
import json, glob, os
print('run | ep | val_ll | vrole | vmod | SF | S95 | std | rel | rel_clean | att | att_clean | rsum | pmi/tok | effrank | SF geom-mean | SF shuffled | combo w1 SF/rel/att')
for f in sorted(glob.glob('out/gg/runs/*_s[0-9]/results.json')):
    d = os.path.dirname(f); r = json.load(open(f)); g = json.load(open(d + '/diag.json')) if os.path.exists(d + '/diag.json') else {}
    cb = glob.glob(d + '/combo_*.json'); c = json.load(open(cb[0])) if cb else {}
    def v(x, k='acc'): return f"{x[k]:.3f}" if isinstance(x, dict) and k in x else '-'
    print(' | '.join([os.path.basename(d), str(r['best_epoch']), f"{r['val_ll']:.2f}", f"{r['val_role_swap']:.3f}", f"{r['val_mod_swap']:.3f}",
                      v(r['svo_swap_full']), v(r['svo_swap95']), v(r['svo_std']), v(r['aro_rel']), v(r['aro_rel'], 'acc_clean'), v(r['aro_att']), v(r['aro_att'], 'acc_clean'),
                      f"{r['coco5k']['rsum']:.1f}" if 'coco5k' in r else '-', f"{g['pmi_per_token']:.3f}" if g else '-', f"{g.get('eff_rank', 0):.1f}" if g else '-',
                      f"{g['swaps_geom_mean']['svo_swap_full']:.3f}" if g else '-', f"{g['swaps_crops_shuffled']['svo_swap_full']:.3f}" if g else '-',
                      '/'.join(f"{c[k]['w1']:.3f}" for k in ('svo_swap_full', 'aro_rel', 'aro_att')) if c else '-']))
for f in sorted(glob.glob('out/gg/ground*.json')):
    G = json.load(open(f)); print('\n==', f)
    for k, x in G['grounding'].items(): print('ground', k, {a: round(b, 3) for a, b in x.items()})
    for k, x in G['subsets'].items(): print('subset', k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in x.items()})
