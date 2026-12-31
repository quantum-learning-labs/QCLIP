"""summary of n2pieces.pt: thing / stuff share, cells per object and per piece, per-photo entries"""
import sys, json, torch
D = '/SAN/intelsys/discoviz/tlimback_qclip/comb/'; T = torch.load(sys.argv[1], weights_only=False); P8 = torch.load(D + 'pan8.pt', weights_only=False)
th = P8['seg_thing'][T['seg']]; cat = P8['seg_cat_idx'][T['seg'].long()].long(); names = [c['name'] for c in P8['categories']]
full, pc = T['full'].sum(1).float(), T['piece'].sum(2).float()
q = lambda x: [round(float(v), 2) for v in x.quantile(torch.tensor([.1, .5, .9]))]
top = torch.bincount(cat, minlength=len(names)); o = top.argsort(descending=True)[:15]
out = dict(entries=len(T['row']), thing_share=float(th.float().mean()), cells_full_q10_50_90=q(full), cells_piece_q10_50_90=q(pc.flatten()), cells_full_thing_median=float(full[th].median()), cells_full_stuff_median=float(full[~th].median()) if (~th).any() else None,
           top_categories=[(names[i], int(top[i])) for i in o.tolist()], stats=T['stats'])
print(json.dumps(out, indent=1))
