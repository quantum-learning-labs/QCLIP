cd /cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam; PYTHONDONTWRITEBYTECODE=1 /cs/research/pplv/comp_bridge/.venv/bin/python - <<'P'
import torch
Z = {k: torch.load(f'{k}/group_fresh2.pt')[0] for k in ('comb_Um', 'comb_Vm', 'weak1', 'joint')}; n = 953; J = torch.randint(n, (10000, n), generator=torch.Generator().manual_seed(0))
def ci(x): q = x[J].mean(1).quantile(torch.tensor([.025, .975]).double()); return '%+.4f [%+.4f, %+.4f]' % (x.mean(), *q)
u = Z['comb_Um']; print('mark 1 exact', ci(u['sam', 'J'][0] - u['sam', 'C'][0])); print('J above .5, automatic', ci(u['sam', 'J'][0] - .5)); print('J minus its other-photo score, automatic', ci(u['sam', 'J'][0] - u['sam', 'J'][1]))
for k in ('comb_Vm', 'weak1', 'joint'): print('Um-J minus', k, 'J: automatic', ci(u['sam', 'J'][0] - Z[k]['sam', 'J'][0]), '| labelled', ci(u['true', 'J'][0] - Z[k]['true', 'J'][0]))
print('Um J - H automatic', ci(u['sam', 'J'][0] - u['sam', 'H'][0]))
P
