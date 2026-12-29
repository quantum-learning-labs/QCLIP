"""How often candidate region sets cover the objects of the (already used) 530 two-instance items"""
import json, torch
S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; P = torch.load(S + 'group.pt'); IT = [x for x in json.load(open('/cs/research/pplv/comp_bridge/qclip_wt/gg/out/gg/vgx/group_items.json')) if x['pool'] == 0 and x['i'] in set(P['ids'])]
def win(sizes, stride):
    o = []
    for w, h in sizes:
        nx, ny = [max(1, round((1 - s) / (s * stride)) + 1) for s in (w, h)]; o += [[x, y, x + w, y + h] for x in torch.linspace(0, 1 - w, nx).tolist() for y in torch.linspace(0, 1 - h, ny).tolist()]
    return torch.tensor(o)
def iou(a, b): w = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1); A, B = [(q[:, 2:] - q[:, :2]).prod(-1) for q in (a, b)]; return w / (A[:, None] + B[None] - w)
W1 = win([(.25, .25), (.5, .5), (1, 1)], .5); W2 = win([(.125, .125), (.25, .25), (.25, .5), (.5, .25), (.5, .5), (.5, 1), (1, .5), (1, 1)], .5); print('windows', len(W1), len(W2))
n, sets = len(IT), dict(det=lambda i: P['det'][i], detsam=lambda i: torch.cat([P['det'][i], P['sam'][i]]), win49=lambda i: W1, win_many=lambda i: W2, detsam_win=lambda i: torch.cat([P['det'][i], P['sam'][i], W2]))
fr = lambda b, s: [b[0] / s[0], b[1] / s[1], (b[0] + b[2]) / s[0], (b[1] + b[3]) / s[1]]; ar = []
for k, f in sets.items():
    q, o = [], []
    for x in IT: T = lambda l: torch.tensor([fr(b, x['size']) for b in l]).clamp(0, 1); g = f(x['i']).float(); q.append(iou(T(x['men']), g).max(1).values); o.append(iou(T([z['box'] for z in x['facts']]), g).max(1).values)
    al = torch.tensor([bool((a >= .5).all() and (b >= .5).all()) for a, b in zip(q, o)]).float().mean(); q, o = torch.cat(q), torch.cat(o); print(f'COVER {k:10s} IoU .5: instances {(q >= .5).float().mean():.3f} objects {(o >= .5).float().mean():.3f} every box {al:.3f} | IoU .3: instances {(q >= .3).float().mean():.3f} objects {(o >= .3).float().mean():.3f} | mean best IoU instances {q.mean():.2f} objects {o.mean():.2f}')
a = torch.tensor([[z['box'][2] * z['box'][3] / x['size'][0] / x['size'][1] for z in x['facts']] for x in IT]).flatten(); print('object area as a share of the photo, quartiles', a.quantile(torch.tensor([.25, .5, .75])).tolist())
