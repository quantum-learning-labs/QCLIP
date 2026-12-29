"""Detector boxes of the fresh photos by s7_react_graphs.py's rule (top 12 by score), and a small control bundle of old photos"""
import io, json, os, sys, zipfile, numpy as np, torch; from PIL import Image
GG = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; os.chdir(GG); sys.path.insert(0, GG); s = open('tools/tn/s7_react_graphs.py').read(); exec(s[:s.index('def make(')]); P = torch.load(S + 'group.pt')
def boxes(raw, zp, ids):
    z = np.load(raw); at = {int(os.path.splitext(os.path.basename(str(k)))[0]): i for i, k in enumerate(z['keys'])}; bs, rs, BX, RL = z['box_start'], z['rel_start'], z['boxes'], z['rels']; Z = zipfile.ZipFile(zp); out = {}
    for i in ids: k = at[i]; b = BX[bs[k]:bs[k + 1]]; o = build((b, RL[rs[k]:rs[k + 1]]))[0]; b = torch.tensor(b[o]); wh = torch.tensor(Image.open(io.BytesIO(Z.read(f'{i}.jpg'))).size).float(); out[i] = (b[b[:, 5].argsort(descending=True)[:12], :4] / wh.repeat(2)).float().clamp(0, 1)
    return out
old = P['ids'][:200]; q = boxes('data/react/raw_vgx.npz', 'data/vg/natural_pairs.zip', old); same = [q[i].shape == P['det'][i].shape and torch.allclose(q[i], P['det'][i], atol=1e-4) for i in old]; print('old photos with the stored boxes', sum(same), 'of', len(same)); assert sum(same) >= .98 * len(same)
IT = json.load(open(S + 'fresh2_items.json')); ids = [x['i'] for x in IT]; Z = zipfile.ZipFile(S + 'fresh2_photos.zip'); bad = [x['i'] for x in IT if Image.open(io.BytesIO(Z.read(f"{x['i']}.jpg"))).size != tuple(x['size'])]; print('photos whose size differs from the labels', len(bad), bad[:5]); det = boxes(S + 'fresh2_raw.npz', S + 'fresh2_photos.zip', ids); print('boxes per photo', sum(map(len, det.values())) / len(det), 'none', sum(len(v) == 0 for v in det.values()))
c = old[:16]; torch.save(dict(ids=ids, det=det, ctl=dict(ids=c, det={i: P['det'][i] for i in c}, sam={i: P['sam'][i] for i in c}, X=P['X'][:16])), S + 'fresh2_det.pt')
with zipfile.ZipFile(S + 'fresh2_ctl.zip', 'w') as o, zipfile.ZipFile('data/vg/natural_pairs.zip') as n: [o.writestr(f'{i}.jpg', n.read(f'{i}.jpg')) for i in c]
print('DET DONE')
