"""Does quieter word evidence help composition, and what does it cost on COCO?  Existing C256 models (failed-read weight .1), nothing retrained.
 Every read of a word on a region gives evidence r = p(word | region) / p(word).  Capped: r -> r / (1 + r / cap).  A word that is clearly there then counts (nearly) the same on every photo; cap = inf is today's model.
 regions 'as today' = the model's prior over which region people talk about; 'equal' = every region equally likely.
 Measured on: natural pairs (colour, direction; Visual Genome labels) and look-alikes that show all words but neither pairing; COCO: 1,000 val photos (all settings), 5,000 test photos (settings named with --test).
 Written down before the run: a cap near 10-30 lifts photo-for-caption on the pairs from .538 to .56-.58 and costs COCO 10-40 points; at 300 it does nothing.
   arr_sat.py <seed> [--test cap:regions,...]   -> out/gg/arr/sat[_test]_s<seed>.json"""
import json, math, os, sys, time, torch, torch.nn.functional as F
seed = int(sys.argv[1]); TEST = sys.argv[3].split(',') if len(sys.argv) > 3 else None; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.argv = ['dials.py', 'none']; import dials as X, structure as ST
G, dev = X.G, X.dev; OUT = 'out/gg/arr/'; t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); torch.set_grad_enabled(False); ST.set_lemmas(json.load(open('out/gg/lemmas.json')))
data = X.Data(['c256']); rd = data.reader('c256', seed).set(tau=.1); base = type(rd)
class Capped(base):
    cap, equal = math.inf, False
    def read(s, h, born):
        lp = base.read(s, h, born)
        if s.cap == math.inf: return lp
        r = lp - s.lp0[h]; return s.lp0[h] + r - F.softplus(r - math.log(s.cap))
    def state(s, S, rows):
        T = base.state(s, S, rows)
        if s.equal: n = T['valid'].sum(1, keepdim=True); T['logpi'] = torch.where(T['valid'], -torch.log(n.float()).expand_as(T['logpi']), T['logpi'])
        return T
rd.__class__ = Capped
IA, IB = json.load(open(OUT + 'pairs_items.json')), json.load(open(OUT + 'pairs_rel_items.json')); TESTS = {'colour': IA['swap'], 'direction': IB['items'], 'look-alikes': IA['near']}; photos = sorted({x[k] for q in TESTS.values() for x in q for k in 'ab'}); row = {i: k for k, i in enumerate(photos)}; caps, at = [], {}
def cap(kind, x, flip):
    if kind == 'direction': n, p = x['n'][::-1] if flip else x['n'], x['p']; k = (*n, p); s = dict(nouns=list(n), mods=[[], []], frames=[(0, ' '.join(ST.lem(w, 'p') for w in p.split()), 1)])
    else: n, c = x['n'], x['c'][::-1] if flip else x['c']; k = (*n, *c); s = dict(nouns=list(n), mods=[[c[0]], [c[1]]], frames=[])
    if k not in at: at[k] = len(caps); caps.append(s)
    return at[k]
SW = {k: torch.tensor([[row[x['a']], row[x['b']], cap(k, x, False), cap(k, x, True)] for x in q]) for k, q in TESTS.items()}; GI = {k: torch.unique(torch.tensor([hash(x['g']) % (1 << 40) for x in q]), return_inverse=True)[1] for k, q in TESTS.items()}
aro = X.Bo.imgmap('img_aro.pt'); rows = torch.tensor([aro[i] for i in photos]); C = G.encode_all(caps, data.V); win = lambda a, b: (a > b).float() + .5 * (a == b).float(); by = lambda v, g: (torch.zeros(int(g.max()) + 1).index_add_(0, g, v) / torch.bincount(g)).mean().item(); say('photos', len(photos), 'captions', len(caps), {k: len(v) for k, v in SW.items()}); R = {}
def pairs():
    P = X.cross(rd, data.S['test']['c256'], rows, C).cpu(); o = {}
    for k, w in SW.items():
        a, b, x, y = w.T
        if k == 'look-alikes': o['look-alikes, right photo first'] = win(P[a, x], P[b, x]).mean().item(); continue
        o[f'{k}, both ways'] = by(win(P[a, x] + P[b, y], P[a, y] + P[b, x]), GI[k]); o[f'{k}, photo for caption'] = by((win(P[a, x], P[b, x]) + win(P[b, y], P[a, y])) / 2, GI[k]); o[f'{k}, bits: signal, gap'] = [((P[a, x] - P[a, y] + P[b, y] - P[b, x]) / 2).mean().item() / math.log(2), ((P[a, x] - P[b, x] + P[a, y] - P[b, y]) / 2).abs().mean().item() / math.log(2)]
    return o
def coco(name): ci = data.sets[name][4]; r = [X.recalls(X.ranks(P, P, ci)) for P in data.scores(rd, 'c256', name)]; k = max((0, 1), key=lambda j: sum(r[j])); return dict(rsum=sum(r[k]), photo_for_caption=sum(r[k][:3]), caption_for_photo=sum(r[k][3:]), read=('raw', 'normalised')[k])
grid = [(c, e) for e in (False, True) for c in (math.inf, 300., 100., 30., 10., 5., 3.)] if TEST is None else [(float(t.split(':')[0]), t.split(':')[1] == 'equal') for t in TEST]
for c, e in grid:
    rd.cap, rd.equal = c, e; o = {} if TEST else pairs(); z = coco('test' if TEST else 'val'); o['COCO ' + ('5k' if TEST else 'val 1k')] = z; R[f'{c}:{"equal" if e else "today"}'] = o; say(f'cap {c:5.0f} regions {"equal   " if e else "as today"} COCO {z["rsum"]:.1f} ({z["photo_for_caption"]:.1f} / {z["caption_for_photo"]:.1f}, {z["read"]})' + ''.join(f' | {k} ' + ('%.3f' % v if isinstance(v, float) else '%.2f / %.2f' % tuple(v)) for k, v in o.items() if not isinstance(v, dict)))
    json.dump(R, open(f'{OUT}sat{"_test" if TEST else ""}_s{seed}.json', 'w'), indent=1)
print('SAT DONE')
