"""Job 3 stage 0 (three one-number dials on the readouts of trained models) and the table swap of job 2.  Evaluation only.
Plan with the fixed pass marks: reports/2026-12-25_gg_all_directions_plan.md.

  tau  a failed read gives the default word p0 with probability tau, otherwise it is repeated (role: coin flip)
  eps  constant floor, p -> (1 - eps) p + eps p0 (role: + eps / 2)
  lam  the word heads' own floor, .05 in training, raised when scoring (role unchanged)
The setting 'today' is tau = 0, eps = 0, lam = .05.  Each dial value is chosen per model family (mean of 3 seeds) on val photos
without region text, once for retrieval and once for the attribute control; only the chosen settings are read on the tests.

  dials.py cache          site features and captions of the val photos without region text -> out/gg/dials/val.pt
  dials.py run gd | g2    stored-number check, val grid, test readings -> val_<run>_<setting>.json, test_<run>_<setting>.pt
  dials.py proper         F (pf runs, --proper fail) with its eps dial, against GD at its own best dial and at tau = 1 (needs run gd)
  dials.py swap           word tables of G2 and GD inside one pointer -> swap_*.pt
  dials.py summary        marks, paired photo-bootstrap intervals, swap table (CPU)
Every finished file is skipped on a restart."""
import collections, json, math, os, pickle, sys, time
import torch, torch.nn.functional as F

ARGS = sys.argv[1:]
sys.argv = ['board.py', 'none']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board as Bo, gg as G

D, NEG, SEEDS = G.D, G.NEG, range(3)
OUT = 'out/gg/dials/'
dev = Bo.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
GRID = {'tau': (.03, .1, .3, 1.), 'eps': (.02, .05, .1, .2, .5), 'lam': (.1, .2, .4, .7)}
SETTINGS = {'today': {}, **{f'{k}{v:g}': {k: v} for k, vs in GRID.items() for v in vs}}
PROPER = {n: v for n, v in SETTINGS.items() if n == 'today' or 'eps' in v}       # F has total probability 1 (tau = 1) by construction: only eps is left
ATT = ('aro_att', 'sc_swap_atribute')
FUSION = (0, .1, .2, .3, .5, .75, 1., 1.5, 2., 3.)                     # the weights tried by board.py
STORED = {'g2': .558, 'gd': .663}                                      # ARO-Att control in the reports
g2_sites = lambda split: G.sites(f'{D}react/graphs_{split}.pt', f'{D}react/crops_{split}.pt')      # sites that G2 reads
run_name = lambda fam, s: f'{fam}_e30d{dict(c128=128, c256=256).get(fam, 64)}_s{s}'
BOTH = 'c64', 'c128', 'sreg', 'c256'                                            # families that read both feature sets
say = lambda *x: print(time.strftime('%H:%M:%S'), *x, flush=True)


def save(x, path):
    """write next to the target, then rename: a killed job leaves no half file"""
    if path.endswith('.json'): json.dump(x, open(path + '.tmp', 'w'), indent=1)
    else: torch.save(x, path + '.tmp')
    os.replace(path + '.tmp', path)


# ------------------------------------------------------------------------------------------------------------ readouts
class Reader:
    """a trained GG model (geometry role, box sites) whose word, predicate and role readouts carry the dials"""

    def __init__(self, model, moment=None):
        """moment [32, 32]: mean of chi chi^T over held-out object sites; it gives the mean role potential of any predicate"""
        assert model.arm == 'gg' and model.geo and model.names == 'pos' and not model.excl and not model.words and model.grid != 'win'
        self.m, self.moment = model, moment
        self.E = {h: F.normalize(getattr(model, f'E_{h}'), dim=-1) for h in 'nmt'}
        self.lp0 = {h: getattr(model, f'lp0_{h}') for h in 'nmt'}
        self.lw0 = {h: self.lp0[h] + getattr(model, f'b_{h}') for h in 'nmt'}                       # log a_w
        self.set()

    def set(self, tau=0., eps=0., lam=.05):
        self.tau, self.eps, self.lam = tau, eps, lam
        self.logL = {h: self.log_top(h) for h in 'nmt'} if tau else None
        return self

    def log_top(self, h):
        """log of the largest eigenvalue of S = sum_w a_w (lam I + (1 - lam) d e_w e_w^T)"""
        E, a, d = self.E[h].double().cpu(), self.lw0[h].double().cpu().exp(), self.m.d
        S = self.lam * a.sum() * torch.eye(d, dtype=torch.double) + (1 - self.lam) * d * E.t() @ (a[:, None] * E)
        return torch.linalg.eigvalsh(S)[-1].log().item()

    def read(self, h, born):
        """log p(w | state) [..., V] of head h from the Born weights <e_w| state |e_w>"""
        lw = self.lw0[h] + torch.log(self.lam + (1 - self.lam) * self.m.d * born)
        if self.tau:
            lz = torch.logsumexp(lw, -1, keepdim=True) - self.logL[h]                               # log success probability
            fail = math.log(self.tau) + torch.log1p(-lz.exp().clamp(max=1))
            lp = torch.logaddexp(lw - self.logL[h], fail + self.lp0[h]) - torch.logaddexp(lz, fail)
        else: lp = torch.log_softmax(lw, -1)
        return torch.logaddexp(lp + math.log(1 - self.eps), self.lp0[h] + math.log(self.eps)) if self.eps else lp

    def role(self, e, c):
        """log probability [..., M, M] that the row site is the subject; e [..., M] potentials, c [..., 1, 1] centre"""
        s, o = e[..., :, None], e[..., None, :]
        if self.tau:
            g, x, y = F.logsigmoid, s + c, o + c
            yes, no = g(x) + g(-y), g(-x) + g(y)                                                    # the two reads disagree
            agree = math.log(self.tau) + torch.logaddexp(g(x) + g(y), g(-x) + g(-y))
            lr = torch.logaddexp(yes, agree - math.log(2)) - torch.logaddexp(torch.logaddexp(yes, no), agree)
        else: lr = F.logsigmoid(s - o)
        return torch.logaddexp(lr + math.log(1 - self.eps), torch.full_like(lr, math.log(self.eps / 2))) if self.eps else lr

    def state(self, S, rows):
        """per photo: site prior, word tables n, m [I, M, V], predicate table t [I, M, M, V], role potentials of every token"""
        st, m = self.m.image_state(S, rows, dev), self.m
        T = dict(logpi=st['logpi'], valid=st['valid'])
        for h in 'nm':
            T[h] = self.read(h, (self.m.reg(st['phi'], h) @ self.E[h].t()).pow(2))
            T[h][:, 0] = self.lp0[h]                                                                # null site
        b = (self.m.reg(st['phi'], 't') @ self.E['t'].t()).pow(2)
        T['t'] = self.read('t', .5 * (b[:, :, None] + b[:, None]))
        T['base'] = torch.einsum('imd,de,ime->im', st['chi'], m.A, st['chi'])
        T['pot'] = (torch.einsum('trd,imd->imtr', m.U, st['chi']).pow(2) * m.sg).sum(-1)
        return T

    def centre(self, preds):
        """minus the mean potential of each predicate over the held-out object sites [Q]"""
        m, R = self.m, self.moment
        tok = (torch.einsum('trd,de,tre->tr', m.U, R, m.U) * m.sg).sum(-1)
        return -((m.A * R).sum() + (tok[preds.clamp(min=0)] * (preds >= 0)).sum(-1))

    def frames(self, T, preds):
        """log factor [I, Q, M, M] (subject site, object site) of each distinct predicate [Q, tokens]; 0 for an empty one"""
        t, on = preds.clamp(min=0), preds >= 0
        words = (T['t'][..., t] * on).sum(-1).permute(0, 3, 1, 2)
        e = (T['base'][..., None] + (T['pot'][..., t] * on).sum(-1)).transpose(1, 2)
        c = self.centre(preds)[:, None, None] if self.tau else None
        return (words + self.role(e, c)) * on[:, 0, None, None]


class ProperReader(Reader):
    """F: words, predicates and role already have total probability 1 (gg.py --proper fail); the only dial left is eps"""

    def set(self, tau=0., eps=0., lam=.05):
        assert tau == 0 and lam == .05
        self.tau, self.eps, self.lam = 0., eps, lam
        return self

    def floor(self, lp, low): return torch.logaddexp(lp + math.log(1 - self.eps), low + math.log(self.eps)) if self.eps else lp

    def state(self, S, rows):
        st, m = self.m.image_state(S, rows, dev), self.m
        T = dict(m.tables(st['phi']), logpi=st['logpi'], valid=st['valid'])
        for h in 'nmt': T[h] = self.floor(T[h], self.lp0[h])
        T['base'] = torch.einsum('imd,de,ime->im', st['chi'], m.A, st['chi'])
        T['pot'] = (torch.einsum('trd,imd->imtr', m.U, st['chi']).pow(2) * m.sg).sum(-1)
        return T

    def role(self, e, c):
        """[sigmoid(eta_s) + sigmoid(-eta_o)] / 2"""
        lr = torch.logaddexp(F.logsigmoid(e)[..., :, None], F.logsigmoid(-e)[..., None, :]) - math.log(2)
        return self.floor(lr, torch.full_like(lr, -math.log(2)))


class Swap:
    """names, predicates, pointer and role from one source, modifiers from another; sources g2, gd, avg.
    avg: normalised mean of the log tables and of the log site priors, with G2's role layer."""

    def __init__(self, readers, names, attrs):
        self.readers, self.names, self.attrs, self.m = readers, names, attrs, readers['g2'].m
        self.role = 'g2' if names == 'avg' else names
        self.frames = readers[self.role].frames

    def state(self, S, rows):
        T = {k: r.state(S[k], rows) for k, r in self.readers.items()}
        mix = lambda src, k: torch.log_softmax((T['g2'][k] + T['gd'][k]) / 2, -1) if src == 'avg' else T[src][k]
        return dict(T[self.role], m=mix(self.attrs, 'm'), **{k: mix(self.names, k) for k in ('logpi', 'n', 't')})


def pack(C):
    """encoded captions -> (nouns, modifiers, elimination plan, frame -> distinct predicate) and the distinct predicates"""
    n, m, _, tok, pl = [c.to(dev) for c in C]
    preds, ix = torch.unique(tok.flatten(0, 1), dim=0, return_inverse=True)
    return (n, m, pl, ix.view(tok.shape[:2])), preds


def loglik(rd, T, cap, preds, io):
    """log p(caption | photo io) [P], as GG.loglik but with the readouts in T"""
    n, m, pl, ix = cap
    U = T['logpi'][io][:, None] + T['n'].transpose(1, 2)[io[:, None], n.clamp(min=0)]                # [P, nouns, M]
    U = U.masked_fill(~T['valid'][io][:, None], NEG)
    U = U + (T['m'].transpose(1, 2)[io[:, None, None], m.clamp(min=0)] * (m >= 0)[..., None]).sum(2)
    empty = torch.full_like(U[:1, :1], NEG); empty[..., 0] = 0
    return rd.m.sumprod(torch.where((n < 0)[..., None], empty, U), rd.frames(T, preds)[io[:, None], ix], pl)


@torch.no_grad()
def cross(rd, S, rows, C, ib=20, cb=1000):
    """score matrix [photos, captions]"""
    nC = len(C[0]); out = torch.zeros(len(rows), nC, device=dev)
    chunks = [(j, *pack([c[j:j + cb] for c in C])) for j in range(0, nC, cb)]
    for i in range(0, len(rows), ib):
        T = rd.state(S, rows[i:i + ib]); ni = len(T['n'])
        for j, cap, preds in chunks:
            nc = len(cap[0]); io = torch.arange(ni, device=dev).repeat_interleave(nc)
            cap = [c.repeat(ni, *[1] * (c.dim() - 1)) for c in cap]
            out[i:i + ni, j:j + nc] = loglik(rd, T, cap, preds, io).view(ni, nc)
    return out


@torch.no_grad()
def margin(rd, S, P, N, I, bs=128):
    """log p(right caption | photo) - log p(wrong caption | photo) per item; items are visited photo by photo"""
    out = torch.zeros(len(I))
    for j in torch.argsort(I, stable=True).split(bs):
        u, io = torch.unique(I[j], return_inverse=True)
        cap, preds = pack([torch.cat([p[j], q[j]]) for p, q in zip(P, N)])
        a, b = loglik(rd, rd.state(S, u), cap, preds, io.to(dev).repeat(2)).chunk(2)
        out[j] = (a - b).cpu()
    return out


def control(rd, S, item):
    """margins with the right photo and with 3 wrong photos (derangements of board.py)"""
    P, N, I = item
    return dict(img=I, true=margin(rd, S, P, N, I), other=torch.stack([margin(rd, S, P, N, Bo.derange(I, s)) for s in range(3)]))


ctl = lambda q: Bo.win(q['true'][None] - q['other']).mean(0)            # right photo's margin beats a wrong photo's margin
gap = lambda q: Bo.win(q['true']) - Bo.win(q['other']).mean(0)          # accuracy with the right photo - with a wrong photo


# ----------------------------------------------------------------------------------------------------------- retrieval
def ranks(text, image, ci):
    """0-based ranks as in board.py: photo of each caption (from text), best own caption of each photo (from image)"""
    k = torch.arange(len(ci), device=dev); own = text[ci, k]
    a = (text > own).sum(0) + .5 * ((text == own).sum(0) - 1)
    best = torch.full((len(image),), -1e30, device=dev).scatter_reduce_(0, ci, image[ci, k], 'amax'); has = best > -1e29
    return dict(t2i=a.cpu(), i2t=(image > best[:, None]).sum(1)[has].float().cpu(), photo=has.nonzero().squeeze(1).cpu())


def recalls(r): return [(r[k] < n).float().mean().item() * 100 for k in ('t2i', 'i2t') for n in (1, 5, 10)]
def rsum(r): return sum(recalls(r))


def flat(rows):
    """[(structures, raw captions)] per photo -> captions, their text, their photo; photos with unequal lists are skipped (board.py)"""
    x = [(s, t, i) for i, (ss, tt) in enumerate(rows) if len(ss) == len(tt) for s, t in zip(ss, tt)]
    return [a[0] for a in x], [a[1] for a in x], torch.tensor([a[2] for a in x], device=dev)


class Data:
    """photos, captions and items of one process; families: G2 reads separate crops, GD the photo pass"""

    def __init__(self, fams):
        self.st = pickle.load(open(G.ST, 'rb')); self.V = Bo.vocab(self.st)
        val, crops = torch.load(OUT + 'val.pt', weights_only=False), torch.load(Bo.OUT + 'bank.pt', weights_only=False)
        self.S = {'test': {}, 'val': {k: val[k] for k in fams if k not in BOTH}, 'bank': {}}
        for k in fams:
            if k in BOTH:                                                                         # both feature sets of the same boxes
                self.S['val'][k] = G.merge_sites(val['gd'], val['g2'])
                self.S['test'][k], self.S['bank'][k] = G.load_sites('eval', 'both'), G.merge_sites(torch.load(Bo.OUT + 'bank_grid.pt', weights_only=False), crops)
                continue
            crop = k == 'g2'
            self.S['test'][k] = g2_sites('eval') if crop else G.grid_sites('eval', ('box', 'glob'))
            self.S['bank'][k] = crops if crop else torch.load(Bo.OUT + 'bank_grid.pt', weights_only=False)
        if 'gd' in fams: [v.update(pf=v['gd']) for v in self.S.values()]
        enc = lambda x: G.encode_all(x, self.V)
        IT = Bo.items(self.st)
        self.items = {k: (enc(IT[k][1]), enc(IT[k][2]), torch.tensor(IT[k][0])) for k in ATT}
        sw = [(i, s, q) for i, (ss, _) in enumerate(val['caps']) for s in ss if (q := swap_mods(s))]
        self.val_swap = enc([x[1] for x in sw]), enc([x[2] for x in sw]), torch.tensor([x[0] for x in sw])
        df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb')); mm = Bo.imgmap('img_coco_val2017.pt')
        coco = torch.tensor([mm[int(k)] for k in df['image_id']]), *flat(zip(self.st['coco5k'], map(list, df['captions'])))
        # caption sets: (which sites, photo rows, structures, texts, photo of each caption); 'board' = val photos of board.py
        self.sets = {'val': ('val', torch.arange(1000), *flat(val['caps'][:1000])),
                     'board': ('bank', torch.arange(1000, 2000), *flat([x[:2] for x in crops['val_caps']])),
                     'test': ('test', *coco)}
        self.enc = {k: enc(v[2]) for k, v in self.sets.items()}
        self.glob = {'val': val['g2']['glob'], 'bank': crops['glob'],                               # CLIP B/32 whole photo
                     'test': torch.load(D + 'react/graphs_eval.pt', weights_only=False)['glob']}

    def reader(self, fam, s):
        """model + mean of chi chi^T over the object sites of all val photos without region text (F needs no mean)"""
        if fam == 'pf':
            m = Bo.load(run_name(fam, s), self.V)
            assert m.proper == 'fail'
            for p in m.parameters(): p.requires_grad_(False)
            return ProperReader(m)
        m = Bo.load(run_name(fam, s), self.V); S = self.S['val'][fam]
        with torch.no_grad(): st = m.image_state(S, torch.arange(len(S['mask'])), dev)
        chi = st['chi'][:, 2:][st['valid'][:, 2:]]
        for p in m.parameters(): p.requires_grad_(False)
        return Reader(m, chi.t() @ chi / len(chi))

    def scores(self, rd, fam, name):
        """caption set -> (log p, log p - log mean over the 1,000 bank photos)"""
        where, rows = self.sets[name][:2]; pick = lambda w: self.S[w] if fam is None else self.S[w][fam]
        L = cross(rd, pick(where), rows, self.enc[name]); b = cross(rd, pick('bank'), torch.arange(1000), self.enc[name])
        return L, L - Bo.lme(b)[None]

    def clip(self):
        """CLIP B/32 scores calibrated as in board.py; the calibration is chosen on 'val' and (to reproduce old numbers) on 'board'"""
        unit = lambda x: F.normalize(x.float(), dim=-1).to(dev); bank = unit(self.glob['bank'][:1000]); raw = {}
        for k, (where, rows, _, tx, _) in self.sets.items():
            T = Bo.clip_text(tx); raw[k] = 100 * unit(self.glob[where][rows]) @ T.t(), 100 * bank @ T.t()
        cal = lambda k, b, t: raw[k][0] - b * (torch.logsumexp(raw[k][1] * t, 0) - math.log(1000))[None] / t
        self.C = {}
        for k in ('val', 'board'):
            ci = self.sets[k][4]
            best = max(((b, t) for b in (0, .25, .5, .75, 1.) for t in (.25, 1., 4.)), key=lambda q: rsum(ranks(*[cal(k, *q)] * 2, ci)))
            self.C[k] = dict(own=cal(k, *best), test=cal('test', *best)); say('clip calibration on', k, best)
        return self

    def weight(self, name, pmi):
        """fusion weight with the best rsum on the caption set"""
        f = {w: rsum(ranks(*[self.C[name]['own'] + w * pmi] * 2, self.sets[name][4])) for w in FUSION}
        return max(f, key=f.get)


def swap_mods(s):
    """the caption with the modifiers of its first two modified nouns exchanged (derive() inside gg.main), or None"""
    k = [i for i, x in enumerate(s['mods'][:G.K]) if x]
    if len(k) < 2 or s['mods'][k[0]] == s['mods'][k[1]]: return None
    mods = [list(x) for x in s['mods']]; mods[k[0]], mods[k[1]] = mods[k[1]], mods[k[0]]
    return dict(s, mods=mods)


# --------------------------------------------------------------------------------------------------------------- parts
def cache():
    if os.path.exists(OUT + 'val.pt'): return say('have val.pt')
    st = pickle.load(open(G.ST, 'rb')); va = pickle.load(open(D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
    ex = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); im = Bo.imgmap('img_coco_train2017.pt')
    told = {x[0] for x in pickle.load(open('out/gg/reg/regions.pkl', 'rb'))}
    keep = [(k, im[int(i)]) for k, i in enumerate(va['image_id']) if int(i) not in ex and int(i) in im and im[int(i)] not in told]
    rows = torch.tensor([r for _, r in keep]); out = dict(rows=rows, caps=[(st['val'][k], list(va['captions'].iloc[k])) for k, _ in keep])
    for fam in ('g2', 'gd'):
        S = g2_sites('train') if fam == 'g2' else G.grid_sites('train', ('box', 'glob'))
        out[fam] = {k: S[k][rows].clone() for k in ('feat', 'geom', 'mask', 'glob')}; del S
    assert torch.equal(out['g2']['mask'], out['gd']['mask'])
    save(out, OUT + 'val.pt'); say('val photos without region text', len(rows))


def check_stored(fam):
    """the control accuracy of the reports from the stored margins (3-seed mean on ARO-Att)"""
    v = [ctl(torch.load(f'{Bo.OUT}text2_{run_name(fam, s)}.pt', weights_only=False)['aro_att']).mean().item() for s in SEEDS]
    say(fam, 'stored ARO-Att control', [round(x, 4) for x in v], 'mean %.4f, reports %.3f' % (sum(v) / 3, STORED[fam]))
    assert abs(sum(v) / 3 - STORED[fam]) < .001


def read_val(data, rd, fam, run, name):
    """one dial setting on the val photos: rsum on 1,000 photos, fusion weight, attribute control on all derived swaps"""
    f = f'{OUT}val_{run}_{name}.json'
    if os.path.exists(f): return
    t0 = time.time(); rd.set(**SETTINGS[name]); L, pmi = data.scores(rd, fam, 'val'); r = ranks(L, pmi, data.sets['val'][4])
    q = control(rd, data.S['val'][fam], data.val_swap)
    out = dict(rsum=rsum(r), att=ctl(q).mean().item(), gap=gap(q).mean().item(), raw=Bo.win(q['true']).mean().item(),
               w=data.weight('val', pmi), n_swaps=len(q['img']))
    save(out, f); say('VAL', run, name, {k: round(v, 4) for k, v in out.items()}, f'{time.time() - t0:.0f}s')


def read_test(data, rd, fam, run, name):
    """one setting on COCO5k (alone, with CLIP) and the two attribute tests; 'today' is compared with the stored numbers"""
    f = f'{OUT}test_{run}_{name}.pt'
    if os.path.exists(f): return
    t0 = time.time(); rd.set(**SETTINGS[name]); text = {k: control(rd, data.S['test'][fam], data.items[k]) for k in ATT}
    if name == 'today':
        old = torch.load(f'{Bo.OUT}text2_{run}.pt', weights_only=False)
        for k in ATT:
            a, b = ctl(text[k]).mean().item(), ctl(old[k]).mean().item()
            off = (text[k]['true'] - old[k]['true']).abs().max()
            say('CHECK', run, k, 'control now %.4f stored %.4f, largest margin difference %.1e' % (a, b, off))
            assert abs(a - b) < .002
    t1 = time.time(); L, pmi = data.scores(rd, fam, 'test'); ci = data.sets['test'][4]
    w = json.load(open(f'{OUT}val_{run}_{name}.json'))['w']; fuse = lambda k, w: ranks(*[data.C[k]['test'] + w * pmi] * 2, ci)
    out = dict(text=text, ci=ci.cpu(), alone=ranks(L, pmi, ci), fused=fuse('val', w), w=w, secs=time.time() - t1)
    if name == 'today':
        old = json.load(open(f'{Bo.OUT}coco_{run if fam in ("pf", *BOTH) else "g1_e30d64_s0" if fam == "g2" else fam + "_e30d64_s0"}.json'))[run]
        wb = data.weight('board', data.scores(rd, fam, 'board')[1]); a, b = rsum(out['alone']), rsum(fuse('board', wb))
        say('CHECK', run, 'COCO5k alone now %.1f stored %.1f' % (a, old['alone']['rsum']),
            '| with CLIP now %.1f (w %s) stored %.1f (w %s)' % (b, wb, old['fused']['rsum'], old['w']))
        assert abs(a - old['alone']['rsum']) < .3
    nums = dict(alone=rsum(out['alone']), fused=rsum(out['fused']), w=w, **{k: ctl(v).mean().item() for k, v in text.items()})
    save(out, f); save(nums, f[:-3] + '.json')
    say('TEST', run, name, {k: round(v, 4) for k, v in nums.items()}, 'coco %.0fs, all %.0fs, peak %.1f GB'
        % (out['secs'], time.time() - t0, torch.cuda.max_memory_reserved() / 1e9))


def choose(fam, settings=SETTINGS):
    """{(claim, dial): setting} with the best 3-seed mean on val; the smallest value wins a tie, 'today' competes in every dial"""
    val = {n: [json.load(open(f'{OUT}val_{run_name(fam, s)}_{n}.json')) for s in SEEDS] for n in settings}
    mean = lambda n, k: sum(x[k] for x in val[n]) / len(SEEDS); out = {}
    for claim in ('rsum', 'att'):
        for dial in GRID: out[claim, dial] = max(['today'] + [n for v in GRID[dial] if (n := f'{dial}{v:g}') in settings], key=lambda n: mean(n, claim))
        out[claim, 'any'] = max((out[claim, d] for d in GRID), key=lambda n: mean(n, claim))
        out[claim, 'floor'] = max((out[claim, d] for d in ('eps', 'lam')), key=lambda n: mean(n, claim))
    return out, mean


def run(fam):
    if fam in STORED: check_stored(fam)
    data = Data([fam]).clip(); say('val swaps', len(data.val_swap[2]), 'val captions', len(data.sets['val'][2]))
    rd = {s: data.reader(fam, s) for s in SEEDS}
    for s in SEEDS:
        read_val(data, rd[s], fam, run_name(fam, s), 'today'); read_test(data, rd[s], fam, run_name(fam, s), 'today')
    for s in SEEDS:
        for n in SETTINGS: read_val(data, rd[s], fam, run_name(fam, s), n)
    pick = choose(fam)[0]; say('chosen on val', fam, {' '.join(k): v for k, v in pick.items()})
    for n in dict.fromkeys(pick.values()):
        for s in SEEDS: read_test(data, rd[s], fam, run_name(fam, s), n)


def both(new='c64'):
    """a model on both feature sets with its dials against G2 and GD (and C64), each at its own best dial from val (needs their runs)"""
    blind = [load(Bo.OUT + x) for x in sorted(os.listdir(Bo.OUT)) if x.startswith('text2_blind_e30_s')]
    wrong, M = {k: torch.stack([b[k]['true'] for b in blind]).mean(0) < 0 for k in ATT}, {}
    pick = {fam: choose(fam)[0] for fam in dict.fromkeys(('g2', 'gd', 'c64') + (BOTH if new == 'all' else (new,)))}; print(HEAD)
    for fam in pick:
        for n in dict.fromkeys(['today', *pick[fam].values()]):
            q = [load(f'{OUT}test_{run_name(fam, s)}_{n}.pt') for s in SEEDS]
            M[fam, n] = dict(text_measures([x['text'] for x in q], wrong), rsum=rank_measure([x['alone'] for x in q], q[0]['ci']),
                             fused=rank_measure([x['fused'] for x in q], q[0]['ci']))
            show(f'{fam} {n}', {k: boot(v) for k, v in M[fam, n].items()})
    for claim in ('today', 'rsum', 'att'):
        n = {fam: 'today' if claim == 'today' else pick[fam][claim, 'any'] for fam in pick}
        for a, b in [(a, b) for a in list(pick)[2:] for b in pick if b in ('g2', 'gd') or (b == 'c64' != a) or (a, b) in (('sreg', 'c128'), ('c256', 'c128'))]:
            r = {k: boot(minus(M[a, n[a]][k], M[b, n[b]][k])) for k in SHOW}
            print(f'{a} ({n[a]}) - {b} ({n[b]}) [dial for {claim}] ' + '  '.join(f'{k} {fmt(k, r[k])}' for k in ('rsum', 'fused', 'att', 'bal')))


def proper():
    """the calibrated comparison of job 3 stage 1: every family gets its best dial from val, then one reading of the tests"""
    data = Data(['gd']).clip(); rd = {s: data.reader('pf', s) for s in SEEDS}
    for s in SEEDS:
        for n in PROPER: read_val(data, rd[s], 'pf', run_name('pf', s), n)
    pick = choose('pf', PROPER)[0]; say('chosen on val', 'pf', {' '.join(k): v for k, v in pick.items()})
    for n in dict.fromkeys(['today', *pick.values()]):
        for s in SEEDS: read_test(data, rd[s], 'pf', run_name('pf', s), n)
    gd = choose('gd')[0]; ref = {s: data.reader('gd', s) for s in SEEDS}
    for s in SEEDS: read_test(data, ref[s], 'gd', run_name('gd', s), 'tau1')
    blind = [load(Bo.OUT + x) for x in sorted(os.listdir(Bo.OUT)) if x.startswith('text2_blind_e30_s')]
    wrong, M = {k: torch.stack([b[k]['true'] for b in blind]).mean(0) < 0 for k in ATT}, {}
    print(HEAD)
    for fam, names in (('gd', ['today', 'tau1', *gd.values()]), ('pf', ['today', *pick.values()])):
        for n in dict.fromkeys(names):
            q = [load(f'{OUT}test_{run_name(fam, s)}_{n}.pt') for s in SEEDS]
            M[fam, n] = dict(text_measures([x['text'] for x in q], wrong), rsum=rank_measure([x['alone'] for x in q], q[0]['ci']),
                             fused=rank_measure([x['fused'] for x in q], q[0]['ci']))
            show(f'{fam} {n}', {k: boot(v) for k, v in M[fam, n].items()})
    need = {'rsum': -5, 'att': -.01}
    for claim in ('rsum', 'att'):
        a = pick[claim, 'any']
        for label, b in (('best dial of each', gd[claim, 'any']), ('GD at tau = 1', 'tau1'), ('raw GD, raw F', 'today')):
            x = 'today' if b == 'today' else a; r = {k: boot(minus(M['pf', x][k], M['gd', b][k])) for k in SHOW}
            verdict = '' if label != 'best dial of each' else ' -> ' + ('PASS' if r[claim][0] >= need[claim] else 'MISS')
            print(f'F ({x}) - GD ({b}) [{label}] {claim} {fmt(claim, r[claim])}{verdict} | ' + '  '.join(f'{k} {fmt(k, r[k])}' for k in ('rsum', 'fused', 'att', 'bal') if k != claim))


def swap():
    data = Data(['g2', 'gd']); src = ('g2', 'gd', 'avg')
    for k in data.S: assert torch.equal(data.S[k]['g2']['mask'], data.S[k]['gd']['mask']), k
    say('box masks of the two feature sets are equal on', {k: len(v['g2']['mask']) for k, v in data.S.items()})
    for s in SEEDS:
        rd = {k: data.reader(k, s) for k in ('g2', 'gd')}
        for a in src:
            for b in src:
                f = f'{OUT}swap_{a}_{b}_s{s}.pt'
                if os.path.exists(f): continue
                q = {k: control(Swap(rd, a, b), data.S['test'], data.items[k]) for k in ATT}
                save(q, f); say('SWAP names', a, 'attributes', b, 's', s, {k: round(ctl(v).mean().item(), 4) for k, v in q.items()})
        f = f'{OUT}swapcoco_s{s}.pt'
        if os.path.exists(f): continue
        ci = data.sets['test'][4]; out = dict(ci=ci.cpu()); tot = [0, 0]
        for a in src:
            sc = data.scores(Swap(rd, a, a), None, 'test'); out[a] = ranks(*sc, ci)
            if a != 'avg': tot = [x + y for x, y in zip(tot, sc)]
        out['sum'] = ranks(*tot, ci); save(out, f); say('SWAP COCO5k s', s, {k: round(rsum(v), 1) for k, v in out.items() if k != 'ci'})


# ------------------------------------------------------------------------------------------------------------- summary
load = lambda f: torch.load(f, weights_only=False)


def boot(tests, n=4000):
    """tests = [[(x, photo id of x), ...], ...] -> mean of all term means and its 95% photo-bootstrap interval.
    Terms of one test share the resampled photos; different tests are resampled separately."""
    k = sum(len(t) for t in tests); b, point = 0, sum(x.double().mean().item() for t in tests for x, _ in t) / k
    for i, terms in enumerate(tests):
        ids = torch.cat([p for _, p in terms]); there, size = ids.unique(), int(ids.max()) + 1
        g = torch.Generator().manual_seed(i); r = [there[torch.randint(len(there), (200, len(there)), generator=g)] for _ in range(n // 200)]
        per_photo = lambda x, p: torch.zeros(size).double().index_add_(0, p, x.double())
        for x, p in terms:
            s, c = per_photo(x, p), per_photo(torch.ones(len(p)), p)
            b = b + torch.cat([s[j].sum(1) / c[j].sum(1) for j in r]) / k
    return point, b.quantile(.025).item(), b.quantile(.975).item()


def minus(a, b): return [[(x - y, p) for (x, p), (y, _) in zip(s, t)] for s, t in zip(a, b)]


def text_measures(qs, wrong):
    """seed-mean per-item values of the attribute tests.  att, gap, bal: mean over the two tests;
    bal: mean of the items where the words are right and the items where they mislead (prior-wrong)"""
    img = {k: qs[0][k]['img'] for k in ATT}
    c, d = ({k: torch.stack([fn(q[k]) for q in qs]).mean(0) for k in ATT} for fn in (ctl, gap))
    half = {k: [(c[k][m], img[k][m]) for m in (wrong[k], ~wrong[k])] for k in ATT}
    out = dict(att=[[(c[k], img[k])] for k in ATT], gap=[[(d[k], img[k])] for k in ATT], bal=[half[k] for k in ATT])
    for i, test in enumerate(('aro', 'swap')):
        out |= {test: out['att'][i:i + 1], f'gap_{test}': out['gap'][i:i + 1], f'bal_{test}': out['bal'][i:i + 1]}
    return out


def rank_measure(rs, ci):
    """seed-mean rsum as two terms (captions, photos); the factor 2 makes the mean of the terms the rsum"""
    hits = lambda k: torch.stack([2 * 100. * sum((r[k] < n).float() for n in (1, 5, 10)) for r in rs]).mean(0)
    return [[(hits('t2i'), ci), (hits('i2t'), rs[0]['photo'])]]


SHOW = ('rsum', 'fused', 'aro', 'swap', 'att', 'gap_aro', 'gap_swap', 'bal_aro', 'bal_swap', 'bal')
HEAD = f'{"":26s}' + ' '.join(f'{k:>9s}' for k in SHOW)
points = lambda k: k in ('rsum', 'fused')
def fmt(k, t): return ('%+.1f [%+.1f, %+.1f]' if points(k) else '%+.3f [%+.3f, %+.3f]') % t


def show(name, levels):
    cell = lambda k: '-' if k not in levels else '%.1f' % levels[k][0] if points(k) else '%.3f' % levels[k][0]
    print(f'{name:26s}' + ' '.join(f'{cell(k):>9s}' for k in SHOW))


def summary():
    blind = [load(Bo.OUT + x) for x in sorted(os.listdir(Bo.OUT)) if x.startswith('text2_blind_e30_s')]
    wrong = {k: torch.stack([b[k]['true'] for b in blind]).mean(0) < 0 for k in ATT}
    print('words mislead (prior-wrong):', {k: f'{int(v.sum())} of {len(v)}' for k, v in wrong.items()})
    print('intervals: 95%, photos resampled, seeds averaged (seed spread not included)')
    out = collections.defaultdict(dict); dial_summary(wrong, out)
    if all(os.path.exists(f'{OUT}swapcoco_s{s}.pt') for s in SEEDS): swap_summary(wrong, out)
    f = OUT + time.strftime('summary_%m%d_%H%M%S.json'); save(out, f); print('\nwritten', f)


def dial_summary(wrong, out):
    M, pick = {}, {}
    for fam in ('gd', 'g2'):
        pick[fam], mean = choose(fam)
        print(f'\n== {fam.upper()} on val (3-seed means)\n{"":10s}' + ' '.join(f'{n:>7s}' for n in SETTINGS))
        for k, p in (('rsum', '7.1f'), ('att', '7.3f')): print(f'{k:10s}' + ' '.join(f'{mean(n, k):{p}}' for n in SETTINGS))
        print('chosen:', {' '.join(k): v for k, v in pick[fam].items()}, '\ntests\n' + HEAD)
        for n in dict.fromkeys(['today', *pick[fam].values()]):
            q = [load(f'{OUT}test_{run_name(fam, s)}_{n}.pt') for s in SEEDS]; ci = q[0]['ci']
            M[fam, n] = dict(text_measures([x['text'] for x in q], wrong), rsum=rank_measure([x['alone'] for x in q], ci),
                             fused=rank_measure([x['fused'] for x in q], ci))
            lv = out['level'][f'{fam} {n}'] = {k: boot(v) for k, v in M[fam, n].items()}; show(f'{fam} {n}', lv)
    print('\nnot calibrated by the dials:')
    for n, f in (('CLIP B/32', 'text2_clip.pt'), ('CLIP B/16', 'clip16.pt')):
        lv = out['level'][n] = {k: boot(v) for k, v in text_measures([load(Bo.OUT + f)], wrong).items()}; show(n, lv)

    print('\n== PLAN MARKS, JOB 3 STAGE 0   rsum = COCO5k alone; att = mean of the ARO-Att and swap-attribute controls')
    marks = collections.defaultdict(list); need = {'rsum': (5, 3), 'att': (.03, .01)}
    for claim in ('rsum', 'att'):
        for fam in ('gd', 'g2'):
            p = {d: pick[fam][claim, d] for d in ('tau', 'eps', 'lam', 'any', 'floor')}
            pairs = [(f'best {d} - today', p[d], 'today') for d in ('tau', 'eps', 'lam', 'any')]
            for label, a, b in pairs + [('best tau - best of (eps, lam)', p['tau'], p['floor'])]:
                r = {k: boot(minus(M[fam, a][k], M[fam, b][k])) for k in SHOW}; out['diff'][f'{claim} {fam} {label}'] = dict(a=a, b=b, **r)
                rest = '  '.join(f'{k} {fmt(k, r[k])}' for k in ('rsum', 'fused', 'att', 'aro', 'swap', 'bal') if k != claim)
                print(f'{claim:4s} {fam} {label:30s}{a:>7s} - {b:7s} {claim} {fmt(claim, r[claim])}  | {rest}')
                for mark, key, size in (('free', 'any', need[claim][0]), ('failure', 'best of', need[claim][1])):
                    if key in label: marks[mark, claim].append(r[claim][0] >= size and r[claim][1] > 0)
    for claim in ('rsum', 'att'):
        free, fail = marks['free', claim], marks['failure', claim]
        print(f'FREE GAIN ({claim}), needed for both: gd {free[0]}, g2 {free[1]} ->', 'PASS' if all(free) else 'NOT PASSED')
        print(f'FAILURE OUTCOME MATTERS ({claim}): gd {fail[0]}, g2 {fail[1]} ->', 'yes' if all(fail) else 'one model only' if any(fail) else 'no')
    out['marks'] = {' '.join(k): v for k, v in marks.items()}


def swap_summary(wrong, out):
    """nine cells (names source / attributes source), the plain sum of the two models, and whom the attributes follow"""
    src = ('g2', 'gd', 'avg'); W = {}; co = [load(f'{OUT}swapcoco_s{s}.pt') for s in SEEDS]
    cells = {(a, b): [load(f'{OUT}swap_{a}_{b}_s{s}.pt') for s in SEEDS] for a in src for b in src}
    add = lambda p, q: {k: dict(img=p[k]['img'], **{j: p[k][j] + q[k][j] for j in ('true', 'other')}) for k in ATT}
    cells['sum', 'sum'] = [add(p, q) for p, q in zip(cells['g2', 'g2'], cells['gd', 'gd'])]
    print('\n== TABLE SWAP   names / attributes   (names = noun and predicate tables, pointer, role)\n' + HEAD)
    for (a, b), q in cells.items():
        W[a, b] = text_measures(q, wrong)
        if a == b: W[a, b]['rsum'] = rank_measure([c[a] for c in co], co[0]['ci'])
        lv = out['swap'][f'{a} / {b}'] = {k: boot(v) for k, v in W[a, b].items()}; show(f'{a} / {b}', lv)
    for a, b in ((('gd', 'g2'), ('g2', 'g2')), (('gd', 'gd'), ('g2', 'gd')), (('g2', 'gd'), ('g2', 'g2')), (('gd', 'gd'), ('gd', 'g2')),
                 (('gd', 'g2'), ('g2', 'gd')), (('avg', 'avg'), ('gd', 'gd')), (('sum', 'sum'), ('gd', 'gd')), (('avg', 'avg'), ('g2', 'g2')),
                 (('sum', 'sum'), ('g2', 'g2'))):
        label = ' / '.join(a) + '  -  ' + ' / '.join(b)
        r = out['swap_diff'][label] = {k: boot(minus(W[a][k], W[b][k])) for k in ('att', 'bal', 'aro', 'swap', 'rsum') if k in W[a] and k in W[b]}
        print(f'{label:28s}' + '  '.join(f'{k} {fmt(k, v)}' for k, v in r.items()))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    dict(cache=cache, run=run, swap=swap, proper=proper, both=both, summary=summary)[ARGS[0]](*ARGS[1:])
    print('DIALS', *ARGS, 'DONE')
