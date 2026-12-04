"""Step 8B-1 checks (GPU, real model at init, PSG val captions): the cavity readout is exact.
[0] detach_norms forward == normal forward (values).
[1] masked leaf reading the true word vector == the unmasked caption (mask bank, base pass).
[2] linear map: r0 == J word_base (linearity of the text TN in the masked word); cavity from autograd (training path) ==
    the gradient of the eval-path affine map; one-word substitution: <s_lin(u'), v> - <s_lin(u0), v> == <u' - u0, cavity>.
[3] training-path log P(w | rest, I) == eval-path log P for the same masked word and image.
[4] literal_loss finite; gradients reach type-tensor rows, candidate word rows, log_scale, b, v_null and image parameters.
  PYTHONPATH=. python tools/tn/s8b_check.py <config.yaml>"""
import sys, torch, pandas as pd, torch.nn.functional as F
from collections import defaultdict
from modules.utils.factory import build_experiment, load_obj
from modules.utils.general import setup_exp
from modules.data_pipeline.engine import DataEngine

config, DEV, SEED = setup_exp(sys.argv[1])
ansatz, im, tm, _ = build_experiment(config, DEV)
de = DataEngine(config, ansatz, DEV)
tr, va = de.compile_text('train'), de.compile_text('val')
de.text_init(tm, pd.concat([tr, va], ignore_index=True)); de.image_init(im)
tm.to(DEV); im.to(DEV)
st = im.struct; print('vocab', st.build_vocab(tr), flush=True)
mapper = load_obj(config['dataset']['eval_mapper'])
batch = next(iter(de.get_loader(va, split='val')))
ib, tb = mapper(batch); caps, img = [], []
for k, cs in enumerate(tb):
    if isinstance(cs[0], str) or isinstance(cs[0][0], dict): cs = [cs]
    caps.append((cs[0][0], cs[0][1])); img.append(k)
    if len(caps) == 24: break
ib = ib[torch.tensor(img)].to(DEV); ok = True
tm.eval(); im.eval()
with torch.no_grad():
    a = tm(caps); tm.detach_norms = True; b = tm(caps); tm.detach_norms = False
e = float((a - b).abs().max()); print(f'[0] detach_norms values: {e:.1e}'); ok &= e < 1e-5
# [1] masked slot reading the true word vector
items, cidx = [], []
for ci, (e_, s_) in enumerate(caps):
    el = st._eligible(e_, s_)
    if el: items.append((e_, s_, el[-1][0], el[-1][1], el[-1][2])); cidx.append(ci)
mk = [(e_, st._masked(s_, [p], [k])) for k, (e_, s_, p, _, _) in enumerate(items)]
Ztrue = torch.stack([st._word_vecs([s_[p]['name'][2:]])[0] for e_, s_, p, _, _ in items]).detach()
tm.data_fn = lambda kind, rows: Ztrue.index_select(0, rows)
with torch.no_grad():
    am = tm(mk); a0 = tm([(e_, s_) for e_, s_, _, _, _ in items])
st._forget([x for _, x in mk])
e = float((am - a0).abs().max()); print(f'[1] masked leaf = true word: {e:.1e} over {len(items)} captions'); ok &= e < 1e-5
# [2] linear map and cavity
with torch.no_grad():
    J, b0, n1, sd, n2, r0 = st.linear_maps([(e_, s_, p) for e_, s_, p, _, _ in items])
    wb = tm.extra['word_base'].double()
    lin = float(((J @ wb) - r0).norm(dim=1).max() / r0.norm(dim=1).min())
print(f'[2a] linearity |J wb - r0| / |r0|: {lin:.1e}'); ok &= lin < 1e-4   # float32 contraction
with torch.no_grad():
    v = F.normalize(im(ib.index_select(0, torch.tensor(cidx, device=DEV))), dim=-1)
q = len(items); Z = tm.extra['word_base'].detach().expand(q, st.D).clone().requires_grad_(True)
mk2 = [(e_, st._masked(s_, [p], [k])) for k, (e_, s_, p, _, _) in enumerate(items)]
tm.data_fn = lambda kind, rows: Z.index_select(0, rows); tm.detach_norms = True
s_lin = tm(mk2); tm.detach_norms = False; st._forget([x for _, x in mk2])
cav, = torch.autograd.grad((s_lin * v).sum(), Z)
with torch.no_grad():
    errs, subs = [], []
    for k in range(q):
        E = torch.cat([torch.zeros(1, st.D, device=DEV), torch.eye(st.D, device=DEV)])
        S = st._s_lin(E, J[k], b0[k], n1[k], sd[k], n2[k]) @ v[k].double()
        ce = S[1:] - S[0]
        errs.append(float((ce - cav[k].double()).norm() / cav[k].double().norm()))
        U = st._word_vecs(st.vocab[items[k][3]][:16]).double()
        Su = st._s_lin(torch.cat([wb.view(1, -1), U]), J[k], b0[k], n1[k], sd[k], n2[k]) @ v[k].double()
        pred = (U - wb) @ cav[k].double()
        subs.append(float(((Su[1:] - Su[0]) - pred).abs().max() / pred.abs().max()))
    e2, e3 = max(errs), max(subs)
    # value check: s_lin(word_base) equals the masked forward's output (normalisations frozen at the neutral caption)
    e4 = max(float((st._s_lin(wb.view(1, -1), J[k], b0[k], n1[k], sd[k], n2[k])[0] - s_lin[k].double()).abs().max()) for k in range(q))
print(f'[2b] cavity autograd vs eval map: {e2:.1e}; substitution vs cavity: {e3:.1e}; s_lin(u0) vs forward: {e4:.1e}')
ok &= e2 < 1e-4 and e3 < 1e-4 and e4 < 1e-5
# [3] training-path log P == eval path (same image, same masked word)
with torch.no_grad():
    d3 = []
    for k in range(q):
        c, t = items[k][3], items[k][4]; U = st._word_vecs(st.vocab[c]); o = st._off[c]
        lg = st.log_scale.exp() * cav[k] @ U.T + st.b[o:o + len(U)]; lp_t = float(lg[t] - torch.logsumexp(lg, 0))
        S = st._s_lin(U, J[k], b0[k], n1[k], sd[k], n2[k]); lg2 = st.log_scale.exp().double() * S @ v[k].double() + st.b[o:o + len(U)].double()
        d3.append(abs(lp_t - float(lg2[t] - torch.logsumexp(lg2, 0))))
print(f'[3] log P train vs eval: {max(d3):.1e}'); ok &= max(d3) < 1e-4
# [4] loss and gradients
tm.train(); im.train(); tm._active.clear()
loss, n = st.literal_loss(caps, ib); loss.backward()
g_type = sum(float(l.grad.norm()) for b_, _, l in tm._active if b_ != tm._word_bank and l.grad is not None)
g_word = sum(float(l.grad.norm()) for b_, _, l in tm._active if b_ == tm._word_bank and l.grad is not None)
g_img = sum(float(p.grad.norm()) for nme, p in im.named_parameters() if not nme.startswith('struct.') and p.grad is not None)
gs = {k_: float(getattr(st, k_).grad.norm()) if getattr(st, k_).grad is not None else 0.0 for k_ in ('log_scale', 'b', 'v_null')}
print(f'[4] loss {float(loss):.3f} words {n}; grad type rows {g_type:.1e} word rows {g_word:.1e} image {g_img:.1e} {gs}')
ok &= bool(torch.isfinite(loss)) and g_type > 0 and g_word > 0 and g_img > 0 and gs['log_scale'] > 0 and gs['b'] > 0
print('ALL OK' if ok else 'CHECK FAILED')
