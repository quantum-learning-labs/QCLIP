# Mean noun state of a trained SlotSVO checkpoint (RES_MODULE=res_nbar): ||nbar||^2 over the vocabulary, and the Theorem-4 prediction
# of the amplitude term's gradient share, ||abar||^2 + ||bbar||^2 (role states in the verb frame: H8 slot circuits are unitary, so = 2||nbar||^2).
import torch
def run(G):
    model = G['model']; torch.set_grad_enabled(False); nN = len(G['nouns'])
    P = model.gather([(k, 0, k) for k in range(nN)])[0]; n = model.nstate(P)
    n = n / n.abs().pow(2).sum(-1, keepdim=True).sqrt()
    nb = n.mean(0); out = {'ckpt': G['args'].resources, 'n_nouns': nN, 'nbar_sq': nb.abs().pow(2).sum().item(), 'haar_expect': 1.0 / nN}
    out['pred_re_grad_share'] = 2 * out['nbar_sq']; out['seconds'] = 0.0
    return out
