# Pool 7x7 MaskCLIP patch tokens to a GxG grid and PCA-reduce each token to K dims (image-only, unsupervised; fits the cluster quota).
# usage: python patch_pool.py <patch_maskclip.pt> <out_prefix> [K]   -> <out_prefix>_g{2,3,4}_pca{K}.pt (fp16, keys ids, tokens [N, G*G, K])
import sys, torch, torch.nn.functional as F
src, pre = sys.argv[1], sys.argv[2]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 128
t = torch.load(src); X = t['tokens'].float(); N, P, D = X.shape; W = int(round(P ** 0.5))
X = X.reshape(N, W, W, D).permute(0, 3, 1, 2)                       # [N, D, 7, 7]
flat = X.permute(0, 2, 3, 1).reshape(-1, D)
g = torch.Generator().manual_seed(0); sub = flat[torch.randperm(len(flat), generator=g)[:200000]]
mu = sub.mean(0); C = (sub - mu).T @ (sub - mu) / len(sub)
ev, V = torch.linalg.eigh(C.double()); V = V[:, -K:].flip(1).float()
print('PCA', K, 'variance kept %.4f' % (ev[-K:].sum() / ev.sum()).item(), flush=True)
for G in (2, 3, 4):
    Y = F.adaptive_avg_pool2d(X, G).permute(0, 2, 3, 1).reshape(N, G * G, D)
    Z = ((Y - mu) @ V).half()
    torch.save({'ids': t['ids'], 'tokens': Z, 'pca_mean': mu, 'pca_V': V}, f'{pre}_g{G}_pca{K}.pt'); print(G, tuple(Z.shape), flush=True)
