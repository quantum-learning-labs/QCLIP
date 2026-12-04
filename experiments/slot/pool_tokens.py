# average-pool a patch-token file {'ids', 'tokens' [N, W*W, d]} by 2x2 -> [N, (W/2)^2, d] (half)
import sys, torch, torch.nn.functional as F
src, dst = sys.argv[1], sys.argv[2]
t = torch.load(src); T = t['tokens']; N, G2, d = T.shape; W = int(round(G2 ** 0.5))
out = torch.cat([F.avg_pool2d(T[i:i + 2048].float().reshape(-1, W, W, d).permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1).reshape(-1, (W // 2) ** 2, d).half()
                 for i in range(0, N, 2048)])
torch.save({'ids': t['ids'], 'tokens': out}, dst); print('saved', tuple(out.shape))
