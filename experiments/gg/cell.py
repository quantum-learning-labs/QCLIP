"""mean patch state at each of the 14 x 14 positions over all training photos -> out/gg/grid/cell.pt; share of patch variance that is position alone"""
import torch, glob
m = torch.zeros(196, 128, dtype=torch.double); q = 0.; n = 0
for f in sorted(glob.glob('out/gg/grid/train_*of*.pt')):
    g = torch.load(f, mmap=True)['grid']
    for i in torch.arange(len(g)).split(4000): x = g[i[0]:i[-1] + 1].flatten(1, 2).float(); m += x.sum(0).double(); q += x.double().pow(2).sum().item(); n += len(x)
m /= n; c = m.float(); torch.save(c, 'out/gg/grid/cell.pt'); print('photos', n, 'variance explained by position alone: %.3f' % ((m - m.mean(0)).pow(2).sum(1).mean().item() / (q / n / 196 - m.mean(0).pow(2).sum().item())), 'CELL DONE')
