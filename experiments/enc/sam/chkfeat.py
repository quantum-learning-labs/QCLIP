import numpy as np, torch, os
F = '/tmp/tlimback_enc/'; r = torch.load(F + 'rows.pt')['rows']
for k in ('clip', 'dino'): a = np.load(F + k + '.npy', mmap_mode='r'); print(k, a.shape, a.dtype, os.path.getsize(F + k + '.npy'), float(np.abs(a[-1].astype('f4')).mean()))
print('rows', len(r)); assert len(r) == len(a) == 10831; print('FEATS OK')
