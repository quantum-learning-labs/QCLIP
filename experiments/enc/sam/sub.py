import sys, numpy as np, torch
k = sys.argv[1]; F = '/tmp/tlimback_gg28/'; G = '/cs/research/pplv/comp_bridge/qclip_wt/gg/out/gg/mask/items.pt'
D = torch.load(G, weights_only=False); r = sorted(set(D['old']['row'].tolist())) + D['held'][:500] + D['train'][:9500]
if len(sys.argv) > 2: r = sorted(set(D['select']['row'].tolist()))
if k == 'rows': torch.save(dict(rows=torch.tensor(r)), sys.stdout.buffer); sys.exit()
at = {x: i for i, x in enumerate(torch.load(F + 'rows.pt', weights_only=False)['rows'].tolist())}; i = np.array([at[x] for x in r]); A = np.load(F + k + '.npy', mmap_mode='r')
np.lib.format.write_array_header_1_0(sys.stdout.buffer, dict(descr=np.lib.format.dtype_to_descr(A.dtype), fortran_order=False, shape=(len(i), *A.shape[1:])))
if True:
    for q in np.array_split(i, 200): sys.stdout.buffer.write(np.ascontiguousarray(A[q]).tobytes())
