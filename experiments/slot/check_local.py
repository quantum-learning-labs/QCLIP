# check: tr(rho_A H_A) + tr(rho_B H_B) (slot_svo einsums) == <t|(H_A x I)|t> + <t|(I x H_B)|t>; swap sensitivity
import torch
torch.manual_seed(0); D = 8; c = 5
t = torch.randn(c, D * D, dtype=torch.complex128); t = t / t.norm(dim=-1, keepdim=True); T = t.reshape(c, D, D)
M = torch.randn(3, 2, D, D, dtype=torch.complex128); H = 0.5 * (M + M.conj().transpose(-1, -2))
rA = torch.einsum('cab,cdb->cad', T, T.conj()); rB = torch.einsum('cab,cae->cbe', T, T.conj())
S = (torch.einsum('cad,ida->ci', rA, H[:, 0]) + torch.einsum('cad,ida->ci', rB, H[:, 1])).real
I = torch.eye(D, dtype=torch.complex128)
R = torch.stack([torch.stack([(t[k].conj() @ (torch.kron(H[i, 0], I) + torch.kron(I, H[i, 1])) @ t[k]).real for i in range(3)]) for k in range(c)])
print('max |local - operator form|', (S - R).abs().max().item())
s, o = torch.randn(D, dtype=torch.complex128), torch.randn(D, dtype=torch.complex128); s, o = s / s.norm(), o / o.norm()
f = lambda x, y: torch.kron(x, y)
for name, v in [('s o', f(s, o)), ('o s', f(o, s))]:
    Tv = v.reshape(1, D, D); a = torch.einsum('cab,cdb->cad', Tv, Tv.conj()); b = torch.einsum('cab,cae->cbe', Tv, Tv.conj())
    print(name, (torch.einsum('cad,ida->ci', a, H[:, 0]) + torch.einsum('cad,ida->ci', b, H[:, 1])).real.squeeze().tolist())
assert (S - R).abs().max() < 1e-10; print('LOCAL CHECK OK')
