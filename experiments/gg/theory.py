"""Numerical check (double precision) of the margin identities.  Two nouns, sites j with weight w; A[k, j] = p(noun k | j), B[l, j] = p(modifier l | j), eta = role potential.  A_[ij] = A1i A2j - A1j A2i (2 x 2 minor)
 word evidence      f_k = sum_j w_j A_kj                                              first order in the sites
 attribute margin   P(c) - P(swap) = f11 f22 - f12 f21 = sum_{i<j} w_i w_j A_[ij] B_[ij]        (Cauchy-Binet)
 direction margin   P(c) - P(swap) = sum_{i<j} w_i w_j A_[ij] tanh(D_ij / 2), D = eta_i - eta_j  (symmetric predicate word)
 blur C (row-stochastic, w-stationary: every region state is a mixture of others): words unchanged, attribute x det(C)^2, direction x det(C) on two sites"""
import torch; torch.manual_seed(0); D = torch.double; bad = [0, 0, 0, 0, 0]
for _ in range(2000):
    M = int(torch.randint(2, 9, (1,))); w = torch.rand(M, dtype=D); w /= w.sum(); A, B = torch.rand(2, M, dtype=D), torch.rand(2, M, dtype=D); e = torch.randn(M, dtype=D) * 2; F = (A * w) @ B.T
    m = lambda X: X[0][:, None] * X[1][None] - X[0][None] * X[1][:, None]; W2 = w[:, None] * w[None]; up = torch.triu(torch.ones(M, M, dtype=D), 1); d = e[:, None] - e[None]
    att = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]; bad[0] = max(bad[0], (att - (W2 * m(A) * m(B) * up).sum()).abs().item()); N = (A[0] * w)[:, None] * (A[1] * w)[None]; di = (N * torch.sigmoid(d)).sum() - (N * torch.sigmoid(-d)).sum(); bad[1] = max(bad[1], (di - (W2 * m(A) * torch.tanh(d / 2) * up).sum()).abs().item())
    S = torch.rand(M, M, dtype=D); [S.div_(S.sum(1, keepdim=True)).div_(S.sum(0, keepdim=True)) for _ in range(500)]; C = .5 * (S + S.T); u = torch.full((M,), 1 / M, dtype=D); bad[2] = max(bad[2], ((A @ C.T) @ u - A @ u).abs().max().item())
    c = torch.rand(1, dtype=D).item(); C2 = torch.tensor([[1 - c, c], [c, 1 - c]], dtype=D); A2, B2 = A[:, :2], B[:, :2]; u2 = torch.full((2,), .5, dtype=D); at = lambda A, B: torch.det((A * u2) @ B.T); bad[3] = max(bad[3], (at(A2 @ C2, B2 @ C2) - (1 - 2 * c) ** 2 * at(A2, B2)).abs().item())
    bad[4] = max(bad[4], (torch.det(A2 @ C2) - (1 - 2 * c) * torch.det(A2)).abs().item())
print('largest error: attribute identity %.0e | direction identity %.0e | words unchanged by blur %.0e | attribute x det(C)^2 %.0e | noun minor x det(C) %.0e' % tuple(bad))
