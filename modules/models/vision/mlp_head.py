import torch
import torch.nn as nn


class MLPHead(nn.Module):
    # Classical ablation of the VQC image side: the same MLP as QuantumFeatureMap(method='mlp') (in -> in/2 -> LayerNorm -> SiLU),
    # but the last layer gives an out_dim real vector directly instead of the 3*k*layers angles of the feature-map circuit.
    def __init__(self, in_dim: int = 512, out_dim: int = 8):
        super().__init__()
        self.params = nn.ParameterList([])   # no circuit parameters (build_optimizer reads image_model.params)
        self.projector = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.LayerNorm(in_dim // 2),
            nn.SiLU(),
            nn.Linear(in_dim // 2, out_dim),
        )

    def forward(self, img_vecs):
        dev = next(self.projector.parameters()).device
        img_vecs = torch.as_tensor(img_vecs, dtype=torch.float32, device=dev)
        return self.projector(img_vecs.view(img_vecs.shape[0], -1))
