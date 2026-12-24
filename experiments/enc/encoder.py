"""Trainable photo encoder.  Same computation as experiments/gg/gridfeat.py (CLIP ViT-B/16 at 448 px, patch states after block 11 of 12, 128 directions), but the last `train_blocks` blocks and the projection are trained.
Autocast must stay float16: bfloat16 changes single patch states (diag_enc.py), so training needs a gradient scaler.
train_blocks = 0 with a frozen projection reproduces the stored features (test_enc.py).  Output = the site fields gg.GG.image_state reads: grid (14 x 14 patch states), feat (detector boxes), glob (photo mean)."""
import torch, torch.nn as nn, torch.nn.functional as F
MU, SD = (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711); g = 28


class PhotoEncoder(nn.Module):
    def __init__(s, basis, train_blocks=4, train_proj=True):
        super().__init__(); import clip
        v = clip.load('ViT-B/16', device='cpu')[0].visual.float(); s.conv1, s.ln_pre, s.cls = v.conv1, v.ln_pre, v.class_embedding; B = list(v.transformer.resblocks)[:-1]; pe = v.positional_embedding.detach()
        s.pe = nn.Parameter(torch.cat([pe[:1], F.interpolate(pe[1:].reshape(1, 14, 14, -1).permute(0, 3, 1, 2), size=(g, g), mode='bicubic').permute(0, 2, 3, 1).reshape(g * g, -1)]))
        n = len(B) - train_blocks; s.lo, s.hi = nn.ModuleList(B[:n]), nn.ModuleList(B[n:]); s.proj = nn.Linear(768, 128)
        with torch.no_grad(): s.proj.weight.copy_(basis['U'].T); s.proj.bias.copy_(-basis['mu'] @ basis['U'])
        for q in s.parameters(): q.requires_grad_(False)
        for q in s.hi.parameters(): q.requires_grad_(True)
        for q in s.proj.parameters(): q.requires_grad_(train_proj)
        s.register_buffer('mean', torch.tensor(MU)); s.register_buffer('std', torch.tensor(SD)); s.register_buffer('edge', torch.arange(g) / g)

    def tokens(s, x):
        """x [B, 448, 448, 3] uint8 -> patch states [B, 784, 128]"""
        with torch.autocast('cuda', dtype=torch.float16):
            with torch.no_grad():
                x = s.conv1(((x.float() / 255 - s.mean) / s.std).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
                x = s.ln_pre(torch.cat([s.cls.expand(len(x), 1, -1).to(x.dtype), x], 1) + s.pe).permute(1, 0, 2)
                for b in s.lo: x = b(x)
            for b in s.hi: x = b(x)
        return s.proj(x.permute(1, 0, 2)[:, 1:].float())

    def forward(s, x, box, mask):
        """box [B, NOBJ, 4] image fractions, mask [B, NOBJ]"""
        T = s.tokens(x); e = s.edge; wx = (torch.minimum(e + 1 / g, box[..., 2:3]) - torch.maximum(e, box[..., 0:1])).clamp(min=0) + 1e-6; wy = (torch.minimum(e + 1 / g, box[..., 3:4]) - torch.maximum(e, box[..., 1:2])).clamp(min=0) + 1e-6
        w = (wy[..., :, None] * wx[..., None, :]).flatten(2); w = w / w.sum(-1, keepdim=True)
        return dict(feat=(w @ T) * mask[..., None], grid=T.reshape(-1, 14, 2, 14, 2, 128).mean((2, 4)), glob=T.mean(1))
