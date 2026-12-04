# per-crop mean of the MaskCLIP 7x7 patch tokens, saved in the crop_embeddings.pt format {crop id: float32 [512]}
import torch
t = torch.load('data/aro/processed/patch_maskclip.pt', map_location='cpu')
m = t['tokens'].float().mean(1)
ref = torch.load('data/aro/processed/crop_embeddings.pt', map_location='cpu')
out = {int(i): v.clone() for i, v in zip(t['ids'].tolist(), m)}
miss = [k for k in ref if k not in out]
print('crops', len(out), 'missing vs crop_embeddings', len(miss))
c = torch.nn.functional.cosine_similarity(torch.stack([out[k] for k in list(ref)[:2000] if k in out]), torch.stack([ref[k] for k in list(ref)[:2000] if k in out])).mean()
print('mean cosine to CLIP pooled', round(c.item(), 3))
torch.save(out, 'data/aro/processed/maskclip_mean_crop_embeddings.pt')
