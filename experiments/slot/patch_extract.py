# CLIP ViT-B/32 patch tokens (7x7 grid) of every ARO crop (data/aro/processed/all.pkl: the row's box cut from the VG image,
# exactly as retrieval.py _crop_images), in the 512-d joint space, two variants:
#   plain:    ln_post(tokens of the last block) @ proj
#   maskclip: ln_post(out_proj(v of the last block's attention)) @ proj   (MaskCLIP, Zhou et al. 2022: keeps locality)
# Also recomputes the pooled vector and compares it with crop_embeddings.pt (sanity check of the crop + preprocess path).
# Output: <out>/patch_{plain,maskclip}.pt = {'ids': LongTensor[N], 'tokens': HalfTensor[N, 49, 512]}
import io, sys, zipfile, torch, clip, pandas as pd
from PIL import Image
import torch.nn.functional as F

data_dir, out = sys.argv[1], sys.argv[2]
arch = sys.argv[3] if len(sys.argv) > 3 else 'ViT-B/32'
tag = '' if arch == 'ViT-B/32' else '_' + arch.split('/')[-1]
dev = 'cuda'
model, preprocess = clip.load(arch, device=dev)
model.eval()
vis = model.visual
d = pd.read_pickle(f'{data_dir}/processed/all.pkl').drop_duplicates('image_id').reset_index(drop=True)
print('crops', len(d), flush=True)
ref = torch.load(f'{data_dir}/processed/crop_embeddings.pt')
zf = zipfile.ZipFile(f'{data_dir}/raw/images.zip')
names = {n.split('/')[-1]: n for n in zf.namelist()}

@torch.no_grad()
def tokens(x):
    x = vis.conv1(x.type(model.dtype))
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = vis.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    x = torch.cat([cls, x], dim=1) + vis.positional_embedding.to(x.dtype)
    x = vis.ln_pre(x).permute(1, 0, 2)                       # LND
    for blk in vis.transformer.resblocks[:-1]:
        x = blk(x)
    last = vis.transformer.resblocks[-1]
    y = last.ln_1(x)
    attn = last.attn
    w_v = attn.in_proj_weight[2 * attn.embed_dim:]; b_v = attn.in_proj_bias[2 * attn.embed_dim:]
    v = F.linear(y, w_v, b_v)
    mask = attn.out_proj(v).permute(1, 0, 2)                  # NLD, MaskCLIP path
    x = last(x).permute(1, 0, 2)                              # NLD, full last block
    pooled = vis.ln_post(x[:, 0, :]) @ vis.proj
    plain = vis.ln_post(x[:, 1:, :]) @ vis.proj
    mask = vis.ln_post(mask[:, 1:, :]) @ vis.proj
    return pooled.float(), plain.half(), mask.half()

ids, P, M, errs = [], [], [], []
B = 256
for a in range(0, len(d), B):
    rows = d.iloc[a:a + B]
    imgs = []
    for r in rows.itertuples():
        img = Image.open(io.BytesIO(zf.read(names[str(r.image_path).split('/')[-1]]))).convert("RGB")
        x, y, w, h = r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h
        buf = io.BytesIO(); img.crop((x, y, x + w, y + h)).save(buf, "JPEG", quality=95)   # same JPEG round trip as crops.zip
        imgs.append(preprocess(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    pooled, plain, mask = tokens(torch.stack(imgs).to(dev))
    for k, r in enumerate(rows.itertuples()):
        if not tag and int(r.image_id) in ref:
            errs.append(F.cosine_similarity(pooled[k].cpu(), ref[int(r.image_id)].float(), dim=0).item())
    ids += [int(i) for i in rows.image_id]; P.append(plain.cpu()); M.append(mask.cpu())
    if a % (20 * B) == 0:
        print(a, 'cos(pooled, stored) min/mean so far', min(errs) if errs else None, sum(errs) / max(len(errs), 1), flush=True)
ids = torch.tensor(ids)
torch.save({'ids': ids, 'tokens': torch.cat(P)}, f'{out}/patch{tag}_plain.pt')
torch.save({'ids': ids, 'tokens': torch.cat(M)}, f'{out}/patch{tag}_maskclip.pt')
print('done', len(ids), 'tokens', tuple(torch.cat(M).shape), 'cos(pooled, stored)', (min(errs), sum(errs) / len(errs)) if errs else 'n/a')
