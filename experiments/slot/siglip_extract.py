# SigLIP (google/siglip-base-patch16-224) embeddings of every ARO crop (same crops as crop_embeddings.pt: the row's box cut
# from the VG image, JPEG round trip as retrieval.py), plus SigLIP zero-shot text choice on the v1 split-0 test rows.
# Outputs in <out>:
#   siglip_crop_embeddings.pt   {image_id: float32[768]}  pooled image embedding (MAP head = the joint space), drop-in for img_path
#   patch_siglip.pt             {'ids': Long[N], 'tokens': Half[N, 196, 768]}  last-layer patch tokens (post layernorm)
#   siglip_zeroshot.json        zero-shot sigmoid-score text-choice accuracy on test att / rel (split seed 0)
import io, sys, json, zipfile, torch, yaml, pandas as pd
from PIL import Image
from transformers import AutoModel, AutoImageProcessor
from modules.data_pipeline.splits import assign

data_dir, out = sys.argv[1], sys.argv[2]
name = 'google/siglip-base-patch16-224'; dev = 'cuda'
model = AutoModel.from_pretrained(name).to(dev).eval(); improc = AutoImageProcessor.from_pretrained(name)
d_all = pd.read_pickle(f'{data_dir}/processed/all.pkl')
d = d_all.drop_duplicates('image_id').reset_index(drop=True)
zf = zipfile.ZipFile(f'{data_dir}/raw/images.zip'); names = {n.split('/')[-1]: n for n in zf.namelist()}
pooled, ids, toks = {}, [], []
B = 128
with torch.no_grad():
    for a in range(0, len(d), B):
        rows = d.iloc[a:a + B]; imgs = []
        for r in rows.itertuples():
            img = Image.open(io.BytesIO(zf.read(names[str(r.image_path).split('/')[-1]]))).convert("RGB")
            buf = io.BytesIO(); img.crop((r.bbox_x, r.bbox_y, r.bbox_x + r.bbox_w, r.bbox_y + r.bbox_h)).save(buf, "JPEG", quality=95)
            imgs.append(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        px = improc(images=imgs, return_tensors='pt')['pixel_values'].to(dev)
        vo = model.vision_model(pixel_values=px)
        for k, r in enumerate(rows.itertuples()):
            pooled[int(r.image_id)] = vo.pooler_output[k].float().cpu()
        ids += [int(i) for i in rows.image_id]; toks.append(vo.last_hidden_state.half().cpu())
        if a % (40 * B) == 0: print(a, len(d), flush=True)
torch.save(pooled, f'{out}/siglip_crop_embeddings.pt')
torch.save({'ids': torch.tensor(ids), 'tokens': torch.cat(toks)}, f'{out}/patch_siglip.pt')
print('saved', len(pooled), tuple(torch.cat(toks).shape), flush=True)

try:
    from transformers import AutoTokenizer
    tok_ = AutoTokenizer.from_pretrained(name)
except Exception as e:
    print('zero-shot skipped (tokenizer unavailable):', type(e).__name__); sys.exit(0)
# zero-shot text choice on the v1 split-0 test rows (sigmoid score = the SigLIP logit; ranking = cosine)
spec = yaml.safe_load(open('configs/data/aro.yaml'))['split']
d_all['split'] = assign(d_all, spec)[0]
res = {}
with torch.no_grad():
    for sub in ['att', 'rel']:
        t = d_all[(d_all.split == 'test') & (d_all.subset == sub)]
        img = torch.stack([pooled[int(i)] for i in t.image_id]).to(dev); img = img / img.norm(dim=-1, keepdim=True)
        def enc(caps):
            out_ = []
            for a in range(0, len(caps), 256):
                tk = tok_(list(caps[a:a + 256]), padding='max_length', return_tensors='pt').to(dev)
                e = model.get_text_features(**tk); out_.append(e / e.norm(dim=-1, keepdim=True))
            return torch.cat(out_)
        sp, sn = (img * enc(t.true_caption.tolist())).sum(1), (img * enc(t.false_caption.tolist())).sum(1)
        res[sub] = ((sp > sn).float() + 0.5 * (sp == sn).float()).mean().item()
json.dump(res, open(f'{out}/siglip_zeroshot.json', 'w')); print('zero-shot SigLIP', res)
