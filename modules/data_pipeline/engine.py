import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from modules.common import load_pkl, load_obj
from modules.compilation.einsum import tn_metadata, analyse_einsum
from modules.data_pipeline.datasets import build_swap_set, build_swap95
from modules.symbolic.root import apply_root
from modules.data_pipeline.splits import assign, select, sample_rows

class DataEngine:
    def __init__(self, config, ansatz, device):
        self.config = config
        self.ansatz = ansatz
        self.device = device
        
        ds_config = config['dataset']
        self.DatasetClass = load_obj(ds_config['class'])
        self.collate_fn = load_obj(ds_config['collate_fn'])
        self.eval_mapper = load_obj(ds_config['eval_mapper'])
        if config['vision']['method'] == 'amp':
            self.img_transform = v2.Compose([
                v2.ToImage(),               
                v2.ToDtype(torch.float32, scale=True),
                v2.Resize((64, 64))
            ])
        else:
            self.img_transform = None
        self.splits = {}   # pool path -> (split label per row, split record)

    def split_config(self, split):
        return self.config['dataset'][split] if split in ('train', 'val') else self.config['dataset']['test'][split]

    def load_text(self, split):
        # with dataset.split set, text_path is the dataset's pool and the entry's rows are computed (splits.py): the
        # entry's split (train/val/test/all; default its own name) and subset. Without it (configs from before
        # 2026-11-13), text_path is that split's own file.
        # derive: swap builds the subject/object swap set of the rows; swap_negatives adds swapped captions to train;
        # sample: N keeps N rows chosen by the split seed (splits.sample_rows)
        entry = self.split_config(split)
        data = load_pkl(entry["text_path"])
        spec = self.config['dataset'].get('split')
        if spec is not None:
            which = entry.get('split', split)
            if which != 'all' and entry["text_path"] not in self.splits:
                self.splits[entry["text_path"]] = assign(data, spec)
                print(f" Split of {entry['text_path']}: {self.splits[entry['text_path']][1]}")
            labels = self.splits[entry["text_path"]][0] if which != 'all' else None
            data = select(data, labels, which, entry.get('subset'))
        if entry.get('filter'):   # keep rows whose column contains a substring (ARO attribution only: true_caption ' and the ')
            col, text = entry['filter']['column'], entry['filter']['contains']
            data = data[data[col].str.contains(text, regex=False)].reset_index(drop=True)
            print(f" Filter {split}: {col} contains {text!r} -> {len(data)} rows")
        if entry.get('derive') == 'swap':
            data = build_swap_set(data)
        elif entry.get('derive') == 'swap95':   # SVO-Swap, the paper's 95 pairs (datasets.select_swap95)
            data = build_swap95(data)
        if entry.get('sample'):   # a fixed-size test set: the same rows for every model trained on this split
            data = sample_rows(data, int(entry['sample']), spec['seed'] if isinstance(spec, dict) else 0)
        if split == 'train' and self.config.get('swap_negatives', False):
            data = build_swap_set(data, keep_all=True)
        return data

    def split_record(self):
        # the record (spec, sizes, fingerprint id) of the training pool's split, None for per-split files
        entry = self.splits.get(self.config['dataset']['train']['text_path'])
        return entry[1] if entry else None

    def compile_text(self, split):
        compile_kwargs = {}
        if self.config["model_type"] == "vqc":
            compile_kwargs["curry"] = self.config["text"].get("curry", False)
            compile_kwargs["discard"] = self.config["text"].get("discard", False)
            compile_kwargs["spider"] = self.config["text"].get("spider", False)
        data = self.load_text(split)
        root = self.config.get('text', {}).get('root', 'word')   # functor.apply_root
        for col in [c for c in data.columns if c.endswith('_diagram')]:
            data[col] = [[apply_root(t, root) for t in d] if d and isinstance(d[0], list) else apply_root(d, root) for d in data[col]]
        return self.ansatz.compile_dataset(data, **compile_kwargs)

    def text_init(self, text_model, compiled_data):
        if hasattr(text_model, "from_symbols"):
            sym_cols = [c for c in compiled_data.columns if c.endswith("_symbols")]
            symbol_arr = []
            for col in sym_cols:   # skip NaN cells: a column only one split has (e.g. swapped training captions)
                symbol_arr += [v for v in compiled_data[col].tolist() if not isinstance(v, float)]
            
            sym_kwargs = {"id_init": True} if self.config["model_type"] == "vqc" else {}
            text_model.from_symbols(symbol_arr, **sym_kwargs)

        if hasattr(text_model, "from_plans"):
            cols = [col for col in compiled_data.columns if col.endswith('_einsum')]
            plan_stream = []
            for col in cols:
                plan_stream += [v for v in compiled_data[col].tolist() if not isinstance(v, float)]
            text_model.from_plans(list(plan_stream))
        
    def image_init(self, image_model):
        if getattr(image_model, 'pca_dim', None) is not None:   # FrozenCLIP + PCA: fit on the training split's images only
            train = self.load_text('train')
            ids = sorted({int(v) for c in ('pos_image_id', 'neg_image_id', 'image_id') if c in train.columns
                          for v in train[c].dropna()})
            embeddings = torch.load(self.config["dataset"]["train"]["img_path"])
            explained = image_model.fit_pca(torch.stack([embeddings[i] for i in ids]).float())
            self.config.setdefault('vision', {})['pca'] = {'dim': image_model.pca_dim, 'train_images': len(ids),
                                                          'explained_variance': round(explained, 6)}
            print(f"image PCA: {len(ids)} training images -> {image_model.pca_dim} dims ({explained:.3f} of the variance)")
        if self.config['vision']['method'] == 'pca':
            train_embeddings = torch.load(self.config["dataset"]["train"]["img_path"])
            val_embeddings = torch.load(self.config["dataset"]["val"]["img_path"])
            raw_tensor_stack = torch.stack(list(train_embeddings.values()) + list(val_embeddings.values())).to(self.device)
            image_model.fit_image_pca(raw_tensor_stack)

    def describe_einsum(self, model, data=None, return_metrics=False):
        if hasattr(model, "from_symbols"):
            sym_cols = [c for c in data.columns if c.endswith("_symbols")]
            einsum_cols = [c for c in data.columns if c.endswith("_einsum")]
            symbol_arr, einsum_arr = [], []
            for einsum_col, sym_col in zip(einsum_cols, sym_cols):
                symbol_arr += data[sym_col].tolist()
                einsum_arr += data[einsum_col].tolist()
            tn_arr = [(e, t) for e, t in zip(einsum_arr, symbol_arr) if not isinstance(e, float)]
            metrics = tn_metadata(tn_arr)
            print(f"Metrics for {model.__class__.__name__}:")
            print(f" (Max) Qubits: {metrics['max'][0]:.4f} | Gates: {metrics['max'][1]:.4f} | Depth: {metrics['max'][2]:.4f} | Rank: {metrics['max'][3]:.4f} | 2-Qubit Gates: {metrics['max'][4]:.4f}")
            print(f" (Avg) Qubits: {metrics['avg'][0]:.4f} | Gates: {metrics['avg'][1]:.4f} | Depth: {metrics['avg'][2]:.4f} | Rank: {metrics['avg'][3]:.4f} | 2-Qubit Gates: {metrics['avg'][4]:.4f}")
        elif hasattr(model, "einsum_expr"):
            metrics = analyse_einsum(model.einsum_expr.replace('b', ''), model.gate_arr)
            print(f"Metrics for {model.__class__.__name__}:")
            print(f" Qubits: {metrics[0]:.4f} | Gates: {metrics[1]:.4f} | Depth: {metrics[2]:.4f} | Rank: {metrics[3]:.4f} | 2-Qubit Gates: {metrics[4]:.4f}")
        else:
            raise ValueError(f"Model {model.__class__.__name__} does not support einsum description.")
        if return_metrics:
            return metrics

    def get_dataset(self, compiled_data, split='train'):
        DatasetClass = self.DatasetClass if split in ('train', 'val') else load_obj(self.split_config(split)['class'])
        return DatasetClass(compiled_data, self.split_config(split)['img_path'], image_transform=self.img_transform,
                            mode=split if split in ('train', 'val') else 'test')

    def get_loader(self, compiled_data, split='train'):
        collate_fn = self.collate_fn if split in ('train', 'val') else load_obj(self.split_config(split)['collate_fn'])
        if split == 'train' and self.config.get('natural_negatives'):
            # natural hard negatives: batches packed with rows that share the true caption's nouns (natneg.py)
            from modules.data_pipeline.natneg import NounGroupBatchSampler
            ds = self.get_dataset(compiled_data, split=split)
            df, cls = ds.compiled_df, type(ds)
            sampler = NounGroupBatchSampler(df[f'{cls.pos_col}_diagram'], df[cls.pos_col], df[cls.image_col],
                                            self.config['batch_size'], group_size=int(self.config['natural_negatives']))
            return DataLoader(ds, batch_sampler=sampler, collate_fn=collate_fn, num_workers=self.config.get("num_workers", 0),
                              pin_memory=self.config.get('pin_memory', False))
        return DataLoader(self.get_dataset(compiled_data, split=split), batch_size=self.config['batch_size'],
                          collate_fn=collate_fn, shuffle=(split == 'train'), num_workers=self.config.get("num_workers", 0),
                          pin_memory=self.config.get('pin_memory', False))   # pinning copies the caption recipes every batch
