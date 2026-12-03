from types import SimpleNamespace
import pandas as pd
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, ReduceLROnPlateau

from modules.compilation.quantum.ansatz import build_ansatz
from modules.compilation.classical.tensor_network import TNCompiler
from modules.compilation.classical.decompositions import MPS
from modules.compilation.classical.neural import MLPCompiler
from modules.compilation.classical.tokens import TokenCompiler

from modules.models.text.einsum_quantum import VQCModel
from modules.models.text.einsum_classical import TNModel
from modules.models.text.neural_model import MLPModel
from modules.models.text.micro_clip import MicroCLIPModel

from modules.models.vision.quantum_map import QuantumFeatureMap
from modules.models.vision.clip import FrozenCLIP
from modules.models.vision.image_model import TTNImageModel

from modules.models.fusion.criteria import FS_InfoNCE, InfoNCE, UJ_InfoNCE, Pauli_InfoNCE, HS_InfoNCE, Sigmoid_FS
from modules.models.fusion.run import CheckpointManager
from modules.data_pipeline.engine import DataEngine

def build_loss(config):
    discard = config['text'].get('discard', False)
    loss_name = config.get('loss', 'pauli' if discard else 'fs')
    if loss_name in ('pauli', 'uj') and not discard:
        raise ValueError(f"loss '{loss_name}' needs density matrices: set text.discard: true")
    ls, temp = config.get('label_smoothing', 0.1), config.get('temperature', 0.07)
    if loss_name == 'pauli':
        return Pauli_InfoNCE(label_smoothing=ls, temperature=temp, num_qubits=config['embedding_qubits'],
                             purity_weight=config.get('purity_weight', 0.1))
    if loss_name == 'uj':
        return UJ_InfoNCE(label_smoothing=ls, temperature=temp)
    if loss_name == 'hs':
        return HS_InfoNCE(label_smoothing=ls, temperature=temp)
    if loss_name == 'fs':
        return FS_InfoNCE(label_smoothing=ls, temperature=temp, learn_temperature=config.get('learn_temperature', False))
    if loss_name == 'sigmoid':
        if discard:
            raise ValueError("loss 'sigmoid' is for pure states (text.discard: false)")
        return Sigmoid_FS(t_init=config.get('sigmoid_t_init', 10.0), b_init=config.get('sigmoid_b_init', -10.0))
    raise ValueError(f"Unknown loss '{loss_name}' (pauli, uj, hs, fs, sigmoid)")

def build_experiment(config, device):
    model_type = config['model_type']
    
    root = config.get('text', {}).get('root', 'word')
    if root == 'frobenius':
        if model_type != 'vqc':
            raise NotImplementedError("text.root frobenius is implemented for model_type vqc (the copy box is a gate circuit)")
        if config['text']['s'] != config['embedding_qubits']:
            raise ValueError(f"text.root frobenius reads the sentence wire out: set text.s = embedding_qubits ({config['embedding_qubits']})")

    if model_type == 'tn':
        compiler = config['text']
        obmap = {'n': compiler['n'], 's': compiler['s'], 'p': compiler['p'], 'out': config['embedding_dim']}
        mps_proc = MPS(bond_dim=config['text']['bond_dim'], max_order=config['text']['max_order'])
        ansatz = TNCompiler(obmap=obmap, decomp_fn=mps_proc)
        
        if config['vision']['method'] == 'amp':   # the CLIP vector itself (PCA to embedding_dim if < 512)
            image_model = FrozenCLIP(in_dim=config.get('image_in_dim', 512), pca_dim=config['embedding_dim']).to(device)
        else:
            image_model = TTNImageModel(embedding_dim=config['embedding_dim']).to(device)

        text_model = TNModel(out_dim=config['embedding_dim']).to(device)
        loss_fn = (build_loss(config) if 'loss' in config else InfoNCE()).to(device)   # loss: hs = |cosine|
        
    elif model_type == "vqc":
        compiler = config['text']
        obmap = {'n': compiler['n'], 's': compiler['s'], 'p': compiler['p'], 'out': config['embedding_qubits']}
        ansatz = build_ansatz(compiler.get('ansatz', 'custom_v5'), obmap=obmap, layers=compiler['layers'])
        
        if config['vision']['method'] == 'amp':   # the CLIP vector amplitude-encoded (PCA to 2^embedding_qubits if < 512)
            image_model = FrozenCLIP(in_dim=config.get('image_in_dim', 512), classical=False, pca_dim=2 ** config['embedding_qubits'],
                                     adapter=config['vision'].get('adapter')).to(device)
        else:
            image_model = QuantumFeatureMap(k=config['embedding_qubits'], 
                                            layers=config['vision']['layers'], 
                                            batch_size=config['batch_size'], 
                                            out_dim=config['out_dim'],
                                            id_init=False, 
                                            discard=config['text'].get('discard', False),
                                            method=config['vision']['method']).to(device)

        text_model = VQCModel(out_q=config['embedding_qubits'], discard=config['text'].get('discard', False),
                              fuse=config['text'].get('fuse', 'auto'), fuse_mem_frac=config['text'].get('fuse_mem_frac', 0.25),
                              ckpt_mb=config['text'].get('ckpt_mb', 'auto'), ckpt_mem_frac=config['text'].get('ckpt_mem_frac', 0.35)).to(device)
        loss_fn = build_loss(config).to(device)   # sigmoid: learned scale/bias on the device
        
    elif model_type == "microclip":   # MicroCLIP baseline: shrunk CLIP text transformer on the CLIP image vector
        ansatz = TokenCompiler()
        if config['vision']['method'] != 'amp':
            raise ValueError("microclip uses the CLIP image vector itself: set vision.method: amp")
        image_model = FrozenCLIP(in_dim=config.get('image_in_dim', 512), pca_dim=config['embedding_dim']).to(device)
        t = config['text']
        text_model = MicroCLIPModel(out_dim=config['embedding_dim'], width=t.get('width', 32), layers=t.get('layers', 2),
                                    heads=t.get('heads', 2), ff_dim=t.get('ff_dim'), max_len=t.get('max_len', 32)).to(device)
        loss_fn = (build_loss(config) if 'loss' in config else InfoNCE()).to(device)

    elif model_type == "mlp":
        ansatz = MLPCompiler()
        if config['vision']['method'] == 'amp':
            image_model = FrozenCLIP(in_dim=config.get('image_in_dim', 512)).to(device)
        else:
            image_model = TTNImageModel(embedding_dim=config['embedding_dim']).to(device)
        text_model = MLPModel(hdim=config['text']['hidden_dim'], out_dim=config['embedding_dim']).to(device)
        loss_fn = InfoNCE()
        
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return ansatz, image_model, text_model, loss_fn


def load_experiment(config, device, checkpoint=None):
    # models, loss and data of a config with every symbol of train + val initialised, then the checkpoint's weights if given
    ansatz, image_model, text_model, loss_fn = build_experiment(config, device)
    data = DataEngine(config, ansatz, device)
    train, val = data.compile_text('train'), data.compile_text('val')
    data.text_init(text_model, pd.concat([train, val], ignore_index=True))
    data.image_init(image_model)
    # the split a checkpoint was trained on travels in its config; evaluating it on another split is an error
    record = data.split_record()
    if record is not None:
        saved = config['dataset'].get('split_record')
        if saved is not None and saved['id'] != record['id']:
            raise ValueError(f"data split {record['id']} differs from the one this config was trained on ({saved['id']})")
        config['dataset']['split_record'] = record
    state = CheckpointManager.load_model(checkpoint, image_model, text_model, device) if checkpoint else {}
    return SimpleNamespace(ansatz=ansatz, image_model=image_model, text_model=text_model, loss_fn=loss_fn,
                           data=data, train=train, val=val, state=state)

def build_optimizer(config, text_model, image_model, loss_fn=None):
    # VQC: Adam (circuit angles at qlr, classical image projector at clr), linear warm-up then cosine decay.
    # Classical models (tn, mlp): Adam on every parameter at lr, no schedule (as in notebooks/train_tn.ipynb)
    if config['model_type'] != 'vqc':
        params = list(text_model.parameters()) + list(image_model.parameters())
        params += list(loss_fn.parameters()) if loss_fn is not None else []   # learned loss scale/bias (sigmoid)
        return torch.optim.Adam(params, lr=config['lr'], weight_decay=config.get('weight_decay', 0.0)), None
    quantum_params = list(text_model.parameters()) + list(image_model.params)
    loss_params = list(loss_fn.parameters()) if loss_fn is not None else []   # learned loss scale/bias (sigmoid), at qlr
    classical_params = list(image_model.projector.parameters()) if config['vision']['method'] == 'mlp' else []
    if getattr(image_model, 'adapter', None) is not None:   # trainable image adapter (vision.adapter)
        classical_params += list(image_model.adapter.parameters())
    optimizer = torch.optim.Adam(
        [{'params': quantum_params, 'lr': config['qlr']},
         {'params': classical_params, 'lr': config['clr']},
         {'params': loss_params, 'lr': config['qlr']}],
        betas=(0.9, 0.999), eps=1e-08, weight_decay=config.get('weight_decay', 1e-4)
    )
    if config.get('lr_schedule') == 'plateau':
        # LREC-era recipe (notebooks of March 2026): no warm-up, halve the LR when val hard_neg_acc stalls for lr_patience
        # epochs (stepped by RunManager with the val metric); max_lr_cuts stops training after that many cuts
        return optimizer, ReduceLROnPlateau(optimizer, mode='max', factor=config.get('lr_factor', 0.5),
                                            patience=config.get('lr_patience', 5))
    warmup_epochs = config.get('warmup_epochs', 5)
    scheduler_warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=config['epochs'] - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs])
    return optimizer, scheduler
