"""CNN vs. spiking neural network (SNN) for recognising radio signals: training and evaluation.

Main run of the project: seed 42, T=4 timesteps. Written for a Kaggle notebook with a GPU and the
dataset "radioml2018" (GOLD_XYZ_OSC.0001_1024.hdf5) attached. It trains the CNN, copies its weights
into the SNN, trains the SNN, measures accuracy per noise level and estimates the energy.
"""
import subprocess, sys, os, torch
subprocess.check_call([sys.executable, '-m', 'pip',
                       'install', 'spikingjelly==0.0.0.0.14', 'fvcore', '-q'])
torch.backends.cudnn.benchmark = True
print(f'PyTorch : {torch.__version__}')
print(f'CUDA    : {torch.version.cuda}')
for i in range(torch.cuda.device_count()):
    print(f'  GPU{i} : {torch.cuda.get_device_name(i)}')
a = torch.ones(4, 4).cuda()
assert (a @ a).sum().item() == 64.0
print('GPU test : PASSED')

DATA_PATH = '/kaggle/input/datasets/pinxau1000/radioml2018/GOLD_XYZ_OSC.0001_1024.hdf5'
CNN_CKPT  = '/kaggle/working/cnn_best.pth'
assert os.path.exists(DATA_PATH)
print(f'Dataset  : FOUND ({os.path.getsize(DATA_PATH)/1e9:.1f} GB)')
print(f'CNN ckpt : {"EXISTS — will skip CNN training" if os.path.exists(CNN_CKPT) else "NOT FOUND — will train CNN"}')
print('CELL 1 DONE')


# ============================================================
# 2. Imports and settings
# ============================================================
import h5py, gc, time, copy, warnings
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from spikingjelly.activation_based import neuron, layer, functional, surrogate
from sklearn.metrics import accuracy_score
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
warnings.filterwarnings('ignore')

OUT             = '/kaggle/working'
CNN_CKPT        = f'{OUT}/cnn_best.pth'
SAMPLES_PER_SNR = 500
CNN_BATCH       = 256
SNN_BATCH       = 128
CNN_EPOCHS = 20
SNN_EPOCHS = 20
CNN_LR     = 2e-3
T               = 4            # timesteps of the SNN
NUM_CLASSES     = 24
SEED            = 42

torch.manual_seed(SEED); np.random.seed(SEED)
device  = torch.device('cuda')
N_GPUS  = torch.cuda.device_count()
print(f'GPUs={N_GPUS} | T={T} | SNN_EPOCHS={SNN_EPOCHS} | SNN_BS={SNN_BATCH}')

CLASSES = ['OOK','4ASK','8ASK','BPSK','QPSK','8PSK','16PSK','32PSK',
           '16APSK','32APSK','64APSK','128APSK','16QAM','32QAM','64QAM',
           '128QAM','256QAM','AM-SSB-WC','AM-SSB-SC','AM-DSB-WC',
           'AM-DSB-SC','FM','GMSK','OQPSK']
print('CELL 2 DONE')


# ============================================================
# 3. Load 500 signals per signal type and noise level
# ============================================================
print('Loading Y/Z...')
t0 = time.time()
with h5py.File(DATA_PATH, 'r') as f:
    print(f'  Shape: {f["X"].shape}')
    Y_all = f['Y'][:]; Z_all = f['Z'][:]
print(f'  Y/Z in {time.time()-t0:.1f}s')

labels_all = np.argmax(Y_all, axis=1)
snr_all    = Z_all.flatten()
snr_levels = np.unique(snr_all)
print(f'  SNR: {snr_levels.min():.0f} to {snr_levels.max():.0f} dB ({len(snr_levels)} levels)')

sel_idx, sel_labels, sel_snrs = [], [], []
for c in range(NUM_CLASSES):
    for snr in snr_levels:
        mask = (labels_all == c) & (snr_all == snr)
        idx = np.where(mask)[0]
        if len(idx) >= SAMPLES_PER_SNR:
            idx = idx[:SAMPLES_PER_SNR]
        sel_idx.extend(idx.tolist())
        sel_labels.extend(labels_all[idx].tolist())
        sel_snrs.extend(snr_all[idx].tolist())

sel_idx    = np.array(sel_idx)
sel_labels = np.array(sel_labels)
sel_snrs   = np.array(sel_snrs)
print(f'  Selected {len(sel_idx):,} samples')

print('Loading X...')
t0 = time.time()
sort_order = np.argsort(sel_idx); sorted_idx = sel_idx[sort_order]
with h5py.File(DATA_PATH, 'r') as f:
    X_raw = f['X'][sorted_idx].astype(np.float32)
restore = np.argsort(sort_order); X_raw = X_raw[restore]
print(f'  X loaded in {time.time()-t0:.1f}s | shape: {X_raw.shape}')
del Y_all, Z_all, labels_all, snr_all; gc.collect()
print('CELL 3 DONE')


# ============================================================
# 4. Split, normalise and augment the data
# - keeps z-score normalisation, NO [0,1] rescale
# - augmentation operates on signed I/Q (correct phase rotation)
# - augmentation now also adds gentle AWGN (helps low-SNR generalisation)
# ============================================================
perm  = np.random.permutation(len(X_raw))
X_sub = X_raw[perm].astype(np.float32)
Y_sub = sel_labels[perm]
Z_sub = sel_snrs[perm]
del X_raw; gc.collect()

X_sub = X_sub.transpose(0, 2, 1)            # (N, 2, 1024)
split = int(0.8 * len(X_sub))
X_train, Y_train, Z_train = X_sub[:split], Y_sub[:split], Z_sub[:split]
X_test,  Y_test,  Z_test  = X_sub[split:], Y_sub[split:], Z_sub[split:]

# Z-score per channel using TRAIN ONLY — keep signs!
mu  = X_train.mean(axis=(0, 2), keepdims=True)
sig = X_train.std (axis=(0, 2), keepdims=True) + 1e-8
X_train = (X_train - mu) / sig
X_test  = (X_test  - mu) / sig
# DO NOT clip-and-rescale to [0,1]. I/Q must stay signed.

print(f'Train: {X_train.shape} | range ≈ [{X_train.min():.2f}, {X_train.max():.2f}]')
print(f'Test:  {X_test.shape}')

class RadioDataset(Dataset):
    """I/Q dataset with correct phase-rotation augmentation."""
    def __init__(self, X, Y, augment=False, awgn_db=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.long)
        self.augment = augment
        self.awgn_db = awgn_db        # e.g. (10, 30) for random extra noise

    def __len__(self): return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].clone()         # (2, 1024), signed, ~zero-mean
        if self.augment:
            # 1) cyclic time-shift
            x = torch.roll(x, torch.randint(-64, 64, (1,)).item(), dims=-1)
            # 2) gain jitter
            x = x * (0.9 + 0.2 * torch.rand(1).item())
            # 3) phase rotation — ONLY valid because x is zero-mean / signed
            th = 2 * np.pi * torch.rand(1).item()
            I = x[0] * np.cos(th) - x[1] * np.sin(th)
            Q = x[0] * np.sin(th) + x[1] * np.cos(th)
            x = torch.stack([I, Q], 0)        # NO clamp — preserves all info
            # 4) optional extra AWGN to enrich low-SNR diversity
            if self.awgn_db is not None:
                snr_db = np.random.uniform(*self.awgn_db)
                sig_p  = x.pow(2).mean()
                noise_p = sig_p / (10 ** (snr_db / 10))
                x = x + torch.randn_like(x) * noise_p.sqrt()
        return x, self.Y[i]

cnn_train_loader = DataLoader(RadioDataset(X_train, Y_train, augment=True, awgn_db=(15, 30)),
                              batch_size=CNN_BATCH, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
cnn_test_loader  = DataLoader(RadioDataset(X_test,  Y_test,  augment=False),
                              batch_size=CNN_BATCH, shuffle=False,
                              num_workers=4, pin_memory=True)
snn_train_loader = DataLoader(RadioDataset(X_train, Y_train, augment=True, awgn_db=(15, 30)),
                              batch_size=SNN_BATCH, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
snn_test_loader  = DataLoader(RadioDataset(X_test,  Y_test,  augment=False),
                              batch_size=SNN_BATCH, shuffle=False,
                              num_workers=2, pin_memory=True)
print('DataLoaders ready')
print('CELL 4 DONE')


# ============================================================
# 5. CNN
# ============================================================
class SE1d(nn.Module):
    """Squeeze-Excite (SE) — simpler than CBAM and fully transferable to SNN."""
    def __init__(self, ch, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(ch, max(ch // r, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(ch // r, 4), ch),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1)

class ResBlock1d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm1d(ch), nn.ReLU(inplace=True),
            nn.Dropout(0.05),
            nn.Conv1d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm1d(ch),
        )
        self.se  = SE1d(ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.se(self.net(x)) + x)

class CNN_AMC(nn.Module):
    def __init__(self, nc=NUM_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, 7, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.MaxPool1d(2)
        )
        self.stage1 = nn.Sequential(
            ResBlock1d(64), ResBlock1d(64),
            nn.Conv1d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True))
        self.stage2 = nn.Sequential(
            ResBlock1d(128), ResBlock1d(128),
            nn.Conv1d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True))
        self.stage3 = nn.Sequential(
            ResBlock1d(256),
            nn.Conv1d(256, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Linear(256 * 4, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, nc))
    def forward(self, x):
        x = self.stem(x); x = self.stage1(x)
        x = self.stage2(x); x = self.stage3(x)
        return self.head(x)

cnn = CNN_AMC().to(device)
n_cnn_params = sum(p.numel() for p in cnn.parameters())
print(f'CNN: {n_cnn_params:,} params')
print('CELL 5 DONE')


# ============================================================
# 6. Train the CNN (warm-up, then cosine schedule)
# ============================================================
if os.path.exists(CNN_CKPT):
    print(f'Loading CNN from checkpoint: {CNN_CKPT}')
    cnn.load_state_dict(torch.load(CNN_CKPT, map_location=device))
    cnn_snr_v = np.load(f'{OUT}/cnn_snr_v.npy')
    cnn_snr_a = np.load(f'{OUT}/cnn_snr_a.npy')
    cnn.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in cnn_test_loader:
            out = cnn(xb.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            trues.extend(yb.numpy())
    preds, trues = np.array(preds), np.array(trues)
    cnn_overall = accuracy_score(trues, preds) * 100
    cnn_hi = float(np.mean(cnn_snr_a[cnn_snr_v >= 10]))
    print(f'CNN loaded | Overall: {cnn_overall:.2f}% | High SNR: {cnn_hi:.1f}%')
else:
    print('Training CNN from scratch...')
    opt    = torch.optim.AdamW(cnn.parameters(), lr=CNN_LR, weight_decay=5e-5)
    crit   = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler()
    def lr_fn(ep):
        w = 4
        if ep < w: return (ep + 1) / w
        p = (ep - w) / max(1, CNN_EPOCHS - w)
        return 0.5 * (1 + np.cos(np.pi * p))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    cnn_hist = {'loss': [], 'acc': []}
    best_acc, best_w = 0.0, None
    for ep in range(CNN_EPOCHS):
        cnn.train()
        t0 = time.time()
        ls, ok, tot = 0.0, 0, 0
        for xb, yb in cnn_train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                out  = cnn(xb)
                loss = crit(out, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(cnn.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            ls += loss.item() * len(xb); ok += (out.argmax(1) == yb).sum().item(); tot += len(xb)
        sch.step()
        acc = ok / tot * 100
        cnn_hist['loss'].append(ls / tot); cnn_hist['acc'].append(acc)
        if acc > best_acc:
            best_acc = acc; best_w = copy.deepcopy(cnn.state_dict())
        print(f'  Ep {ep+1:3d}/{CNN_EPOCHS} | Loss:{ls/tot:.4f} | Acc:{acc:.1f}% | {time.time()-t0:.0f}s')

    cnn.load_state_dict(best_w)
    torch.save(cnn.state_dict(), CNN_CKPT)

    # SNR-stratified evaluation
    cnn.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in cnn_test_loader:
            out = cnn(xb.to(device))
            preds.extend(out.argmax(1).cpu().numpy())
            trues.extend(yb.numpy())
    preds, trues = np.array(preds), np.array(trues)
    cnn_overall = accuracy_score(trues, preds) * 100
    snr_v_list, snr_a_list = [], []
    for snr in np.unique(Z_test):
        m = (Z_test == snr)
        a = accuracy_score(trues[m], preds[m]) * 100
        snr_v_list.append(int(snr)); snr_a_list.append(a)
        print(f'  SNR {snr:+5.0f} dB : {a:.1f}%')
    cnn_snr_v = np.array(snr_v_list); cnn_snr_a = np.array(snr_a_list)
    cnn_hi = float(np.mean(cnn_snr_a[cnn_snr_v >= 10]))
    print(f'CNN Overall: {cnn_overall:.2f}% | High SNR: {cnn_hi:.1f}%')
    np.save(f'{OUT}/cnn_snr_v.npy', cnn_snr_v)
    np.save(f'{OUT}/cnn_snr_a.npy', cnn_snr_a)
    np.save(f'{OUT}/cnn_hist_acc.npy',  np.array(cnn_hist['acc']))
    np.save(f'{OUT}/cnn_hist_loss.npy', np.array(cnn_hist['loss']))
print('CELL 6 DONE')


import os
print('\n' + '='*60)
print('  CNN DONE — files in /kaggle/working/:')
for f in sorted(os.listdir('/kaggle/working')):
    if not f.startswith('.'):
        sz = os.path.getsize(f'/kaggle/working/{f}') / 1e6
        print(f'    {f:<35} {sz:7.2f} MB')
print('='*60)
print('  >>> CLICK "SAVE VERSION → QUICK SAVE" NOW <<<')
print('='*60 + '\n')


# ============================================================
# 7. SNN with the same structure as the CNN
# Main design choices:
#   1) First conv stays "analog" (real-valued), feeds first LIF — direct coding done right
#   2) ResBlock now mirrors CNN exactly (Conv-BN-act-Conv-BN-SE + residual)
#      so weight transfer covers conv/BN/SE — NOT just conv/BN
#   3) ParametricLIFNode (learnable tau) — converges much faster
#   4) Uses ATan surrogate w/ alpha=2 (sharper, fewer wasted gradients)
# ============================================================
class SNN_SE1d(nn.Module):
    """SE block in SNN: same Linear weights as CNN's SE1d → direct transfer."""
    def __init__(self, ch, r=8):
        super().__init__()
        # NB: layer.* versions of pooling/linear handle the (T,B,C,L) tensor
        self.pool = layer.AdaptiveAvgPool1d(1)
        self.fl   = layer.Flatten()
        self.fc1  = layer.Linear(ch, max(ch // r, 4))
        self.fc2  = layer.Linear(max(ch // r, 4), ch)
    def forward(self, x):
        s = self.pool(x); s = self.fl(s)
        s = F.relu(self.fc1(s)); s = torch.sigmoid(self.fc2(s))
        # broadcast (T,B,C) → (T,B,C,1)
        return x * s.unsqueeze(-1)

def plif():
    return neuron.ParametricLIFNode(init_tau=2.0,
                                    surrogate_function=surrogate.ATan(alpha=2.0),
                                    detach_reset=True)

class SNN_ResBlock(nn.Module):
    """Mirrors CNN's ResBlock1d structurally so all conv/BN/SE weights transfer."""
    def __init__(self, ch):
        super().__init__()
        self.conv1 = layer.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.bn1   = layer.BatchNorm1d(ch)
        self.act1  = plif()
        self.conv2 = layer.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.bn2   = layer.BatchNorm1d(ch)
        self.se    = SNN_SE1d(ch)
        self.act_out = plif()
    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act_out(out + x)

class SNN_AMC(nn.Module):
    def __init__(self, T=T, nc=NUM_CLASSES):
        super().__init__()
        self.T = T
        # ── Stem (mirror CNN exactly) ──
        self.stem = nn.Sequential(
            layer.Conv1d(2, 64, 7, padding=3, bias=False),
            layer.BatchNorm1d(64),  plif(),
            layer.Conv1d(64, 64, 3, padding=1, bias=False),
            layer.BatchNorm1d(64),  plif(),
            layer.MaxPool1d(2),
        )
        self.stage1 = nn.Sequential(
            SNN_ResBlock(64), SNN_ResBlock(64),
            layer.Conv1d(64, 128, 3, stride=2, padding=1, bias=False),
            layer.BatchNorm1d(128), plif())
        self.stage2 = nn.Sequential(
            SNN_ResBlock(128), SNN_ResBlock(128),
            layer.Conv1d(128, 256, 3, stride=2, padding=1, bias=False),
            layer.BatchNorm1d(256), plif())
        self.stage3 = nn.Sequential(
            SNN_ResBlock(256),
            layer.Conv1d(256, 256, 3, stride=2, padding=1, bias=False),
            layer.BatchNorm1d(256), plif())
        self.head = nn.Sequential(
            layer.AdaptiveAvgPool1d(4), layer.Flatten(),
            layer.Linear(256 * 4, 256), plif(),
            layer.Dropout(0.2), layer.Linear(256, nc))
        functional.set_step_mode(self, step_mode='m')

    def forward(self, x):
        functional.reset_net(self)
        # Direct coding: replicate signed input across T steps;
        # the first analog Conv1d converts it to per-timestep activations,
        # subsequent LIFs do the spike encoding.
        x = x.unsqueeze(0).repeat(self.T, 1, 1, 1)
        x = self.stem(x)
        x = self.stage1(x); x = self.stage2(x); x = self.stage3(x)
        x = self.head(x)
        return x.mean(0)

snn = SNN_AMC(T=T).to(device)
n_snn_params = sum(p.numel() for p in snn.parameters())
print(f'SNN : {n_snn_params:,} params | T={T}')
print(f'CNN : {n_cnn_params:,} params')
print(f'Param ratio : {n_snn_params/n_cnn_params:.2f}x')
with torch.no_grad():
    dummy = torch.zeros(4, 2, 1024).to(device)
    out   = snn(dummy)
    print(f'Forward pass : input {dummy.shape} → output {out.shape} ✓')
print('CELL 7 DONE')


# ============================================================
# 8. Copy the CNN weights into the SNN and train it
# Verifies actual transfer count, no AMP for stability,
# higher LR for new (PLIF) params, lower LR for transferred conv/BN/SE.
# ============================================================
snn_train_loader = DataLoader(RadioDataset(X_train, Y_train, augment=True, awgn_db=(15, 30)),
                              batch_size=SNN_BATCH, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
snn_test_loader  = DataLoader(RadioDataset(X_test,  Y_test,  augment=False),
                              batch_size=SNN_BATCH, shuffle=False,
                              num_workers=2, pin_memory=True)

snn = SNN_AMC(T=T).to(device)

# ---- Use both T4s ----
#if N_GPUS > 1:
#    print(f'Wrapping SNN in DataParallel across {N_GPUS} GPUs')
#    snn = nn.DataParallel(snn)

# When you access submodules later (for state_dict transfer), use:
#   snn.module.state_dict()  instead of  snn.state_dict()

# ---------- Build name-aware mapping CNN ↔ SNN ----------
cnn_base = CNN_AMC().to(device)
cnn_base.load_state_dict(torch.load(CNN_CKPT, map_location=device))
cnn_base.eval()
cnn_sd = cnn_base.state_dict()
target = snn.module if isinstance(snn, nn.DataParallel) else snn
snn_sd = target.state_dict()

# explicit pairs that need renaming (CNN .net.0 → SNN .conv1, etc.)
def map_resblock(prefix_cnn, prefix_snn, mapping):
    pairs = [
        ('net.0.weight',  'conv1.weight'),
        ('net.1.weight',  'bn1.weight'),
        ('net.1.bias',    'bn1.bias'),
        ('net.1.running_mean','bn1.running_mean'),
        ('net.1.running_var', 'bn1.running_var'),
        ('net.4.weight',  'conv2.weight'),
        ('net.5.weight',  'bn2.weight'),
        ('net.5.bias',    'bn2.bias'),
        ('net.5.running_mean','bn2.running_mean'),
        ('net.5.running_var', 'bn2.running_var'),
        ('se.fc.2.weight','se.fc1.weight'),
        ('se.fc.2.bias',  'se.fc1.bias'),
        ('se.fc.4.weight','se.fc2.weight'),
        ('se.fc.4.bias',  'se.fc2.bias'),
    ]
    for cnn_k, snn_k in pairs:
        mapping[f'{prefix_snn}.{snn_k}'] = f'{prefix_cnn}.{cnn_k}'

mapping = {}                                  # snn_key  →  cnn_key
# Stem: identical Sequential layout, same indices
for k in ['stem.0.weight','stem.1.weight','stem.1.bias',
          'stem.1.running_mean','stem.1.running_var',
          'stem.3.weight','stem.4.weight','stem.4.bias',
          'stem.4.running_mean','stem.4.running_var']:
    mapping[k] = k
# Stages — ResBlocks are at indices 0,1 in stage1/2 and index 0 in stage3
map_resblock('stage1.0', 'stage1.0', mapping)
map_resblock('stage1.1', 'stage1.1', mapping)
map_resblock('stage2.0', 'stage2.0', mapping)
map_resblock('stage2.1', 'stage2.1', mapping)
map_resblock('stage3.0', 'stage3.0', mapping)
# down-conv + BN at end of each stage (same indices)
for stg, ds_idx in [('stage1',2), ('stage2',2), ('stage3',1)]:
    for k_suffix in ['weight','bias','running_mean','running_var']:
        mapping[f'{stg}.{ds_idx+1}.{k_suffix}'] = f'{stg}.{ds_idx+1}.{k_suffix}'
    mapping[f'{stg}.{ds_idx}.weight'] = f'{stg}.{ds_idx}.weight'
# Head: indices align (Pool, Flatten, Linear, [PLIF replaces ReLU], Dropout, Linear)
mapping['head.2.weight'] = 'head.2.weight'
mapping['head.2.bias']   = 'head.2.bias'
mapping['head.5.weight'] = 'head.5.weight'
mapping['head.5.bias']   = 'head.5.bias'

matched, total_w = 0, 0
for snn_k, cnn_k in mapping.items():
    if cnn_k in cnn_sd and snn_k in snn_sd and cnn_sd[cnn_k].shape == snn_sd[snn_k].shape:
        snn_sd[snn_k] = cnn_sd[cnn_k].clone()
        matched += 1
        total_w += cnn_sd[cnn_k].numel()
target = snn.module if isinstance(snn, nn.DataParallel) else snn
target.load_state_dict(snn_sd, strict=False)
print(f'Transferred {matched}/{len(mapping)} tensors ({total_w/1e6:.2f}M weights)')

del cnn_base; gc.collect(); torch.cuda.empty_cache()
for i in range(N_GPUS):
    free = torch.cuda.mem_get_info(i)[0] / 1e9
    print(f'  GPU{i}: {free:.1f} GB free')

# ---------- Two-LR optimiser: low LR for transferred, high for new (PLIF) ----------
new_param_names = [n for n, _ in snn.named_parameters() if 'tau' in n.lower() or 'w' in n.lower() and False]
# In SpikingJelly, ParametricLIFNode parameter is "w" (sigmoid(w) = 1/tau)
new_params, old_params = [], []
for n, p in snn.named_parameters():
    if n.endswith('.w'):                  # PLIF learnable parameter
        new_params.append(p)
    else:
        old_params.append(p)
print(f'PLIF params: {len(new_params)}  | other params: {len(old_params)}')

opt = torch.optim.AdamW([
    {'params': old_params, 'lr': 5e-4},
    {'params': new_params, 'lr': 5e-3},
], weight_decay=5e-5)

def lr_fn(ep):
    w = 3
    if ep < w: return (ep + 1) / w
    p = (ep - w) / max(1, SNN_EPOCHS - w)
    return 0.5 * (1 + np.cos(np.pi * p))
sch  = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
crit = nn.CrossEntropyLoss(label_smoothing=0.05)

snn_hist = {'loss': [], 'acc': []}
best_acc, best_w = 0.0, None
print('=' * 60)
print(f'  SNN TRAINING | T={T} | epochs={SNN_EPOCHS} | batch={SNN_BATCH}')
print('=' * 60)

# *** No AMP for SNN — float32 is more stable and often FASTER overall here ***
for ep in range(SNN_EPOCHS):
    snn.train()
    t0 = time.time()
    ls, ok, tot = 0.0, 0, 0
    for xb, yb in snn_train_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        out  = snn(xb)
        loss = crit(out, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(snn.parameters(), 1.0)
        opt.step()
        ls += loss.item() * len(xb); ok += (out.argmax(1) == yb).sum().item(); tot += len(xb)
    sch.step()
    acc = ok / tot * 100
    snn_hist['loss'].append(ls / tot); snn_hist['acc'].append(acc)
    if acc > best_acc:
        best_acc = acc; best_w = copy.deepcopy(snn.state_dict())
    print(f'  Ep {ep+1:3d}/{SNN_EPOCHS} | Loss:{ls/tot:.4f} | Acc:{acc:.1f}% | {time.time()-t0:.0f}s')
    if (ep + 1) % 5 == 0:
        torch.save(best_w, f'{OUT}/snn_ckpt_ep{ep+1}.pth')

snn.load_state_dict(best_w)
torch.save((snn.module if isinstance(snn, nn.DataParallel) else snn).state_dict(),
           f'{OUT}/snn_best.pth')
print(f'\nBest SNN train acc: {best_acc:.1f}%')

# ---------- Evaluation ----------
snn.eval()
preds, trues = [], []
with torch.no_grad():
    for xb, yb in snn_test_loader:
        out = snn(xb.to(device))
        preds.extend(out.argmax(1).cpu().numpy())
        trues.extend(yb.numpy())
preds, trues = np.array(preds), np.array(trues)
snn_overall = accuracy_score(trues, preds) * 100
print(f'\nSNN Overall: {snn_overall:.2f}%')

snr_v_list, snr_a_list = [], []
for snr in np.unique(Z_test):
    m = (Z_test == snr)
    a = accuracy_score(trues[m], preds[m]) * 100
    snr_v_list.append(int(snr)); snr_a_list.append(a)
    print(f'  SNR {snr:+5.0f} dB : {a:.1f}%')
snn_snr_v = np.array(snr_v_list); snn_snr_a = np.array(snr_a_list)
snn_hi = float(np.mean(snn_snr_a[snn_snr_v >= 10]))
print(f'  High SNR avg: {snn_hi:.1f}%')

np.save(f'{OUT}/snn_snr_v.npy', snn_snr_v)
np.save(f'{OUT}/snn_snr_a.npy', snn_snr_a)
np.save(f'{OUT}/snn_hist_acc.npy',  np.array(snn_hist['acc']))
np.save(f'{OUT}/snn_hist_loss.npy', np.array(snn_hist['loss']))
print('CELL 8 DONE')


# ============================================================
# Evaluate both models again and save the summary files
# (uses the models that are already in memory)
# ============================================================
import os, numpy as np, torch
from sklearn.metrics import accuracy_score

OUT = '/kaggle/working'

# --- Param counts ---
n_cnn_params = sum(p.numel() for p in cnn.parameters())
n_snn_params = sum(p.numel() for p in snn.parameters())
np.save(f'{OUT}/n_cnn_params.npy', np.array(n_cnn_params))
np.save(f'{OUT}/n_snn_params.npy', np.array(n_snn_params))
print(f'Saved param counts: CNN={n_cnn_params:,}, SNN={n_snn_params:,}')

# --- Recompute CNN overall accuracy ---
print('Re-evaluating CNN on test set...')
cnn.eval(); preds, trues = [], []
with torch.no_grad():
    for xb, yb in cnn_test_loader:
        out = cnn(xb.to(device))
        preds.extend(out.argmax(1).cpu().numpy()); trues.extend(yb.numpy())
cnn_overall = accuracy_score(np.array(trues), np.array(preds)) * 100
np.save(f'{OUT}/cnn_overall.npy', np.array(cnn_overall))
print(f'  CNN overall: {cnn_overall:.2f}%')

# --- Recompute SNN overall accuracy ---
print('Re-evaluating SNN on test set (~5 min on T4)...')
snn.eval(); preds, trues = [], []
with torch.no_grad():
    for xb, yb in snn_test_loader:
        out = snn(xb.to(device))
        preds.extend(out.argmax(1).cpu().numpy()); trues.extend(yb.numpy())
snn_overall = accuracy_score(np.array(trues), np.array(preds)) * 100
np.save(f'{OUT}/snn_overall.npy', np.array(snn_overall))
print(f'  SNN overall: {snn_overall:.2f}%')

# --- Also save Z_test for completeness (not needed for the energy estimate,
#     but the next experiments will) ---
np.save(f'{OUT}/Z_test.npy', Z_test)
print(f'\nAll missing files generated. Now run Cell 9.')


# ============================================================
# 9. Energy estimate
# ============================================================
from fvcore.nn import FlopCountAnalysis
 
# --- Load everything from saved files (works even after kernel restart) ---
cnn_overall  = float(np.load(f'{OUT}/cnn_overall.npy'))
snn_overall  = float(np.load(f'{OUT}/snn_overall.npy'))
cnn_snr_v    = np.load(f'{OUT}/cnn_snr_v.npy')
cnn_snr_a    = np.load(f'{OUT}/cnn_snr_a.npy')
snn_snr_v    = np.load(f'{OUT}/snn_snr_v.npy')
snn_snr_a    = np.load(f'{OUT}/snn_snr_a.npy')
n_cnn_params = int(np.load(f'{OUT}/n_cnn_params.npy'))
n_snn_params = int(np.load(f'{OUT}/n_snn_params.npy'))
cnn_hi       = float(np.mean(cnn_snr_a[cnn_snr_v >= 10]))
snn_hi       = float(np.mean(snn_snr_a[snn_snr_v >= 10]))
print(f'Loaded: CNN {cnn_overall:.2f}% / {cnn_hi:.1f}%  |  SNN {snn_overall:.2f}% / {snn_hi:.1f}%')
 
# --- 1) CNN MACs via fvcore ---
cnn.eval()
flops_cnn = FlopCountAnalysis(cnn, torch.randn(1, 2, 1024).to(device))
flops_cnn.unsupported_ops_warnings(False)
cnn_macs = flops_cnn.total()
print(f'CNN MACs / inference : {cnn_macs/1e6:.2f} M')
 
# --- 2) Per-layer SNN firing rates ---
per_layer_rates = {}
hooks = []
def mk_hook(name):
    def _h(mod, inp, out):
        per_layer_rates.setdefault(name, []).append(out.detach().float().mean().item())
    return _h
for name, mod in snn.named_modules():
    if isinstance(mod, (neuron.LIFNode, neuron.ParametricLIFNode)):
        hooks.append(mod.register_forward_hook(mk_hook(name)))
 
snn.eval()
with torch.no_grad():
    nb = 0
    for xb, _ in snn_test_loader:
        snn(xb.to(device)); nb += 1
        if nb >= 30: break
for h in hooks: h.remove()
 
avg_rates = {k: float(np.mean(v)) for k, v in per_layer_rates.items()}
avg_rate  = float(np.mean(list(avg_rates.values())))
print(f'Per-layer LIF firing rates: '
      f'min={min(avg_rates.values()):.3f} '
      f'mean={avg_rate:.3f} '
      f'max={max(avg_rates.values()):.3f}')
 
# --- 3) Energy calculation (Horowitz 2014, 45 nm CMOS) ---
# Architecture is identical between CNN and SNN, so per-step MACs are the same.
E_MAC = 4.6e-3      # nJ per MAC (32-bit float)
E_AC  = 0.9e-3      # nJ per AC  (32-bit add)
snn_macs_per_step = cnn_macs
 
cnn_nJ   = cnn_macs * E_MAC
snn_nJ   = snn_macs_per_step * T * avg_rate * E_AC
ratio    = cnn_nJ / max(snn_nJ, 1e-9)
sparsity = (1 - avg_rate) * 100
 
np.save(f'{OUT}/energy_metrics.npy',
        np.array([cnn_nJ, snn_nJ, ratio, sparsity, cnn_overall, snn_overall, avg_rate, T]))
 
print('\n' + '=' * 62)
print(f'  {"FINAL RESULTS — SNN vs CNN for AMC (6G)":^58}')
print('=' * 62)
print(f'  {"Metric":<30} {"CNN":>14} {"SNN":>14}')
print(f'  {"-"*58}')
print(f'  {"Overall Accuracy":<30} {cnn_overall:>13.2f}% {snn_overall:>13.2f}%')
print(f'  {"High SNR (>=10dB)":<30} {cnn_hi:>13.1f}% {snn_hi:>13.1f}%')
print(f'  {"Accuracy gap (pp)":<30} {abs(cnn_overall-snn_overall):>27.2f}')
print(f'  {"Parameters":<30} {n_cnn_params:>14,} {n_snn_params:>14,}')
print(f'  {"MACs / inference":<30} {cnn_macs/1e6:>13.2f}M {cnn_macs/1e6:>13.2f}M')
print(f'  {"Timesteps T":<30} {"-":>14} {T:>14}')
print(f'  {"Avg firing rate":<30} {"-":>14} {avg_rate:>13.4f}')
print(f'  {"Spike sparsity":<30} {"-":>14} {sparsity:>13.1f}%')
print(f'  {"Energy / inference (nJ)":<30} {cnn_nJ:>14.2f} {snn_nJ:>14.2f}')
print(f'  {"Energy reduction":<30} {"-":>14} {ratio:>13.1f}x')
print('=' * 62)
print(f'  Energy model: Horowitz (ISSCC 2014), 45nm CMOS')
print(f'  E_MAC={E_MAC*1000:.2f} pJ | E_AC={E_AC*1000:.2f} pJ')
print('CELL 9 DONE')


# ============================================================
# 10. Figure
# ============================================================
fig = plt.figure(figsize=(24, 6)); fig.patch.set_facecolor('#0D1117')
gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.42)
C_CNN, C_SNN, C_RED, C_GOLD = '#4A90E2', '#50C878', '#E05252', '#F5A623'
CARD, GC, TEXT, LIGHT = '#161B22', '#30363D', '#C9D1D9', '#8B949E'
def sax(ax, title):
    ax.set_facecolor(CARD); ax.set_title(title, color=TEXT, fontsize=10, fontweight='bold', pad=10)
    ax.tick_params(colors=LIGHT, labelsize=8.5)
    ax.xaxis.label.set_color(LIGHT); ax.yaxis.label.set_color(LIGHT)
    for sp in ax.spines.values(): sp.set_color(GC)
    ax.grid(color=GC, alpha=0.5, linewidth=0.6)
 
cnn_acc = np.load(f'{OUT}/cnn_hist_acc.npy').tolist()
snn_acc = np.load(f'{OUT}/snn_hist_acc.npy').tolist()
 
ax0 = fig.add_subplot(gs[0]); sax(ax0, '(a) Training Accuracy')
ax0.plot(range(1, len(cnn_acc)+1), cnn_acc, color=C_CNN, lw=2, label=f'CNN (best {max(cnn_acc):.1f}%)')
ax0.plot(range(1, len(snn_acc)+1), snn_acc, color=C_SNN, lw=2, label=f'SNN (best {max(snn_acc):.1f}%)')
ax0.set(xlabel='Epoch', ylabel='Accuracy (%)', ylim=(0, 100))
ax0.legend(fontsize=8, facecolor=CARD, labelcolor=TEXT, framealpha=0.85)
 
ax1 = fig.add_subplot(gs[1]); sax(ax1, '(b) Accuracy vs SNR (dB)')
ax1.plot(snn_snr_v, snn_snr_a, color=C_SNN, lw=2.5, marker='o', ms=4, label=f'SNN ({snn_overall:.1f}%)')
ax1.plot(cnn_snr_v, cnn_snr_a, color=C_CNN, lw=2.5, marker='s', ms=4, label=f'CNN ({cnn_overall:.1f}%)')
ax1.axvline(0, color=GC, ls='--', lw=1.2, alpha=0.7)
ax1.axhline(70, color=C_GOLD, ls=':', lw=1, alpha=0.7, label='70% target')
ax1.set(xlabel='SNR (dB)', ylabel='Accuracy (%)', ylim=(0, 105))
ax1.legend(fontsize=8, facecolor=CARD, labelcolor=TEXT, framealpha=0.85)
 
ax2 = fig.add_subplot(gs[2]); sax(ax2, f'(c) Energy/Inference [{ratio:.0f}x reduction]')
bars = ax2.bar([f'CNN\n(ReLU/MACs)', f'SNN\n(LIF/ACs T={T})'],
               [cnn_nJ, snn_nJ], color=[C_RED, C_SNN], edgecolor=GC, linewidth=0.8, width=0.5)
ax2.set_yscale('log'); ax2.set_ylabel('Energy (nJ) — log scale')
for bar, val, lbl in zip(bars, [cnn_nJ, snn_nJ], [f'{cnn_nJ:.0f} nJ', f'{snn_nJ:.1f} nJ']):
    ax2.text(bar.get_x() + bar.get_width()/2, val * 3.5, lbl,
             ha='center', fontsize=9, fontweight='bold', color=TEXT)
 
ax3 = fig.add_subplot(gs[3]); sax(ax3, '(d) Key Efficiency Metrics')
mnames = ['Spike\nSparsity (%)', 'Energy\nReduction (x)', 'Accuracy\nGap (pp)']
vals = [sparsity, min(ratio, 999), abs(cnn_overall - snn_overall)]
bh = ax3.barh(mnames, vals, color=[C_SNN, C_GOLD, C_RED], edgecolor=GC, linewidth=0.8, height=0.5)
for i, (bar, val) in enumerate(zip(bh, vals)):
    lbl = f'{val:.0f}x' if i == 1 else f'{val:.1f}'
    ax3.text(bar.get_width() + max(vals)*0.02, bar.get_y() + bar.get_height()/2,
             lbl, va='center', color=TEXT, fontsize=9, fontweight='bold')
ax3.set_xlabel('Value'); ax3.set_xlim(0, max(vals)*1.3)
 
fig.suptitle('SNN vs CNN — Automatic Modulation Classification  |  '
             'RadioML 2018.01A  |  24 Classes  |  SNR: -20 to +30 dB',
             color=TEXT, fontsize=11, fontweight='bold', y=1.02)
plt.savefig(f'{OUT}/final_results.png', dpi=200,
            bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print('Figure saved to /kaggle/working/final_results.png')
 
print('\nAll output files:')
for fn in sorted(os.listdir(OUT)):
    if not fn.startswith('.'):
        sz = os.path.getsize(f'{OUT}/{fn}')
        print(f'  {fn:<45} {sz/1e6:7.2f} MB')
print('\nALL DONE — remember to Save Version → Quick Save')


import shutil
shutil.make_archive('/kaggle/working/all_results', 'zip', '/kaggle/working')
print('Created all_results.zip — download from the file panel')
