"""
Loop de treinamento — Detecção de Incêndios com FCN e U-Net.

Uso:
  python src/train.py --model unet --base-filters 32 --seed 42
  python src/train.py --model fcn  --base-filters 32 --seed 42

Saída:
  checkpoints/<model>_f<filters>_s<seed>_best.pt  — melhor checkpoint (val loss)
  logs/<model>_f<filters>_s<seed>.csv             — histórico por época
"""

import os
import sys
import time
import logging
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

# Paths
BASE_DIR   = Path(__file__).resolve().parent.parent
SPLITS_DIR = BASE_DIR / 'splits'
CKPT_DIR   = BASE_DIR / 'checkpoints'
LOGS_DIR   = BASE_DIR / 'logs'
CKPT_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
from src.data.dataset  import FireDataset
from src.models.fcn    import FCN
from src.models.unet   import UNet
from src.models.losses import BCEDiceLoss


# ── Logging ──────────────────────────────────────────────────────────────────

def setup_logging(log_file: Path):
    fmt = '[%(asctime)s] %(message)s'
    # Remove handlers existentes para evitar duplicação
    root = logging.getLogger()
    root.handlers.clear()
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt='%H:%M:%S',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),
        ],
    )
    return logging.getLogger(__name__)


# ── Reprodutibilidade ─────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── Métricas ─────────────────────────────────────────────────────────────────

def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    """Calcula F1, IoU e Acurácia a partir de logits e máscaras binárias."""
    preds = (torch.sigmoid(logits) >= threshold).float()
    preds   = preds.view(-1)
    targets = targets.view(-1)

    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    tn = ((1 - preds) * (1 - targets)).sum().item()

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    iou       = tp / (tp + fp + fn + 1e-8)
    accuracy  = (tp + tn) / (tp + fp + fn + tn + 1e-8)

    return {'f1': f1, 'iou': iou, 'accuracy': accuracy,
            'precision': precision, 'recall': recall}


# ── Epoch ─────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train: bool, epoch: int, total_epochs: int):
    model.train() if train else model.eval()

    total_loss = 0.0
    all_logits, all_targets = [], []
    t0 = time.time()

    phase = "Treino" if train else "  Val "
    bar = tqdm(
        loader,
        desc=f"  Época {epoch:>3}/{total_epochs} [{phase}]",
        unit="batch",
        leave=False,
        dynamic_ncols=True,
    )

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, masks in bar:
            imgs  = imgs.to(device)
            masks = masks.to(device)

            logits = model(imgs)
            loss   = criterion(logits, masks)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            all_logits.append(logits.detach().cpu())
            all_targets.append(masks.detach().cpu())

            bar.set_postfix(loss=f"{loss.item():.4f}")

    bar.close()
    all_logits  = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    avg_loss    = total_loss / len(loader.dataset)
    metrics     = compute_metrics(all_logits, all_targets)
    elapsed     = time.time() - t0

    return avg_loss, metrics, elapsed


# ── Treinamento ───────────────────────────────────────────────────────────────

def train(args):
    set_seed(args.seed)

    # Logging
    run_name = f"{args.model}_f{args.base_filters}_s{args.seed}"
    log_file = LOGS_DIR / f"{run_name}.log"
    log      = setup_logging(log_file)

    log.info("=" * 60)
    log.info(f"Modelo      : {args.model.upper()}  |  base_filters={args.base_filters}")
    log.info(f"Seed        : {args.seed}")
    log.info(f"Epochs      : {args.epochs}  |  batch_size={args.batch_size}")
    log.info(f"LR          : {args.lr}  |  early_stopping={args.patience} épocas")
    log.info(f"Dispositivo : {args.device}")
    log.info("=" * 60)

    # Device
    if args.device == 'directml':
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device(args.device)
    log.info(f"Usando: {device}")

    # Datasets
    stats_path = SPLITS_DIR / 'train_stats.json'
    train_ds = FireDataset(SPLITS_DIR / 'train.csv', stats_path, augment=True)
    val_ds   = FireDataset(SPLITS_DIR / 'val.csv',   stats_path, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)

    log.info(f"Treino : {len(train_ds)} patches  |  {len(train_loader)} batches")
    log.info(f"Val    : {len(val_ds)} patches  |  {len(val_loader)} batches")

    # Modelo
    ModelClass = UNet if args.model == 'unet' else FCN
    model      = ModelClass(in_channels=10, base_filters=args.base_filters).to(device)
    n_params   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Parâmetros treináveis: {n_params:,}")
    log.info("")

    # Otimizador e loss
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    criterion = BCEDiceLoss(alpha=0.5)

    # Histórico
    history = []
    best_val_loss  = float('inf')
    patience_count = 0
    ckpt_path      = CKPT_DIR / f"{run_name}_best.pt"

    t_train_start = time.time()
    log.info(f"{'Época':>5}  {'Train Loss':>10}  {'Val Loss':>10}  {'F1':>7}  {'IoU':>7}  {'Acc':>7}  {'LR':>8}  {'Tempo':>8}  Status")
    log.info("-" * 95)

    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()

        train_loss, train_m, t_train = run_epoch(model, train_loader, criterion, optimizer, device, train=True,  epoch=epoch, total_epochs=args.epochs)
        val_loss,   val_m,   t_val   = run_epoch(model, val_loader,   criterion, None,      device, train=False, epoch=epoch, total_epochs=args.epochs)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - t_epoch

        status = ''
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save({
                'epoch'     : epoch,
                'model_state': model.state_dict(),
                'val_loss'  : val_loss,
                'val_f1'    : val_m['f1'],
                'val_iou'   : val_m['iou'],
                'args'      : vars(args),
            }, ckpt_path)
            status = '* salvo'
        else:
            patience_count += 1
            if patience_count >= args.patience:
                log.info(f"Early stopping na época {epoch} (sem melhora por {args.patience} épocas).")
                break

        log.info(
            f"{epoch:>5}  {train_loss:>10.4f}  {val_loss:>10.4f}  "
            f"{val_m['f1']:>7.4f}  {val_m['iou']:>7.4f}  {val_m['accuracy']:>7.4f}  "
            f"{current_lr:>8.1e}  {epoch_time:>7.1f}s  {status}"
        )
        sys.stdout.flush()

        history.append({
            'epoch'      : epoch,
            'train_loss' : train_loss,
            'val_loss'   : val_loss,
            'val_f1'     : val_m['f1'],
            'val_iou'    : val_m['iou'],
            'val_accuracy': val_m['accuracy'],
            'val_precision': val_m['precision'],
            'val_recall' : val_m['recall'],
            'lr'         : current_lr,
            'epoch_time_s': epoch_time,
        })

    total_time = time.time() - t_train_start
    log.info("-" * 90)
    log.info(f"Treinamento concluído em {total_time:.1f}s ({total_time/60:.1f} min)")
    log.info(f"Melhor val_loss: {best_val_loss:.4f}  |  checkpoint: {ckpt_path}")

    # Salvar histórico
    csv_path = LOGS_DIR / f"{run_name}.csv"
    pd.DataFrame(history).to_csv(csv_path, index=False)
    log.info(f"Histórico salvo em: {csv_path}")

    return history


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Treina FCN ou U-Net para detecção de incêndios')
    parser.add_argument('--model',        type=str,   default='unet',   choices=['unet', 'fcn'])
    parser.add_argument('--base-filters', type=int,   default=32,       dest='base_filters')
    parser.add_argument('--seed',         type=int,   default=42)
    parser.add_argument('--epochs',       type=int,   default=50)
    parser.add_argument('--batch-size',   type=int,   default=16,       dest='batch_size')
    parser.add_argument('--lr',           type=float, default=1e-3)
    parser.add_argument('--patience',     type=int,   default=10,
                        help='Épocas sem melhora para early stopping')
    parser.add_argument('--device',       type=str,   default='directml',
                        choices=['directml', 'cpu'],
                        help='Dispositivo: directml (GPU AMD) ou cpu')
    args = parser.parse_args()
    train(args)
