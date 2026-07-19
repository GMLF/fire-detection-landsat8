"""
Loop de treinamento v2 — suporte a múltiplas funções de perda.

Uso:
  python v2/src/train.py --model unet --base-filters 32 --seed 42 --loss focal_dice --alpha 0.4
  python v2/src/train.py --model fcn  --base-filters 32 --seed 42 --loss weighted_bce_dice --alpha 0.3

Losses disponíveis:
  bce_dice           — BCE + Dice (original v1)
  focal_dice         — Focal Loss + Dice
  weighted_bce_dice  — BCE ponderada (pos_weight=9) + Dice

Saída:
  checkpoints_v2/<model>_f<f>_s<seed>_<loss>_a<alpha>_best.pt
  logs_v2/<model>_f<f>_s<seed>_<loss>_a<alpha>.csv / .log
"""

import os, sys, time, logging, argparse, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

BASE_DIR    = Path(__file__).resolve().parents[2]
SPLITS_DIR  = BASE_DIR / 'splits'
CKPT_DIR    = BASE_DIR / 'checkpoints_v2'
LOGS_DIR    = BASE_DIR / 'logs_v2'
CKPT_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
from src.data.dataset  import FireDataset
from src.models.fcn    import FCN
from src.models.unet   import UNet
from v2.src.losses     import LOSSES


def setup_logging(log_file):
    root = logging.getLogger()
    root.handlers.clear()
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        datefmt='%H:%M:%S',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),
        ],
    )
    return logging.getLogger(__name__)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(logits, targets, threshold=0.5):
    preds   = (torch.sigmoid(logits) >= threshold).float().view(-1)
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
    return {'f1': f1, 'iou': iou, 'accuracy': accuracy, 'precision': precision, 'recall': recall}


def run_epoch(model, loader, criterion, optimizer, device, train, epoch, total_epochs):
    model.train() if train else model.eval()
    total_loss = 0.0
    all_logits, all_targets = [], []
    phase = "Treino" if train else "  Val "
    bar = tqdm(loader, desc=f"  Época {epoch:>3}/{total_epochs} [{phase}]",
               unit="batch", leave=False, dynamic_ncols=True)
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, masks in bar:
            imgs, masks = imgs.to(device), masks.to(device)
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
    return avg_loss, metrics, time.time()


def train(args):
    set_seed(args.seed)

    alpha_str = str(args.alpha).replace('.', '')
    run_name  = f"{args.model}_f{args.base_filters}_s{args.seed}_{args.loss}_a{alpha_str}"
    log_file  = LOGS_DIR / f"{run_name}.log"
    log       = setup_logging(log_file)

    log.info("=" * 65)
    log.info(f"Modelo : {args.model.upper()}  |  filters={args.base_filters}  |  seed={args.seed}")
    log.info(f"Loss   : {args.loss}  |  alpha={args.alpha}")
    log.info(f"Epochs : {args.epochs}  |  batch={args.batch_size}  |  lr={args.lr}")
    log.info(f"Device : {args.device}  |  patience={args.patience}")
    log.info("=" * 65)

    if args.device == 'directml':
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device(args.device)
    log.info(f"Usando: {device}")

    stats_path   = SPLITS_DIR / 'train_stats.json'
    train_ds     = FireDataset(SPLITS_DIR / 'train.csv', stats_path, augment=True)
    val_ds       = FireDataset(SPLITS_DIR / 'val.csv',   stats_path, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    log.info(f"Treino: {len(train_ds)} patches | Val: {len(val_ds)} patches")

    ModelClass = UNet if args.model == 'unet' else FCN
    model      = ModelClass(in_channels=10, base_filters=args.base_filters).to(device)
    log.info(f"Parâmetros: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = LOSSES[args.loss](args.alpha)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss  = float('inf')
    patience_count = 0
    ckpt_path      = CKPT_DIR / f"{run_name}_best.pt"
    history        = []

    log.info(f"\n{'Época':>5}  {'Train Loss':>10}  {'Val Loss':>10}  {'F1':>7}  {'IoU':>7}  {'Prec':>7}  {'Rec':>7}  {'LR':>8}  Status")
    log.info("-" * 100)

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, _, _  = run_epoch(model, train_loader, criterion, optimizer, device, True,  epoch, args.epochs)
        val_loss,   val_m, _ = run_epoch(model, val_loader, criterion, None, device, False, epoch, args.epochs)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - t0

        status = ''
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'val_loss': val_loss, 'val_f1': val_m['f1'],
                        'val_iou': val_m['iou'], 'args': vars(args)}, ckpt_path)
            status = '* salvo'
        else:
            patience_count += 1
            if patience_count >= args.patience:
                log.info(f"Early stopping na época {epoch}.")
                break

        log.info(f"{epoch:>5}  {train_loss:>10.4f}  {val_loss:>10.4f}  "
                 f"{val_m['f1']:>7.4f}  {val_m['iou']:>7.4f}  "
                 f"{val_m['precision']:>7.4f}  {val_m['recall']:>7.4f}  "
                 f"{current_lr:>8.1e}  {status}")
        sys.stdout.flush()

        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
                        'val_f1': val_m['f1'], 'val_iou': val_m['iou'],
                        'val_precision': val_m['precision'], 'val_recall': val_m['recall'],
                        'lr': current_lr, 'epoch_time_s': epoch_time})

    total_time = time.time() - t_start
    log.info(f"\nConcluído em {total_time/60:.1f} min  |  Melhor val_loss: {best_val_loss:.4f}")
    log.info(f"Checkpoint: {ckpt_path}")

    csv_path = LOGS_DIR / f"{run_name}.csv"
    pd.DataFrame(history).to_csv(csv_path, index=False)
    log.info(f"Histórico: {csv_path}")
    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',        type=str,   default='unet', choices=['unet', 'fcn'])
    parser.add_argument('--base-filters', type=int,   default=32,     dest='base_filters')
    parser.add_argument('--seed',         type=int,   default=42)
    parser.add_argument('--epochs',       type=int,   default=100)
    parser.add_argument('--batch-size',   type=int,   default=16,     dest='batch_size')
    parser.add_argument('--lr',           type=float, default=1e-3)
    parser.add_argument('--patience',     type=int,   default=10)
    parser.add_argument('--loss',         type=str,   default='focal_dice',
                        choices=['bce_dice', 'focal_dice', 'weighted_bce_dice'])
    parser.add_argument('--alpha',        type=float, default=0.4,
                        help='Peso da primeira componente da loss (Focal/BCE)')
    parser.add_argument('--device',       type=str,   default='directml',
                        choices=['directml', 'cpu'])
    args = parser.parse_args()
    train(args)
