"""
Avaliação v2 — compara checkpoints_v2 com checkpoints (v1) no conjunto de teste.

Uso:
  python v2/evaluate.py              # avalia só v2
  python v2/evaluate.py --compare    # avalia v2 + v1 e gera comparativo completo
"""

import sys, json, logging, argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

BASE_DIR     = Path(__file__).resolve().parents[1]
SPLITS_DIR   = BASE_DIR / 'splits'
CKPT_V1      = BASE_DIR / 'checkpoints'
CKPT_V2      = BASE_DIR / 'checkpoints_v2'
RESULTS_DIR  = BASE_DIR / 'results_v2'
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE_DIR))

from src.data.dataset  import FireDataset
from src.models.fcn    import FCN
from src.models.unet   import UNet
from src.models.losses import BCEDiceLoss
from v2.src.losses     import FocalDiceLoss, WeightedBCEDiceLoss

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)


def get_criterion(ckpt_args):
    loss  = ckpt_args.get('loss', 'bce_dice')
    alpha = ckpt_args.get('alpha', 0.5)
    if loss == 'focal_dice':
        return FocalDiceLoss(alpha=alpha)
    if loss == 'weighted_bce_dice':
        return WeightedBCEDiceLoss(alpha=alpha)
    return BCEDiceLoss(alpha=alpha)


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
    return {'f1': f1, 'iou': iou, 'accuracy': accuracy,
            'precision': precision, 'recall': recall,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


def evaluate_checkpoint(ckpt_path: Path, device) -> dict:
    log.info(f"  {ckpt_path.name}")
    ckpt      = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    args      = ckpt.get('args', {})
    model_name   = args.get('model', ckpt_path.stem.split('_')[0])
    base_filters = args.get('base_filters', 32)

    ModelClass = UNet if model_name == 'unet' else FCN
    model = ModelClass(in_channels=10, base_filters=base_filters)
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()

    test_ds     = FireDataset(SPLITS_DIR / 'test.csv', SPLITS_DIR / 'train_stats.json', augment=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)
    criterion   = get_criterion(args)

    total_loss, all_logits, all_targets = 0.0, [], []
    with torch.no_grad():
        for imgs, masks in tqdm(test_loader, desc=f"    teste", leave=False, dynamic_ncols=True):
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            total_loss += criterion(logits, masks).item() * imgs.size(0)
            all_logits.append(logits.detach().cpu())
            all_targets.append(masks.detach().cpu())

    all_logits  = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    metrics     = compute_metrics(all_logits, all_targets)
    metrics['test_loss']    = total_loss / len(test_ds)
    metrics['model']        = model_name
    metrics['base_filters'] = base_filters
    metrics['seed']         = args.get('seed', -1)
    metrics['loss_fn']      = args.get('loss', 'bce_dice')
    metrics['alpha']        = args.get('alpha', 0.5)
    metrics['best_epoch']   = ckpt.get('epoch', -1)
    metrics['val_loss']     = ckpt.get('val_loss', -1)
    metrics['version']      = 'v2' if CKPT_V2 in ckpt_path.parents else 'v1'

    log.info(f"    F1={metrics['f1']:.4f}  IoU={metrics['iou']:.4f}  "
             f"Prec={metrics['precision']:.4f}  Rec={metrics['recall']:.4f}")
    return metrics


def summarize(results, label=''):
    df = pd.DataFrame(results)
    log.info(f"\n{'='*65}")
    log.info(f"  RESULTADOS {label} — média ± dp (n=5 seeds)")
    log.info(f"{'='*65}")
    log.info(f"  {'Modelo':<10} {'Loss':<22} {'F1':>7}  {'IoU':>7}  {'Prec':>7}  {'Rec':>7}")
    log.info(f"  {'-'*62}")
    for (model, loss_fn), grp in df.groupby(['model', 'loss_fn']):
        log.info(f"  {model.upper():<10} {loss_fn:<22} "
                 f"{grp['f1'].mean():>7.4f}  {grp['iou'].mean():>7.4f}  "
                 f"{grp['precision'].mean():>7.4f}  {grp['recall'].mean():>7.4f}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true', help='Inclui checkpoints v1 na comparação')
    parser.add_argument('--device',  type=str, default='cpu', choices=['directml', 'cpu'])
    args = parser.parse_args()

    if args.device == 'directml':
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device('cpu')
    log.info(f"Dispositivo: {device}")

    results = []

    # ── v2: só seeds completos (exclui os da busca seed=42 com configs variadas)
    log.info("\nAvaliando checkpoints v2...")
    v2_ckpts = sorted(CKPT_V2.glob("*_best.pt"))
    # filtra só os runs completos: unet weighted_bce_dice_a04 e fcn focal_dice_a05
    v2_final = [p for p in v2_ckpts if
                ('unet' in p.name and 'weighted_bce_dice_a04' in p.name) or
                ('fcn'  in p.name and 'focal_dice_a05' in p.name)]
    # exclui seed=42 da busca se houver duplicata — mantém só os 5 seeds do run_all
    for ckpt in v2_final:
        results.append(evaluate_checkpoint(ckpt, device))

    # ── v1 (opcional)
    if args.compare:
        log.info("\nAvaliando checkpoints v1...")
        for ckpt in sorted(CKPT_V1.glob("*_best.pt")):
            r = evaluate_checkpoint(ckpt, device)
            r['version']  = 'v1'
            r['loss_fn']  = 'bce_dice'
            r['alpha']    = 0.5
            results.append(r)

    df = summarize(results, label='v2' if not args.compare else 'v1 vs v2')

    # Comparativo v1 vs v2 se --compare
    if args.compare:
        log.info(f"\n{'='*65}")
        log.info("  GANHO v2 vs v1 (médias por modelo)")
        log.info(f"{'='*65}")
        for model in ['unet', 'fcn']:
            v1 = df[(df['model'] == model) & (df['version'] == 'v1')]
            v2 = df[(df['model'] == model) & (df['version'] == 'v2')]
            if len(v1) and len(v2):
                log.info(f"  {model.upper()}")
                log.info(f"    F1   : v1={v1['f1'].mean():.4f}  v2={v2['f1'].mean():.4f}  "
                         f"Δ={v2['f1'].mean()-v1['f1'].mean():+.4f}")
                log.info(f"    Rec  : v1={v1['recall'].mean():.4f}  v2={v2['recall'].mean():.4f}  "
                         f"Δ={v2['recall'].mean()-v1['recall'].mean():+.4f}")
                log.info(f"    IoU  : v1={v1['iou'].mean():.4f}  v2={v2['iou'].mean():.4f}  "
                         f"Δ={v2['iou'].mean()-v1['iou'].mean():+.4f}")

    path = RESULTS_DIR / ('summary_compare.csv' if args.compare else 'summary_v2.csv')
    df.to_csv(path, index=False)
    log.info(f"\nSalvo em: {path}")


if __name__ == '__main__':
    main()
