"""
Avaliação no conjunto de teste — Detecção de Incêndios com FCN e U-Net.

Uso:
  # Avalia um único checkpoint:
  python src/evaluate.py --checkpoint checkpoints/unet_f32_s42_best.pt

  # Avalia todos os checkpoints de um modelo e calcula estatísticas:
  python src/evaluate.py --model unet --base-filters 32

  # Avalia todos os checkpoints disponíveis e compara com Wilcoxon:
  python src/evaluate.py --all --wilcoxon

Saída:
  results/<run_name>_test.json  — métricas por seed
  results/summary.csv           — resumo comparativo
  results/wilcoxon.json         — resultado do teste estatístico
"""

import os
import sys
import json
import logging
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from scipy import stats as scipy_stats

BASE_DIR    = Path(__file__).resolve().parent.parent
SPLITS_DIR  = BASE_DIR / 'splits'
CKPT_DIR    = BASE_DIR / 'checkpoints'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
from src.data.dataset  import FireDataset
from src.models.fcn    import FCN
from src.models.unet   import UNet
from src.models.losses import BCEDiceLoss


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        datefmt='%H:%M:%S',
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger(__name__)


# ── Métricas ──────────────────────────────────────────────────────────────────

def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    """Calcula F1, IoU, Acurácia, Precisão e Recall a partir de logits."""
    preds   = (torch.sigmoid(logits) >= threshold).float()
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

    return {
        'f1': f1, 'iou': iou, 'accuracy': accuracy,
        'precision': precision, 'recall': recall,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    }


# ── Avaliação de um checkpoint ────────────────────────────────────────────────

def evaluate_checkpoint(ckpt_path: Path, device, log) -> dict:
    """Carrega checkpoint, roda teste completo, retorna métricas."""
    log.info(f"Carregando: {ckpt_path.name}")
    ckpt = torch.load(ckpt_path, map_location='cpu')
    saved_args = ckpt.get('args', {})

    model_name   = saved_args.get('model', ckpt_path.stem.split('_')[0])
    base_filters = saved_args.get('base_filters', int(ckpt_path.stem.split('_f')[1].split('_')[0]))

    ModelClass = UNet if model_name == 'unet' else FCN
    model = ModelClass(in_channels=10, base_filters=base_filters)
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    stats_path = SPLITS_DIR / 'train_stats.json'
    test_ds    = FireDataset(SPLITS_DIR / 'test.csv', stats_path, augment=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    criterion = BCEDiceLoss(alpha=0.5)

    total_loss  = 0.0
    all_logits  = []
    all_targets = []

    with torch.no_grad():
        bar = tqdm(test_loader, desc=f"  Teste [{ckpt_path.name}]",
                   unit="batch", leave=False, dynamic_ncols=True)
        for imgs, masks in bar:
            imgs  = imgs.to(device)
            masks = masks.to(device)

            logits = model(imgs)
            loss   = criterion(logits, masks)
            total_loss += loss.item() * imgs.size(0)

            all_logits.append(logits.detach().cpu())
            all_targets.append(masks.detach().cpu())

    all_logits  = torch.cat(all_logits)
    all_targets = torch.cat(all_targets)
    avg_loss    = total_loss / len(test_ds)
    metrics     = compute_metrics(all_logits, all_targets)
    metrics['test_loss'] = avg_loss

    # Metadados do run
    metrics['model']        = model_name
    metrics['base_filters'] = base_filters
    metrics['seed']         = saved_args.get('seed', -1)
    metrics['val_loss']     = ckpt.get('val_loss', -1)
    metrics['val_f1']       = ckpt.get('val_f1', -1)
    metrics['best_epoch']   = ckpt.get('epoch', -1)

    log.info(
        f"  F1={metrics['f1']:.4f}  IoU={metrics['iou']:.4f}  "
        f"Acc={metrics['accuracy']:.4f}  Loss={avg_loss:.4f}"
    )

    return metrics


# ── Wilcoxon ──────────────────────────────────────────────────────────────────

def wilcoxon_test(scores_a: list, scores_b: list, name_a: str, name_b: str, log) -> dict:
    """Teste de Wilcoxon pareado (signed-rank) para comparação de modelos."""
    a = np.array(scores_a)
    b = np.array(scores_b)

    if len(a) < 2:
        log.warning("Wilcoxon requer ao menos 2 amostras por modelo.")
        return {}

    stat, p_value = scipy_stats.wilcoxon(a, b, alternative='two-sided')

    result = {
        'test': 'Wilcoxon signed-rank (two-sided)',
        'model_a': name_a,
        'model_b': name_b,
        'n_seeds': len(a),
        f'f1_mean_{name_a}': float(a.mean()),
        f'f1_std_{name_a}':  float(a.std()),
        f'f1_mean_{name_b}': float(b.mean()),
        f'f1_std_{name_b}':  float(b.std()),
        'statistic': float(stat),
        'p_value': float(p_value),
        'alpha': 0.05,
        'reject_h0': bool(p_value < 0.05),
        'conclusion': (
            f"Diferença estatisticamente significativa (p={p_value:.4f} < 0.05)"
            if p_value < 0.05 else
            f"Sem diferença significativa (p={p_value:.4f} >= 0.05)"
        ),
    }

    log.info("")
    log.info("=" * 60)
    log.info("Wilcoxon Signed-Rank Test")
    log.info(f"  {name_a}: F1 = {a.mean():.4f} ± {a.std():.4f}")
    log.info(f"  {name_b}: F1 = {b.mean():.4f} ± {b.std():.4f}")
    log.info(f"  Estatística W = {stat:.4f},  p-valor = {p_value:.4f}")
    log.info(f"  {result['conclusion']}")
    log.info("=" * 60)

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Avalia modelos no conjunto de teste')
    parser.add_argument('--checkpoint',   type=str,  default=None,
                        help='Caminho para um checkpoint específico')
    parser.add_argument('--model',        type=str,  default=None, choices=['unet', 'fcn'],
                        help='Avalia todos os checkpoints do modelo informado')
    parser.add_argument('--base-filters', type=int,  default=32, dest='base_filters')
    parser.add_argument('--all',          action='store_true',
                        help='Avalia todos os checkpoints disponíveis')
    parser.add_argument('--wilcoxon',     action='store_true',
                        help='Executa Wilcoxon entre FCN e U-Net (requer --all)')
    parser.add_argument('--device',       type=str,  default='cpu',
                        choices=['directml', 'cpu'])
    args = parser.parse_args()

    log = setup_logging()

    # Device
    if args.device == 'directml':
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device('cpu')
    log.info(f"Dispositivo: {device}")

    all_results = []

    # ── Modo: checkpoint único ───────────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        m = evaluate_checkpoint(ckpt_path, device, log)
        all_results.append(m)
        out = RESULTS_DIR / f"{ckpt_path.stem}_test.json"
        with open(out, 'w') as f:
            json.dump(m, f, indent=2)
        log.info(f"Salvo em: {out}")

    # ── Modo: modelo específico ──────────────────────────────────────────────
    elif args.model:
        pattern = f"{args.model}_f{args.base_filters}_s*_best.pt"
        ckpts = sorted(CKPT_DIR.glob(pattern))
        if not ckpts:
            log.error(f"Nenhum checkpoint encontrado para: {pattern}")
            sys.exit(1)
        log.info(f"Encontrados {len(ckpts)} checkpoints para {args.model} f={args.base_filters}")
        for ckpt_path in ckpts:
            m = evaluate_checkpoint(ckpt_path, device, log)
            all_results.append(m)

    # ── Modo: todos ──────────────────────────────────────────────────────────
    elif args.all:
        ckpts = sorted(CKPT_DIR.glob("*_best.pt"))
        if not ckpts:
            log.error("Nenhum checkpoint encontrado em checkpoints/")
            sys.exit(1)
        log.info(f"Encontrados {len(ckpts)} checkpoints")
        for ckpt_path in ckpts:
            m = evaluate_checkpoint(ckpt_path, device, log)
            all_results.append(m)

    else:
        parser.print_help()
        sys.exit(0)

    # ── Resumo ───────────────────────────────────────────────────────────────
    if all_results:
        df = pd.DataFrame(all_results)
        # Ordenar colunas principais primeiro
        cols_order = ['model', 'base_filters', 'seed', 'best_epoch',
                      'test_loss', 'f1', 'iou', 'accuracy', 'precision', 'recall',
                      'val_loss', 'val_f1', 'tp', 'fp', 'fn', 'tn']
        cols = [c for c in cols_order if c in df.columns]
        df   = df[cols]

        summary_path = RESULTS_DIR / 'summary.csv'
        df.to_csv(summary_path, index=False)
        log.info(f"\nResumo salvo em: {summary_path}")

        # Estatísticas por modelo
        log.info("\n--- Métricas por modelo (média ± std) ---")
        for (model, bf), grp in df.groupby(['model', 'base_filters']):
            log.info(
                f"  {model.upper()} f={bf}  n={len(grp)}  "
                f"F1={grp['f1'].mean():.4f}±{grp['f1'].std():.4f}  "
                f"IoU={grp['iou'].mean():.4f}±{grp['iou'].std():.4f}"
            )

        # ── Wilcoxon ────────────────────────────────────────────────────────
        if args.wilcoxon:
            unet_f1 = df[df['model'] == 'unet']['f1'].tolist()
            fcn_f1  = df[df['model'] == 'fcn' ]['f1'].tolist()

            if unet_f1 and fcn_f1 and len(unet_f1) == len(fcn_f1):
                result = wilcoxon_test(unet_f1, fcn_f1, 'unet', 'fcn', log)
                wilcoxon_path = RESULTS_DIR / 'wilcoxon.json'
                with open(wilcoxon_path, 'w') as f:
                    json.dump(result, f, indent=2)
                log.info(f"Wilcoxon salvo em: {wilcoxon_path}")
            else:
                log.warning(
                    f"Wilcoxon requer igual nº de seeds por modelo. "
                    f"U-Net: {len(unet_f1)}, FCN: {len(fcn_f1)}"
                )


if __name__ == '__main__':
    main()
