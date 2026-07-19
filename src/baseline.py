"""
Baselines para comparação com os modelos DL.

1. Trivial   : prediz todos os pixels como "não fogo" (F1 = 0 por definição)
2. NBR       : Normalized Burn Ratio com limiar otimizado no conjunto de validação
               NBR = (NIR - SWIR2) / (NIR + SWIR2)
               Bandas: NIR = B5 (índice 4), SWIR2 = B7 (índice 6)
               Valores abaixo do limiar indicam área queimada/fogo ativo.

Uso:
  python src/baseline.py
"""

import sys
import json
import logging
import numpy as np
import pandas as pd
import rasterio
from pathlib import Path
from tqdm import tqdm

BASE_DIR    = Path(__file__).resolve().parent.parent
SPLITS_DIR  = BASE_DIR / 'splits'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# Índices das bandas no tensor (0-based)
NIR_IDX   = 4   # B5
SWIR2_IDX = 6   # B7

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ── Carregamento de dados ─────────────────────────────────────────────────────

def load_split(csv_path: Path):
    """Carrega imagens e máscaras de um split. Retorna listas de arrays numpy."""
    df       = pd.read_csv(csv_path)
    images   = []
    masks    = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  Lendo {csv_path.name}", leave=False):
        with rasterio.open(row['image_path']) as src:
            img = src.read().astype(np.float32)   # (10, 256, 256)
        images.append(img)

        if row['label'] == 1 and row['mask_path'] != '':
            with rasterio.open(row['mask_path']) as src:
                mask = (src.read(1) >= 1).astype(np.uint8)
        else:
            mask = np.zeros((256, 256), dtype=np.uint8)
        masks.append(mask)

    return images, masks


# ── Métricas ──────────────────────────────────────────────────────────────────

def compute_metrics(preds_flat: np.ndarray, targets_flat: np.ndarray) -> dict:
    tp = float((preds_flat * targets_flat).sum())
    fp = float((preds_flat * (1 - targets_flat)).sum())
    fn = float(((1 - preds_flat) * targets_flat).sum())
    tn = float(((1 - preds_flat) * (1 - targets_flat)).sum())

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    iou       = tp / (tp + fp + fn + 1e-8)
    accuracy  = (tp + tn) / (tp + fp + fn + tn + 1e-8)

    return {'f1': f1, 'iou': iou, 'accuracy': accuracy,
            'precision': precision, 'recall': recall,
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}


# ── Baseline 1: Trivial ───────────────────────────────────────────────────────

def baseline_trivial(masks: list) -> dict:
    """Prediz tudo como 'não fogo'. F1 = 0 por definição."""
    all_targets = np.concatenate([m.flatten() for m in masks])
    all_preds   = np.zeros_like(all_targets)
    metrics     = compute_metrics(all_preds, all_targets)
    metrics['baseline'] = 'trivial'
    metrics['threshold'] = None
    return metrics


# ── Baseline 2: NBR ───────────────────────────────────────────────────────────

def compute_nbr(images: list) -> np.ndarray:
    """Calcula NBR = (NIR - SWIR2) / (NIR + SWIR2) para cada patch. Retorna array flat."""
    nbr_list = []
    for img in images:
        nir   = img[NIR_IDX].flatten()
        swir2 = img[SWIR2_IDX].flatten()
        nbr   = (nir - swir2) / (nir + swir2 + 1e-8)
        nbr_list.append(nbr)
    return np.concatenate(nbr_list)


def find_best_threshold(nbr_flat: np.ndarray, targets_flat: np.ndarray,
                        n_thresholds: int = 200) -> tuple:
    """Busca o limiar que maximiza F1 no conjunto de validação."""
    thresholds = np.linspace(nbr_flat.min(), nbr_flat.max(), n_thresholds)
    best_f1, best_thresh = 0.0, 0.0

    for thresh in thresholds:
        # Fogo = NBR < thresh (valores negativos = SWIR2 dominante)
        preds = (nbr_flat < thresh).astype(np.uint8)
        m     = compute_metrics(preds, targets_flat)
        if m['f1'] > best_f1:
            best_f1    = m['f1']
            best_thresh = thresh

    return best_thresh, best_f1


def baseline_nbr(val_images, val_masks, test_images, test_masks) -> dict:
    """NBR com limiar otimizado na validação, avaliado no teste."""
    log.info("  Calculando NBR para validação...")
    val_nbr     = compute_nbr(val_images)
    val_targets = np.concatenate([m.flatten() for m in val_masks])

    log.info("  Buscando melhor limiar no conjunto de validação...")
    best_thresh, val_f1 = find_best_threshold(val_nbr, val_targets)
    log.info(f"  Melhor limiar: {best_thresh:.4f}  |  F1 na validação: {val_f1:.4f}")

    log.info("  Avaliando no conjunto de teste...")
    test_nbr     = compute_nbr(test_images)
    test_targets = np.concatenate([m.flatten() for m in test_masks])
    test_preds   = (test_nbr < best_thresh).astype(np.uint8)

    metrics = compute_metrics(test_preds, test_targets)
    metrics['baseline']        = 'nbr'
    metrics['threshold']       = float(best_thresh)
    metrics['val_f1_threshold'] = float(val_f1)
    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("Baselines — Detecção de Incêndios")
    log.info("=" * 60)

    log.info("\nCarregando conjunto de validação...")
    val_images, val_masks = load_split(SPLITS_DIR / 'val.csv')

    log.info("Carregando conjunto de teste...")
    test_images, test_masks = load_split(SPLITS_DIR / 'test.csv')

    results = []

    # ── Baseline 1: Trivial ───────────────────────────────────────────────────
    log.info("\n[1/2] Baseline Trivial (tudo = não fogo)")
    m_trivial = baseline_trivial(test_masks)
    results.append(m_trivial)
    log.info(f"  F1={m_trivial['f1']:.4f}  IoU={m_trivial['iou']:.4f}  "
             f"Acc={m_trivial['accuracy']:.4f}  "
             f"Prec={m_trivial['precision']:.4f}  Rec={m_trivial['recall']:.4f}")

    # ── Baseline 2: NBR ───────────────────────────────────────────────────────
    log.info("\n[2/2] Baseline NBR (limiar otimizado na validação)")
    m_nbr = baseline_nbr(val_images, val_masks, test_images, test_masks)
    results.append(m_nbr)
    log.info(f"  F1={m_nbr['f1']:.4f}  IoU={m_nbr['iou']:.4f}  "
             f"Acc={m_nbr['accuracy']:.4f}  "
             f"Prec={m_nbr['precision']:.4f}  Rec={m_nbr['recall']:.4f}")

    # ── Resumo ────────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("RESUMO")
    log.info("=" * 60)
    log.info(f"  {'Baseline':<20} {'F1':>7}  {'IoU':>7}  {'Acurácia':>9}  {'Precisão':>9}  {'Revocação':>9}")
    log.info("-" * 70)
    for m in results:
        log.info(f"  {m['baseline']:<20} {m['f1']:>7.4f}  {m['iou']:>7.4f}  "
                 f"{m['accuracy']:>9.4f}  {m['precision']:>9.4f}  {m['recall']:>9.4f}")

    # Salvar
    df   = pd.DataFrame(results)
    path = RESULTS_DIR / 'baselines.csv'
    df.to_csv(path, index=False)
    log.info(f"\nResultados salvos em: {path}")

    with open(RESULTS_DIR / 'baselines.json', 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
