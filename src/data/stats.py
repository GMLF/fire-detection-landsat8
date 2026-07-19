"""
Calcula média e desvio padrão por banda a partir do conjunto de treino.
Usado para normalização Z-score nos patches.

Processamento vetorizado com numpy — lê o patch inteiro de uma vez,
acumulando soma e soma dos quadrados por banda para cálculo estável.

Saída: splits/train_stats.json
  { "mean": [b1..b10], "std": [b1..b10] }
"""

import json
import time
import logging
import numpy as np
import pandas as pd
import rasterio
from pathlib import Path
from tqdm import tqdm

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

N_BANDS    = 10
BASE_DIR   = Path(__file__).resolve().parents[2]
SPLITS_DIR = BASE_DIR / 'splits'
STATS_FILE = SPLITS_DIR / 'train_stats.json'


def compute_stats():
    train_csv = SPLITS_DIR / 'train.csv'
    if not train_csv.exists():
        raise FileNotFoundError("splits/train.csv não encontrado. Execute split.py primeiro.")

    df = pd.read_csv(train_csv)
    n  = len(df)
    log.info(f"Calculando estatísticas de normalização...")
    log.info(f"  Patches de treino : {n}")
    log.info(f"  Bandas            : {N_BANDS}")
    log.info(f"  Pixels por patch  : 256 x 256 = 65.536")
    log.info(f"  Total de pixels   : {n * 65536:,}")

    t_start = time.time()

    # Acumuladores vetorizados por banda
    pixel_count = 0
    band_sum    = np.zeros(N_BANDS, dtype=np.float64)
    band_sum_sq = np.zeros(N_BANDS, dtype=np.float64)

    for _, row in tqdm(df.iterrows(), total=n, desc="Lendo patches", unit="patch"):
        with rasterio.open(row['image_path']) as src:
            data = src.read().astype(np.float64)   # (10, 256, 256)

        pixels_per_band = data.shape[1] * data.shape[2]   # 65536
        band_sum    += data.reshape(N_BANDS, -1).sum(axis=1)
        band_sum_sq += (data.reshape(N_BANDS, -1) ** 2).sum(axis=1)
        pixel_count += pixels_per_band

    mean = band_sum / pixel_count
    var  = band_sum_sq / pixel_count - mean ** 2
    std  = np.sqrt(np.maximum(var, 0.0))
    std  = np.where(std == 0, 1.0, std)   # evitar divisão por zero

    elapsed = time.time() - t_start

    log.info(f"\nEstatísticas por banda:")
    log.info(f"  {'Banda':>6}  {'Média':>10}  {'Desvio':>10}")
    log.info(f"  {'-'*30}")
    for b in range(N_BANDS):
        log.info(f"  Banda {b+1:2d}  {mean[b]:10.1f}  {std[b]:10.1f}")

    stats = {'mean': mean.tolist(), 'std': std.tolist()}
    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f, indent=2)

    log.info(f"\nSalvo em: {STATS_FILE}")
    log.info(f"Tempo total: {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    return stats


if __name__ == '__main__':
    compute_stats()
