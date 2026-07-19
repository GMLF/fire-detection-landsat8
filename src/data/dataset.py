"""
FireDataset — PyTorch Dataset para detecção de incêndios em imagens Landsat-8.

Entrada:  patch multiespectral (10 bandas, uint16)
Saída:    tensor (10, 256, 256) float32 normalizado + máscara (1, 256, 256) float32

Normalização: Z-score por banda com estatísticas do treino.
Augmentation (apenas treino): flips e rotações via Albumentations.
"""

import json
import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A

N_BANDS = 10

# ── Augmentations ────────────────────────────────────────────────────────────

def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ])

# ── Dataset ──────────────────────────────────────────────────────────────────

class FireDataset(Dataset):
    """
    Parâmetros
    ----------
    csv_path   : caminho para train.csv / val.csv / test.csv
    stats_path : caminho para train_stats.json (média e std por banda)
    augment    : aplicar augmentation (apenas no treino)
    """

    def __init__(self, csv_path: str, stats_path: str, augment: bool = False):
        self.df      = pd.read_csv(csv_path)
        self.augment = augment
        self.transforms = get_train_transforms() if augment else None

        with open(stats_path) as f:
            stats = json.load(f)
        self.mean = np.array(stats['mean'], dtype=np.float32)  # (10,)
        self.std  = np.array(stats['std'],  dtype=np.float32)  # (10,)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # ── Carregar imagem ──────────────────────────────────────────────────
        with rasterio.open(row['image_path']) as src:
            image = src.read().astype(np.float32)   # (10, 256, 256)

        # ── Normalização Z-score por banda ───────────────────────────────────
        image = (image - self.mean[:, None, None]) / self.std[:, None, None]

        # ── Carregar máscara ─────────────────────────────────────────────────
        if row['label'] == 1 and row['mask_path'] != '':
            with rasterio.open(row['mask_path']) as src:
                mask = (src.read(1) >= 1).astype(np.float32)   # (256, 256)
        else:
            mask = np.zeros((256, 256), dtype=np.float32)

        # ── Augmentation ─────────────────────────────────────────────────────
        if self.augment and self.transforms is not None:
            # Albumentations espera HWC → transpor, aplicar, transpor de volta
            image_hwc = image.transpose(1, 2, 0)   # (256, 256, 10)
            result    = self.transforms(image=image_hwc, mask=mask)
            image     = result['image'].transpose(2, 0, 1)  # (10, 256, 256)
            mask      = result['mask']

        # ── Converter para tensores ──────────────────────────────────────────
        image_tensor = torch.from_numpy(image)                      # (10, 256, 256)
        mask_tensor  = torch.from_numpy(mask).unsqueeze(0)          # (1, 256, 256)

        return image_tensor, mask_tensor


# ── Teste rápido ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time
    import logging
    from torch.utils.data import DataLoader

    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        datefmt='%H:%M:%S',
    )
    log = logging.getLogger(__name__)

    base = Path(__file__).resolve().parents[2]
    t0   = time.time()

    log.info("Carregando datasets...")
    train_ds = FireDataset(
        csv_path   = base / 'splits' / 'train.csv',
        stats_path = base / 'splits' / 'train_stats.json',
        augment    = True,
    )
    val_ds = FireDataset(
        csv_path   = base / 'splits' / 'val.csv',
        stats_path = base / 'splits' / 'train_stats.json',
        augment    = False,
    )
    test_ds = FireDataset(
        csv_path   = base / 'splits' / 'test.csv',
        stats_path = base / 'splits' / 'train_stats.json',
        augment    = False,
    )

    log.info(f"  Treino   : {len(train_ds):5d} patches")
    log.info(f"  Validação: {len(val_ds):5d} patches")
    log.info(f"  Teste    : {len(test_ds):5d} patches")

    log.info("Testando DataLoader (batch_size=4)...")
    t1     = time.time()
    loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    imgs, masks = next(iter(loader))
    elapsed_batch = time.time() - t1

    log.info(f"  Shape imagem : {list(imgs.shape)}   dtype: {imgs.dtype}")
    log.info(f"  Shape máscara: {list(masks.shape)}  dtype: {masks.dtype}")
    log.info(f"  Imagem range : [{imgs.min():.3f}, {imgs.max():.3f}]")
    log.info(f"  Pixels de fogo no batch: {int(masks.sum())}")
    log.info(f"  Tempo 1º batch: {elapsed_batch:.2f}s")
    log.info(f"Tempo total: {time.time() - t0:.1f}s")
