"""
Gera o split estratificado holdout (70% treino / 30% teste) por cena.

Critérios:
  - Filtro: apenas patches com >= MIN_FIRE_PIXELS pixels de fogo (máscara Voting)
  - Patches sem fogo são incluídos como classe negativa (sem filtro)
  - Divisão por cena para evitar data leakage
  - Estratificado: proporção positivo/negativo similar em treino e teste
  - Dentro do treino, 15% são reservados para validação

Saída:
  splits/train.csv, splits/val.csv, splits/test.csv
  Colunas: image_path, mask_path, label (1=fogo, 0=sem fogo)
"""

import os
import random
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

# ── Configurações ────────────────────────────────────────────────────────────
SEED             = 42
MIN_FIRE_PIXELS  = 10       # filtro mínimo de pixels de fogo por patch
TRAIN_RATIO      = 0.70     # proporção de cenas para treino+val
VAL_FROM_TRAIN   = 0.15     # proporção do treino reservada para validação

BASE_DIR   = Path(__file__).resolve().parents[2]
IMAGES_DIR = BASE_DIR / 'dataset' / 'images'  / 'patches'
MASKS_DIR  = BASE_DIR / 'dataset' / 'masks_custom' / 'voting'
SPLITS_DIR = BASE_DIR / 'splits'
SPLITS_DIR.mkdir(exist_ok=True)

# ── Funções auxiliares ───────────────────────────────────────────────────────

def get_scene(patch_name: str) -> str:
    """Extrai o nome da cena removendo o sufixo _pXXXXX."""
    return '_'.join(patch_name.replace('.tif', '').split('_')[:-1])

def count_fire_pixels(mask_path: Path) -> int:
    with rasterio.open(mask_path) as src:
        return int((src.read(1) >= 1).sum())

# ── 1. Listar todos os patches e classificar ─────────────────────────────────

t_start = time.time()
log.info("Iniciando geração de splits...")
log.info(f"  Diretório de imagens : {IMAGES_DIR}")
log.info(f"  Diretório de máscaras: {MASKS_DIR}")
log.info(f"  Filtro mínimo de fogo: >= {MIN_FIRE_PIXELS} pixels")
log.info(f"  Split: {int(TRAIN_RATIO*100)}% treino+val / {int((1-TRAIN_RATIO)*100)}% teste")
log.info("")

all_patches = sorted(os.listdir(IMAGES_DIR))
log.info(f"Total de patches encontrados: {len(all_patches)}")

records = []   # {'patch', 'scene', 'label', 'image_path', 'mask_path'}

for patch_name in tqdm(all_patches, desc="Classificando patches", unit="patch"):
    base       = patch_name.replace('.tif', '')
    image_path = IMAGES_DIR / patch_name
    mask_path  = MASKS_DIR  / f'{base}_Voting.tif'

    if mask_path.exists():
        n_fire = count_fire_pixels(mask_path)
        if n_fire >= MIN_FIRE_PIXELS:
            label = 1
        else:
            # Patch tem fogo mas abaixo do limiar → trata como negativo sem máscara
            label = 0
            mask_path = None
    else:
        label     = 0
        mask_path = None

    records.append({
        'patch'      : patch_name,
        'scene'      : get_scene(patch_name),
        'label'      : label,
        'image_path' : str(image_path),
        'mask_path'  : str(mask_path) if mask_path else '',
    })

df = pd.DataFrame(records)
log.info(f"Classificação concluída:")
log.info(f"  Positivos (>= {MIN_FIRE_PIXELS} px de fogo): {df['label'].sum()}")
log.info(f"  Negativos (sem fogo ou abaixo do limiar):   {(df['label'] == 0).sum()}")

# ── 2. Split por cena (estratificado) ────────────────────────────────────────

# Para cada cena, calcular fração de patches positivos
scene_stats = df.groupby('scene')['label'].agg(['sum', 'count']).reset_index()
scene_stats.columns = ['scene', 'n_pos', 'n_patches']
scene_stats['pos_ratio'] = scene_stats['n_pos'] / scene_stats['n_patches']

# Estratificar: cenas com fogo vs cenas sem fogo
scenes_with_fire    = scene_stats[scene_stats['n_pos'] > 0]['scene'].tolist()
scenes_without_fire = scene_stats[scene_stats['n_pos'] == 0]['scene'].tolist()

random.seed(SEED)
random.shuffle(scenes_with_fire)
random.shuffle(scenes_without_fire)

def split_list(lst, ratio):
    n = max(1, round(len(lst) * ratio))
    return lst[:n], lst[n:]

train_fire,  test_fire  = split_list(scenes_with_fire,    TRAIN_RATIO)
train_nofire, test_nofire = split_list(scenes_without_fire, TRAIN_RATIO)

train_scenes = set(train_fire + train_nofire)
test_scenes  = set(test_fire  + test_nofire)

# Separar validação de dentro do treino
train_fire_list = list(train_fire)
train_nofire_list = list(train_nofire)
random.shuffle(train_fire_list)
random.shuffle(train_nofire_list)

val_fire,   real_train_fire   = split_list(train_fire_list,   VAL_FROM_TRAIN)
val_nofire, real_train_nofire = split_list(train_nofire_list, VAL_FROM_TRAIN)

train_final = set(real_train_fire + real_train_nofire)
val_final   = set(val_fire + val_nofire)

# ── 3. Atribuir splits ao DataFrame ─────────────────────────────────────────

def assign_split(scene):
    if scene in train_final: return 'train'
    if scene in val_final:   return 'val'
    return 'test'

df['split'] = df['scene'].map(assign_split)

# ── 4. Salvar CSVs ───────────────────────────────────────────────────────────

cols = ['image_path', 'mask_path', 'label', 'scene', 'patch']

log.info("Distribuição dos splits:")
for split_name in ['train', 'val', 'test']:
    subset = df[df['split'] == split_name][cols].reset_index(drop=True)
    out_path = SPLITS_DIR / f'{split_name}.csv'
    subset.to_csv(out_path, index=False)
    n_pos = subset['label'].sum()
    n_neg = (subset['label'] == 0).sum()
    log.info(f"  {split_name:5s}: {len(subset):5d} patches | pos={n_pos} ({n_pos/len(subset)*100:.1f}%) | neg={n_neg} ({n_neg/len(subset)*100:.1f}%)")

elapsed = time.time() - t_start
log.info(f"\nSplits salvos em: {SPLITS_DIR}")
log.info(f"Tempo total: {elapsed:.1f}s")
