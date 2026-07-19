"""
Gera figura de data augmentation para o TCC:
  data_augmentation.png — patch original + flip H + flip V + rot 90°
                          para RGB e máscara de segmentação
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import rasterio

OUT_DIR    = r"d:\tcc2\overleaf\figuras"
PATCH_DIR  = r"d:\tcc2\dataset\images\patches"
VOTING_DIR = r"d:\tcc2\dataset\masks_custom\voting"

CENA       = "LC08_L1TP_227078_20200811_20200811_01_RT"
BEST_PATCH = "p00472"

os.makedirs(OUT_DIR, exist_ok=True)

# ─── Utilitários ─────────────────────────────────────────────────────────────

def load_rgb(path):
    with rasterio.open(path) as src:
        r = src.read(4).astype(float)
        g = src.read(3).astype(float)
        b = src.read(2).astype(float)
    def norm(x):
        p2, p98 = np.percentile(x[x > 0], [2, 98]) if (x > 0).any() else (0, 1)
        return np.clip((x - p2) / (p98 - p2 + 1e-6), 0, 1)
    return np.stack([norm(r), norm(g), norm(b)], axis=-1)

def load_mask(path):
    with rasterio.open(path) as src:
        return (src.read(1) >= 1).astype(np.uint8)

def mask_to_rgb(mask):
    img = np.ones((*mask.shape, 3)) * 0.9
    img[mask == 1] = [1.0, 0.15, 0.0]
    return img

# ─── Carrega patch e máscara ─────────────────────────────────────────────────

patch_path = os.path.join(PATCH_DIR,  f"{CENA}_{BEST_PATCH}.tif")
mask_path  = os.path.join(VOTING_DIR, f"{CENA}_{BEST_PATCH}_Voting.tif")

rgb  = load_rgb(patch_path)
mask = load_mask(mask_path)

# ─── Aplica transformações ───────────────────────────────────────────────────

transforms = [
    ("Original",          rgb,                           mask),
    ("Flip horizontal",   np.fliplr(rgb),                np.fliplr(mask)),
    ("Flip vertical",     np.flipud(rgb),                np.flipud(mask)),
    ("Rotação 90°",       np.rot90(rgb,  k=1),           np.rot90(mask, k=1)),
]

# ─── Figura: 2 linhas (RGB / máscara) × 4 colunas ───────────────────────────

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.subplots_adjust(hspace=0.08, wspace=0.04)

for col, (title, rgb_t, mask_t) in enumerate(transforms):
    axes[0, col].imshow(rgb_t)
    axes[0, col].set_title(title, fontsize=11, pad=6)
    axes[0, col].axis("off")

    axes[1, col].imshow(mask_to_rgb(mask_t), interpolation="nearest")
    axes[1, col].axis("off")

# Rótulos das linhas
axes[0, 0].set_ylabel("Imagem RGB", fontsize=11, labelpad=8)
axes[1, 0].set_ylabel("Máscara",    fontsize=11, labelpad=8)
for ax in axes[:, 0]:
    ax.axis("on")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

fire_leg = mpatches.Patch(color=(1.0, 0.15, 0.0), label="Pixel de fogo")
bg_leg   = mpatches.Patch(color=(0.9, 0.9, 0.9),  label="Pixel sem fogo")
fig.legend(handles=[fire_leg, bg_leg], loc="lower center",
           ncol=2, fontsize=10, framealpha=0.9,
           bbox_to_anchor=(0.5, -0.02))

fig.suptitle("Exemplos de transformações de aumento de dados aplicadas ao \textit{patch} e à máscara",
             fontsize=12, y=1.01)

out = os.path.join(OUT_DIR, "data_augmentation.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Salvo: {out}")
