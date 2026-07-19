"""
Gera figuras para o TCC ilustrando o pipeline do dataset:
  1. grade_original.png   — mini-mosaico de patches de uma cena com bordas de fogo
  2. patch_mascara.png    — patch rico em fogo: RGB | máscara | sobreposição
  3. votacao_agregacao.png — Schroeder | Kumar-Roy | Murphy → Votação
"""

import os, glob, re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import rasterio

OUT_DIR      = r"d:\tcc2\overleaf\figuras"
PATCH_DIR    = r"d:\tcc2\dataset\images\patches"
VOTING_DIR   = r"d:\tcc2\dataset\masks_custom\voting"
INDIV_DIR    = r"d:\tcc2\dataset\masks_custom\patches"

CENA        = "LC08_L1TP_227078_20200811_20200811_01_RT"
BEST_PATCH  = "p00472"   # 626 pixels de fogo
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

def overlay_fire(rgb, mask, color=(1.0, 0.15, 0.0)):
    out = rgb.copy()
    out[mask == 1] = color
    return out

def patch_num(fname):
    m = re.search(r"_p(\d+)", fname)
    return int(m.group(1)) if m else -1

# ─── Patch fixo para figuras 2 e 3 (1.634 pixels de fogo) ───────────────────
voting_files = sorted(glob.glob(os.path.join(VOTING_DIR, f"{CENA}_p*_Voting.tif")))

pid    = BEST_PATCH
vf     = os.path.join(VOTING_DIR,  f"{CENA}_{pid}_Voting.tif")
s_path = os.path.join(INDIV_DIR,   f"{CENA}_{pid}_Schroeder.tif")
k_path = os.path.join(INDIV_DIR,   f"{CENA}_{pid}_Kumar-Roy.tif")
m_path = os.path.join(INDIV_DIR,   f"{CENA}_{pid}_Murphy.tif")
patch_path = os.path.join(PATCH_DIR, f"{CENA}_{pid}.tif")
best_n = int(load_mask(vf).sum())
print(f"Patch selecionado: {pid} — {best_n} pixels de fogo")

rgb   = load_rgb(patch_path)
v_msk = load_mask(vf)
s_msk = load_mask(s_path)
k_msk = load_mask(k_path)
m_msk = load_mask(m_path)

# ─── Figura 1: grade_original.png ────────────────────────────────────────────
# Mini-mosaico 5×5 de patches adjacentes, com borda vermelha nos que têm fogo

all_patches = sorted(
    glob.glob(os.path.join(PATCH_DIR, f"{CENA}_p*.tif")),
    key=lambda p: patch_num(os.path.basename(p))
)
voting_ids = {
    re.search(r"_(p\d+)_Voting", os.path.basename(f)).group(1)
    for f in voting_files
}

COLS = 5
ROWS = 5
# Pega o bloco com mais fogo: encontra primeiro patch de uma janela 5×5 com mais focos
max_fire = -1
best_start = 0
for start in range(0, len(all_patches) - COLS * ROWS, COLS):
    block = all_patches[start:start + COLS * ROWS]
    cnt = sum(1 for p in block
              if re.search(r"_(p\d+)", os.path.basename(p)).group(1) in voting_ids)
    if cnt > max_fire:
        max_fire   = cnt
        best_start = start

block = all_patches[best_start:best_start + COLS * ROWS]

fig, axes = plt.subplots(ROWS, COLS, figsize=(COLS * 2.5, ROWS * 2.5))
fig.subplots_adjust(hspace=0.02, wspace=0.02)

for idx, pp in enumerate(block):
    r, c   = divmod(idx, COLS)
    ax     = axes[r, c]
    pid_i  = re.search(r"_(p\d+)", os.path.basename(pp)).group(1)
    has_fire = pid_i in voting_ids
    try:
        img = load_rgb(pp)
    except Exception:
        img = np.zeros((256, 256, 3))
    ax.imshow(img)
    ax.axis("off")
    # Borda grossa vermelha nos patches com fogo, fina cinza nos sem fogo
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#ff2200" if has_fire else "#aaaaaa")
        spine.set_linewidth(6 if has_fire else 0.8)

patch_leg = mpatches.Patch(edgecolor="red",   facecolor="none", linewidth=2, label="Patch com fogo (votação)")
nofire_leg = mpatches.Patch(edgecolor="gray", facecolor="none", linewidth=1, label="Patch sem fogo")
fig.legend(handles=[patch_leg, nofire_leg], loc="lower center",
           ncol=2, fontsize=10, framealpha=0.9,
           bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Exemplo de cena dividida em patches de 256×256 pixels", fontsize=12, y=1.01)

out1 = os.path.join(OUT_DIR, "grade_original.png")
plt.savefig(out1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Salvo: {out1}")

# ─── Figura 2: patch_mascara.png ─────────────────────────────────────────────
# RGB | máscara binária (preto/branco) | sobreposição com fogo em vermelho

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig.subplots_adjust(wspace=0.05)

axes[0].imshow(rgb)
axes[0].set_title("Patch original (RGB)", fontsize=12)
axes[0].axis("off")

def mask_to_rgb(mask):
    img = np.ones((*mask.shape, 3)) * 0.9
    img[mask == 1] = [1.0, 0.15, 0.0]
    return img

axes[1].imshow(mask_to_rgb(v_msk), interpolation="nearest")
axes[1].set_title("Máscara de votação", fontsize=12)
axes[1].axis("off")

axes[2].imshow(overlay_fire(rgb, v_msk))
axes[2].set_title("Pixels de fogo destacados", fontsize=12)
axes[2].axis("off")

fire_patch = mpatches.Patch(color=(1.0, 0.15, 0.0), label=f"Fogo ({best_n} pixels)")
axes[2].legend(handles=[fire_patch], loc="lower right", fontsize=9, framealpha=0.85)

out2 = os.path.join(OUT_DIR, "patch_mascara.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Salvo: {out2}")

# ─── Figura 3: votacao_agregacao.png ─────────────────────────────────────────
# Schroeder | Kumar-Roy | Murphy | Votação (≥2)  +  overlay final

FIRE_COLOR = np.array([1.0, 0.15, 0.0])

def mask_to_rgb(mask):
    """Máscara binária → imagem RGB: fogo=vermelho, fundo=cinza claro."""
    img = np.ones((*mask.shape, 3)) * 0.9
    img[mask == 1] = FIRE_COLOR
    return img

cols   = [s_msk, k_msk, m_msk, v_msk]
titles = ["Schroeder (2016)", "Kumar-Roy (2018)", "Murphy (2008)", "Votação (≥ 2 algoritmos)"]
counts = [s_msk.sum(), k_msk.sum(), m_msk.sum(), v_msk.sum()]

fig, axes = plt.subplots(1, 5, figsize=(16, 4))
fig.subplots_adjust(wspace=0.05)

for i, (msk, title, cnt) in enumerate(zip(cols, titles, counts)):
    axes[i].imshow(mask_to_rgb(msk), interpolation="nearest")
    axes[i].set_title(f"{title}\n({cnt} px)", fontsize=10)
    axes[i].axis("off")
    if i == 2:
        axes[i].annotate("", xy=(1.08, 0.5), xytext=(1.0, 0.5),
                         xycoords="axes fraction",
                         arrowprops=dict(arrowstyle="->", color="black", lw=2))

axes[4].imshow(overlay_fire(rgb, v_msk))
axes[4].set_title(f"Sobreposição\n({best_n} px)", fontsize=10)
axes[4].axis("off")

fire_leg = mpatches.Patch(color=(1.0, 0.15, 0.0), label="Pixel detectado como fogo")
fig.legend(handles=[fire_leg], loc="lower center", fontsize=10,
           framealpha=0.9, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Geração da máscara por votação (maioria ≥ 2 algoritmos)", fontsize=12, y=1.02)

out3 = os.path.join(OUT_DIR, "votacao_agregacao.png")
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"Salvo: {out3}")

print("\nConcluído. Figuras em:", OUT_DIR)
