"""
Visualizações para o TCC2 — Detecção de Incêndios.

Gera:
  figures/curvas_treino.png       — loss e F1 por época (média ± std entre seeds)
  figures/curvas_seeds.png        — curva individual por seed e modelo
  figures/matriz_confusao.png     — matriz de confusão agregada (FCN e U-Net)
  figures/comparativo_modelos.png — boxplot F1 e IoU por modelo
  figures/exemplos_predicao.png   — exemplos visuais: imagem | máscara real | predição

Uso:
  python src/visualize.py
"""

import sys
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
from pathlib import Path
from torch.utils.data import DataLoader

BASE_DIR     = Path(__file__).resolve().parent.parent
LOGS_DIR     = BASE_DIR / 'logs'
RESULTS_DIR  = BASE_DIR / 'results'
CKPT_DIR     = BASE_DIR / 'checkpoints'
SPLITS_DIR   = BASE_DIR / 'splits'
FIGURES_DIR  = BASE_DIR / 'figures'
FIGURES_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
from src.data.dataset import FireDataset
from src.models.fcn   import FCN
from src.models.unet  import UNet

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

SEEDS   = [42, 123, 456, 789, 2024]
MODELS  = ['unet', 'fcn']
COLORS  = {'unet': '#2196F3', 'fcn': '#F44336'}
LABELS  = {'unet': 'U-Net', 'fcn': 'FCN'}

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'figure.dpi': 150,
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_history(model: str, seed: int) -> pd.DataFrame | None:
    path = LOGS_DIR / f"{model}_f32_s{seed}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_summary() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / 'summary.csv')


# ── 1. Curvas de treinamento ─────────────────────────────────────────────────

def plot_training_curves():
    log.info("Gerando curvas de treinamento...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    metrics = [('val_loss', 'Val Loss'), ('val_f1', 'F1-Score (val)')]

    for col, (metric, ylabel) in enumerate(metrics):
        for row, model in enumerate(MODELS):
            ax = axes[row][col]
            histories = []

            for seed in SEEDS:
                df = load_history(model, seed)
                if df is None or metric not in df.columns:
                    continue
                ax.plot(df['epoch'], df[metric], alpha=0.3, color=COLORS[model], linewidth=1)
                histories.append(df.set_index('epoch')[metric])

            if histories:
                combined = pd.concat(histories, axis=1)
                mean_vals = combined.mean(axis=1)
                std_vals  = combined.std(axis=1)
                ax.plot(mean_vals.index, mean_vals.values,
                        color=COLORS[model], linewidth=2.5, label='Média')
                ax.fill_between(mean_vals.index,
                                mean_vals - std_vals,
                                mean_vals + std_vals,
                                alpha=0.15, color=COLORS[model], label='±1 DP')

            ax.set_title(f'{LABELS[model]} — {ylabel}')
            ax.set_xlabel('Época')
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = FIGURES_DIR / 'curvas_treino.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    log.info(f"  Salvo: {path}")


# ── 2. Curvas individuais por seed ────────────────────────────────────────────

def plot_curves_per_seed():
    log.info("Gerando curvas por seed...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    cmap = plt.cm.tab10

    for col, (metric, ylabel) in enumerate([('val_loss', 'Val Loss'), ('val_f1', 'F1-Score (val)')]):
        for row, model in enumerate(MODELS):
            ax = axes[row][col]
            for i, seed in enumerate(SEEDS):
                df = load_history(model, seed)
                if df is None or metric not in df.columns:
                    continue
                ax.plot(df['epoch'], df[metric],
                        color=cmap(i), linewidth=1.8, label=f'seed={seed}')
            ax.set_title(f'{LABELS[model]} — {ylabel} por seed')
            ax.set_xlabel('Época')
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = FIGURES_DIR / 'curvas_seeds.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    log.info(f"  Salvo: {path}")


# ── 3. Boxplot comparativo ────────────────────────────────────────────────────

def plot_boxplot():
    log.info("Gerando boxplot comparativo...")
    df = load_summary()

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    for ax, (metric, ylabel) in zip(axes, [('f1', 'F1-Score'), ('iou', 'IoU')]):
        data  = [df[df['model'] == m][metric].values for m in MODELS]
        bplot = ax.boxplot(data, patch_artist=True, widths=0.4,
                           medianprops=dict(color='black', linewidth=2))
        for patch, model in zip(bplot['boxes'], MODELS):
            patch.set_facecolor(COLORS[model])
            patch.set_alpha(0.7)

        for i, (model, vals) in enumerate(zip(MODELS, data), 1):
            ax.scatter([i] * len(vals), vals, color=COLORS[model],
                       zorder=5, s=40, edgecolors='black', linewidths=0.5)

        ax.set_xticks([1, 2])
        ax.set_xticklabels([LABELS[m] for m in MODELS])
        ax.set_ylabel(ylabel)
        ax.set_title(f'{ylabel} no conjunto de teste (n=5 seeds)')
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_ylim(bottom=max(0, min(d.min() for d in data) - 0.05))

    plt.tight_layout()
    path = FIGURES_DIR / 'comparativo_modelos.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    log.info(f"  Salvo: {path}")


# ── 4. Matriz de confusão ─────────────────────────────────────────────────────

def plot_confusion_matrices():
    log.info("Gerando matrizes de confusão...")
    df  = load_summary()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, model in zip(axes, MODELS):
        rows = df[df['model'] == model]
        tp = rows['tp'].mean()
        fp = rows['fp'].mean()
        fn = rows['fn'].mean()
        tn = rows['tn'].mean()
        total = tp + fp + fn + tn

        cm = np.array([[tn, fp], [fn, tp]])
        cm_pct = cm / total * 100

        im = ax.imshow(cm_pct, cmap='Blues', vmin=0, vmax=100)

        labels = [['VN', 'FP'], ['FN', 'VP']]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = cm_pct[i, j]
                color = 'white' if pct > 50 else 'black'
                ax.text(j, i, f'{labels[i][j]}\n{val:,.0f}\n({pct:.2f}%)',
                        ha='center', va='center', color=color, fontsize=9)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred: Não Fogo', 'Pred: Fogo'])
        ax.set_yticklabels(['Real: Não Fogo', 'Real: Fogo'])
        ax.set_title(f'{LABELS[model]} — Matriz de Confusão\n(média das 5 seeds, conjunto de teste)')
        plt.colorbar(im, ax=ax, label='% pixels')

    plt.tight_layout()
    path = FIGURES_DIR / 'matriz_confusao.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    log.info(f"  Salvo: {path}")


# ── 5. Exemplos visuais de predição ──────────────────────────────────────────

def plot_prediction_examples(n_examples: int = 4):
    log.info("Gerando exemplos visuais de predição...")

    # Usa o melhor checkpoint de cada modelo (seed com maior F1 no teste)
    df = load_summary()
    best_unet = df[df['model'] == 'unet'].sort_values('f1', ascending=False).iloc[0]
    best_fcn  = df[df['model'] == 'fcn' ].sort_values('f1', ascending=False).iloc[0]

    device = torch.device('cpu')

    def load_model(row):
        name  = f"{row['model']}_f{int(row['base_filters'])}_s{int(row['seed'])}_best.pt"
        ckpt  = torch.load(CKPT_DIR / name, map_location='cpu', weights_only=False)
        Cls   = UNet if row['model'] == 'unet' else FCN
        model = Cls(in_channels=10, base_filters=int(row['base_filters']))
        model.load_state_dict(ckpt['model_state'])
        model.eval()
        return model

    unet_model = load_model(best_unet)
    fcn_model  = load_model(best_fcn)

    stats_path = SPLITS_DIR / 'train_stats.json'
    test_ds    = FireDataset(SPLITS_DIR / 'test.csv', stats_path, augment=False)

    # Seleciona patches com pelo menos 100 pixels de fogo para exemplo visual
    test_df    = pd.read_csv(SPLITS_DIR / 'test.csv')
    pos_idx    = test_df[test_df['label'] == 1].index.tolist()
    rng        = np.random.default_rng(42)
    chosen_idx = rng.choice(pos_idx, size=min(n_examples, len(pos_idx)), replace=False)

    fig, axes = plt.subplots(n_examples, 4, figsize=(14, 3.5 * n_examples))
    col_titles = ['RGB Falsa Cor\n(SWIR2-NIR-Red)', 'Máscara Real', 'Pred. U-Net', 'Pred. FCN']

    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, fontsize=10, fontweight='bold')

    for row_i, idx in enumerate(chosen_idx):
        img_tensor, mask_tensor = test_ds[idx]
        img_np   = img_tensor.numpy()    # (10, 256, 256)
        mask_np  = mask_tensor.numpy()[0]  # (256, 256)

        # Falsa cor: SWIR2 (6), NIR (4), Red (3)
        def norm_band(b):
            b = b - b.min()
            return b / (b.max() + 1e-8)

        rgb = np.stack([norm_band(img_np[6]),
                        norm_band(img_np[4]),
                        norm_band(img_np[3])], axis=-1)

        with torch.no_grad():
            inp  = img_tensor.unsqueeze(0)
            pred_unet = (torch.sigmoid(unet_model(inp)) >= 0.5).float().squeeze().numpy()
            pred_fcn  = (torch.sigmoid(fcn_model(inp)) >= 0.5).float().squeeze().numpy()

        axes[row_i][0].imshow(np.clip(rgb, 0, 1))
        axes[row_i][1].imshow(mask_np, cmap='hot', vmin=0, vmax=1)
        axes[row_i][2].imshow(pred_unet, cmap='hot', vmin=0, vmax=1)
        axes[row_i][3].imshow(pred_fcn,  cmap='hot', vmin=0, vmax=1)

        for ax in axes[row_i]:
            ax.axis('off')

    # Legenda
    patch_fire    = mpatches.Patch(color='yellow', label='Fogo')
    patch_no_fire = mpatches.Patch(color='black',  label='Não fogo')
    fig.legend(handles=[patch_fire, patch_no_fire],
               loc='lower center', ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.01))

    plt.suptitle('Exemplos de predição no conjunto de teste', fontsize=13, y=1.01)
    plt.tight_layout()
    path = FIGURES_DIR / 'exemplos_predicao.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    log.info(f"  Salvo: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("Gerando visualizações do TCC2")
    log.info("=" * 60)

    plot_training_curves()
    plot_curves_per_seed()
    plot_boxplot()
    plot_confusion_matrices()
    plot_prediction_examples()

    log.info("\nTodas as figuras salvas em: figures/")
    log.info("Arquivos gerados:")
    for f in sorted(FIGURES_DIR.glob("*.png")):
        log.info(f"  {f.name}")


if __name__ == '__main__':
    main()
