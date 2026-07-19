"""
Análise comparativa 4-way: FCN+padrão, UNet+padrão, FCN+bce, UNet+bce.

Gera:
  results_v2/4way_metrics.csv       — métricas por seed e config
  results_v2/4way_iou_imagem.csv    — IoU por imagem (todas as configs)
  results_v2/4way_wilcoxon.json     — Wilcoxon pareado (6 pares)
  figures/4way_boxplot.png          — boxplots F1/IoU por config
  figures/4way_iou_imagem.png       — distribuição IoU por imagem
  figures/4way_exemplos.png         — RGB | máscara real | 4 preds
  figures/4way_matriz_confusao.png  — matrizes de confusão (4 configs)
  figures/4way_ranking.png          — tabela de ranking com média ± dp

Uso:
  python src/analise_4way.py
  python src/analise_4way.py --device directml
  python src/analise_4way.py --skip-eval   # só gera figuras (requer CSV já salvo)
"""

import sys, json, argparse, logging
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from itertools import combinations
from scipy import stats as scipy_stats

BASE_DIR    = Path(__file__).resolve().parent.parent
SPLITS_DIR  = BASE_DIR / 'splits'
CKPT_V1     = BASE_DIR / 'checkpoints'
CKPT_V2     = BASE_DIR / 'checkpoints_v2'
RESULTS_DIR = BASE_DIR / 'results_v2'
FIGURES_DIR = BASE_DIR / 'figures'
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE_DIR))
from src.data.dataset  import FireDataset
from src.models.fcn    import FCN
from src.models.unet   import UNet
from src.models.losses import BCEDiceLoss
from v2.src.losses     import FocalDiceLoss, WeightedBCEDiceLoss

logging.basicConfig(level=logging.INFO,
                    format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

SEEDS = [42, 123, 456, 789, 2024]

# Definição das 4 configurações
CONFIGS = {
    'FCN+padrão': {
        'model':      'fcn',
        'ckpt_dir':   CKPT_V1,
        'ckpt_tmpl':  'fcn_f32_s{seed}_best.pt',
        'loss_fn':    lambda: BCEDiceLoss(alpha=0.5),
        'color':      '#E53935',
        'label':      'FCN\n(BCEDice)',
    },
    'UNet+padrão': {
        'model':      'unet',
        'ckpt_dir':   CKPT_V1,
        'ckpt_tmpl':  'unet_f32_s{seed}_best.pt',
        'loss_fn':    lambda: BCEDiceLoss(alpha=0.5),
        'color':      '#1E88E5',
        'label':      'UNet\n(BCEDice)',
    },
    'FCN+bce': {
        'model':      'fcn',
        'ckpt_dir':   CKPT_V2,
        'ckpt_tmpl':  'fcn_f32_s{seed}_focal_dice_a05_best.pt',
        'loss_fn':    lambda: FocalDiceLoss(alpha=0.5),
        'color':      '#FB8C00',
        'label':      'FCN\n(FocalDice)',
    },
    'UNet+bce': {
        'model':      'unet',
        'ckpt_dir':   CKPT_V2,
        'ckpt_tmpl':  'unet_f32_s{seed}_weighted_bce_dice_a04_best.pt',
        'loss_fn':    lambda: WeightedBCEDiceLoss(alpha=0.4),
        'color':      '#43A047',
        'label':      'UNet\n(WeightedBCE)',
    },
}

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'figure.dpi': 200,
})


# ── Métricas ──────────────────────────────────────────────────────────────────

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
    return dict(f1=f1, iou=iou, accuracy=accuracy,
                precision=precision, recall=recall,
                tp=tp, fp=fp, fn=fn, tn=tn)


def iou_per_image(logits, targets, threshold=0.5):
    """Retorna lista de IoU por patch individual."""
    preds = (torch.sigmoid(logits) >= threshold).float()
    ious  = []
    for pred, tgt in zip(preds, targets):
        p = pred.view(-1)
        t = tgt.view(-1)
        tp = (p * t).sum().item()
        fp = (p * (1 - t)).sum().item()
        fn = ((1 - p) * t).sum().item()
        denom = tp + fp + fn
        ious.append(tp / (denom + 1e-8) if denom > 0 else float('nan'))
    return ious


# ── Avaliação ─────────────────────────────────────────────────────────────────

def load_model(cfg_name, seed, device):
    cfg  = CONFIGS[cfg_name]
    path = cfg['ckpt_dir'] / cfg['ckpt_tmpl'].format(seed=seed)
    if not path.exists():
        log.warning(f"  Checkpoint não encontrado: {path}")
        return None, None
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    Cls  = UNet if cfg['model'] == 'unet' else FCN
    model = Cls(in_channels=10, base_filters=32)
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    return model, ckpt


def evaluate_all(device):
    test_ds = FireDataset(SPLITS_DIR / 'test.csv',
                          SPLITS_DIR / 'train_stats.json', augment=False)
    loader  = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    metrics_rows  = []
    iou_img_rows  = []

    for cfg_name, cfg in CONFIGS.items():
        log.info(f"\n{'─'*60}")
        log.info(f"Config: {cfg_name}")
        log.info(f"{'─'*60}")

        for seed in SEEDS:
            model, ckpt = load_model(cfg_name, seed, device)
            if model is None:
                continue
            criterion = cfg['loss_fn']()

            total_loss, all_logits, all_targets = 0.0, [], []
            with torch.no_grad():
                for imgs, masks in tqdm(loader,
                                        desc=f"  {cfg_name} s={seed}",
                                        leave=False, dynamic_ncols=True):
                    imgs, masks = imgs.to(device), masks.to(device)
                    logits = model(imgs)
                    total_loss += criterion(logits, masks).item() * imgs.size(0)
                    all_logits.append(logits.detach().cpu())
                    all_targets.append(masks.detach().cpu())

            all_logits  = torch.cat(all_logits)
            all_targets = torch.cat(all_targets)
            m = compute_metrics(all_logits, all_targets)
            m.update(config=cfg_name, seed=seed,
                     test_loss=total_loss / len(test_ds),
                     val_loss=ckpt.get('val_loss', -1),
                     best_epoch=ckpt.get('epoch', -1))
            metrics_rows.append(m)

            # IoU por imagem
            per_iou = iou_per_image(all_logits, all_targets)
            for img_idx, iou_val in enumerate(per_iou):
                iou_img_rows.append(dict(config=cfg_name, seed=seed,
                                         img_idx=img_idx, iou=iou_val))

            log.info(f"  seed={seed}  F1={m['f1']:.4f}  IoU={m['iou']:.4f}  "
                     f"Prec={m['precision']:.4f}  Rec={m['recall']:.4f}")

    df_metrics = pd.DataFrame(metrics_rows)
    df_iou     = pd.DataFrame(iou_img_rows)
    df_metrics.to_csv(RESULTS_DIR / '4way_metrics.csv', index=False)
    df_iou.to_csv(RESULTS_DIR / '4way_iou_imagem.csv', index=False)
    log.info(f"\nMétricas salvas em results_v2/4way_metrics.csv")
    log.info(f"IoU por imagem salvo em results_v2/4way_iou_imagem.csv")
    return df_metrics, df_iou


# ── Wilcoxon pairwise ─────────────────────────────────────────────────────────

def run_wilcoxon(df_metrics):
    configs = list(CONFIGS.keys())
    pairs   = list(combinations(configs, 2))
    results = []

    log.info(f"\n{'='*65}")
    log.info("  WILCOXON PAREADO (F1, n=5 seeds por config)")
    log.info(f"{'='*65}")
    log.info(f"  {'Par':<40} {'W':>8}  {'p-valor':>9}  Sig?")
    log.info(f"  {'-'*62}")

    for a, b in pairs:
        f1_a = df_metrics[df_metrics['config'] == a].sort_values('seed')['f1'].values
        f1_b = df_metrics[df_metrics['config'] == b].sort_values('seed')['f1'].values
        if len(f1_a) < 2 or len(f1_b) < 2:
            continue
        try:
            stat, pval = scipy_stats.wilcoxon(f1_a, f1_b, alternative='two-sided')
        except ValueError:
            stat, pval = 0.0, 1.0
        sig  = '*' if pval < 0.05 else ' '
        row  = dict(config_a=a, config_b=b,
                    mean_a=float(f1_a.mean()), std_a=float(f1_a.std()),
                    mean_b=float(f1_b.mean()), std_b=float(f1_b.std()),
                    W=float(stat), p_value=float(pval),
                    significant=bool(pval < 0.05))
        results.append(row)
        label = f"{a} vs {b}"
        log.info(f"  {label:<40} {stat:>8.1f}  {pval:>9.4f}  {sig}")

    path = RESULTS_DIR / '4way_wilcoxon.json'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log.info(f"\nWilcoxon salvo em: {path}")
    return results


# ── Figuras ───────────────────────────────────────────────────────────────────

def _draw_boxplot(ax, df_metrics, cfg_names, labels, colors, metric, ylabel):
    data = [df_metrics[df_metrics['config'] == c][metric].values for c in cfg_names]
    bp   = ax.boxplot(data, patch_artist=True, widths=0.5,
                      medianprops=dict(color='black', linewidth=2))
    for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for i, (col, vals) in enumerate(zip(colors, data), 1):
        ax.scatter([i]*len(vals), vals, color=col, zorder=5,
                   s=60, edgecolors='black', linewidths=0.7)
    ax.set_xticks(range(1, len(cfg_names)+1))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f'{ylabel} no conjunto de teste (5 sementes por configuração)')
    ax.grid(True, axis='y', alpha=0.3)
    ymin = max(0, min(v.min() for v in data) - 0.03)
    ax.set_ylim(bottom=ymin)


def plot_boxplot(df_metrics):
    log.info("Gerando boxplots F1 e IoU (figuras separadas)...")
    cfg_names = list(CONFIGS.keys())
    labels    = [CONFIGS[c]['label'] for c in cfg_names]
    colors    = [CONFIGS[c]['color'] for c in cfg_names]

    for metric, ylabel, fname in [
        ('f1',  'F1-Score',      '4way_boxplot_f1.png'),
        ('iou', 'IoU (Jaccard)', '4way_boxplot_iou.png'),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        _draw_boxplot(ax, df_metrics, cfg_names, labels, colors, metric, ylabel)
        plt.tight_layout()
        path = FIGURES_DIR / fname
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        log.info(f"  Salvo: {path}")


def plot_iou_por_imagem(df_iou):
    log.info("Gerando distribuição IoU por imagem (violino + boxplot)...")
    cfg_names = list(CONFIGS.keys())
    colors    = [CONFIGS[c]['color'] for c in cfg_names]
    labels    = [CONFIGS[c]['label'].replace('\n', ' ') for c in cfg_names]

    # Usa a média de IoU por imagem entre seeds para cada config
    # (patches em que tp=fp=fn=0 têm IoU indefinido — 0/0 — e já chegam como NaN)
    df_mean = (df_iou.dropna(subset=['iou'])
                     .groupby(['config', 'img_idx'])['iou']
                     .mean()
                     .reset_index())

    data = [df_mean[df_mean['config'] == cfg]['iou'].values for cfg in cfg_names]

    fig, ax = plt.subplots(figsize=(11, 7))
    positions = np.arange(1, len(cfg_names) + 1)

    parts = ax.violinplot(data, positions=positions, showmeans=False,
                          showmedians=False, showextrema=False, widths=0.8)
    for pc, col in zip(parts['bodies'], colors):
        pc.set_facecolor(col)
        pc.set_alpha(0.55)
        pc.set_edgecolor('black')
        pc.set_linewidth(0.8)

    ax.boxplot(data, positions=positions, widths=0.12, patch_artist=True,
               showfliers=False, medianprops=dict(color='black', linewidth=1.8),
               boxprops=dict(facecolor='white', edgecolor='black', linewidth=1.0),
               whiskerprops=dict(color='black', linewidth=1.0),
               capprops=dict(color='black', linewidth=1.0))

    # A suavização do KDE do violino tende a borrar o acúmulo de patches com IoU ~ 0;
    # anota-se a fração exata para preservar essa informação.
    for pos, vals in zip(positions, data):
        frac_zero = float(np.mean(vals <= 1e-8))
        ax.annotate(f'{frac_zero:.0%} com IoU $\\approx$ 0\n(n={len(vals)})',
                    xy=(pos, 0.02), ha='center', va='bottom', fontsize=9.5,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='gray', alpha=0.85))

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('IoU por imagem (média entre sementes)', fontsize=13)
    ax.set_ylim(-0.03, 1.05)
    ax.tick_params(axis='y', labelsize=12)
    ax.grid(True, axis='y', alpha=0.25)
    ax.set_title('Distribuição do IoU por imagem no conjunto de teste\n'
                 '(violino + boxplot; apenas patches com IoU definido, isto é, '
                 'com $TP+FP+FN > 0$)', fontsize=13)

    plt.tight_layout()
    path = FIGURES_DIR / '4way_iou_imagem.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    log.info(f"  Salvo: {path}")


def plot_confusion_matrices(df_metrics):
    log.info("Gerando matrizes de confusão (uma figura por configuração)...")
    slug = {
        'FCN+padrão':  'fcn_padrao',
        'UNet+padrão': 'unet_padrao',
        'FCN+bce':     'fcn_bce',
        'UNet+bce':    'unet_bce',
    }
    for cfg in CONFIGS:
        rows = df_metrics[df_metrics['config'] == cfg]
        tp = rows['tp'].mean(); fp = rows['fp'].mean()
        fn = rows['fn'].mean(); tn = rows['tn'].mean()
        cm = np.array([[tn, fp], [fn, tp]])
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm  = cm / (row_sums + 1e-8) * 100

        fig, ax = plt.subplots(figsize=(5, 4.5))
        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=100)
        lbls = [['VN', 'FP'], ['FN', 'VP']]
        for i in range(2):
            for j in range(2):
                color = 'white' if cm_norm[i, j] > 55 else 'black'
                ax.text(j, i,
                        f"{lbls[i][j]}\n{cm[i,j]:,.0f}\n({cm_norm[i,j]:.1f}%)",
                        ha='center', va='center', color=color, fontsize=11)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred:\nNão-Fogo', 'Pred:\nFogo'], fontsize=10)
        ax.set_yticklabels(['Real:\nNão-Fogo', 'Real:\nFogo'], fontsize=10)
        ax.set_title(CONFIGS[cfg]['label'].replace('\n', ' ') +
                     ' (média 5 sementes)', fontsize=11)
        plt.colorbar(im, ax=ax, label='% por classe real', shrink=0.9)
        plt.tight_layout()
        path = FIGURES_DIR / f'4way_cm_{slug[cfg]}.png'
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        log.info(f"  Salvo: {path}")


def plot_ranking(df_metrics):
    log.info("Gerando tabela de ranking...")
    cfg_names = list(CONFIGS.keys())
    metrics_show = ['f1', 'iou', 'precision', 'recall']
    labels_show  = ['F1-Score', 'IoU', 'Precisão', 'Recall']

    rows = []
    for cfg in cfg_names:
        grp = df_metrics[df_metrics['config'] == cfg]
        row = {'Config': cfg}
        for m, l in zip(metrics_show, labels_show):
            row[l] = f"{grp[m].mean():.4f} ± {grp[m].std():.4f}"
        row['_f1_mean'] = grp['f1'].mean()
        rows.append(row)

    df_rank = (pd.DataFrame(rows)
               .sort_values('_f1_mean', ascending=False)
               .reset_index(drop=True))
    df_rank.insert(0, 'Rank', range(1, len(df_rank)+1))
    df_rank = df_rank.drop(columns=['_f1_mean'])

    fig, ax = plt.subplots(figsize=(11, 2.2 + 0.45*len(df_rank)))
    ax.axis('off')
    cols = ['Rank', 'Config'] + labels_show
    cell_text = df_rank[cols].values.tolist()
    col_widths = [0.05, 0.25] + [0.175]*len(labels_show)
    tbl = ax.table(cellText=cell_text,
                   colLabels=cols,
                   cellLoc='center', loc='center',
                   colWidths=col_widths)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#37474F')
            cell.set_text_props(color='white', fontweight='bold')
        elif r == 1:
            cell.set_facecolor('#E8F5E9')
        else:
            cell.set_facecolor('#FAFAFA' if r % 2 == 0 else 'white')

    plt.title('Ranking das configurações: métricas no conjunto de teste (média ± dp, n=5 sementes)',
              fontsize=11, pad=10)
    plt.tight_layout()
    path = FIGURES_DIR / '4way_ranking.png'
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    log.info(f"  Salvo: {path}")


def _fire_bbox(mask_np, pad=30):
    """Retorna bounding box com padding ao redor dos pixels de fogo."""
    rows = np.any(mask_np > 0, axis=1)
    cols = np.any(mask_np > 0, axis=0)
    if not rows.any():
        return 0, mask_np.shape[0], 0, mask_np.shape[1]
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    H, W = mask_np.shape
    r0 = max(0, r0 - pad); r1 = min(H, r1 + pad)
    c0 = max(0, c0 - pad); c1 = min(W, c1 + pad)
    # garante tamanho mínimo de 64x64
    if (r1 - r0) < 64:
        mid = (r0 + r1) // 2
        r0, r1 = max(0, mid-32), min(H, mid+32)
    if (c1 - c0) < 64:
        mid = (c0 + c1) // 2
        c0, c1 = max(0, mid-32), min(W, mid+32)
    return r0, r1, c0, c1


def plot_exemplos(device, n_examples=4):
    log.info("Gerando exemplos visuais (uma figura por patch)...")

    try:
        import rasterio
        has_rasterio = True
    except ImportError:
        has_rasterio = False

    test_ds = FireDataset(SPLITS_DIR / 'test.csv',
                          SPLITS_DIR / 'train_stats.json', augment=False)
    test_df = pd.read_csv(SPLITS_DIR / 'test.csv')
    fire_df = test_df[test_df['label'] == 1].copy()

    # Seleciona os N patches com mais pixels de fogo para que o fogo seja visível
    if has_rasterio:
        counts = []
        for idx, row in fire_df.iterrows():
            try:
                with rasterio.open(row['mask_path']) as src:
                    counts.append((idx, int((src.read(1) > 0).sum())))
            except Exception:
                counts.append((idx, 0))
        counts.sort(key=lambda x: -x[1])
        chosen = [c[0] for c in counts[:n_examples]]
        log.info(f"  Patches selecionados por contagem de fogo: "
                 f"{[c[1] for c in counts[:n_examples]]} pixels")
    else:
        rng    = np.random.default_rng(42)
        chosen = list(rng.choice(fire_df.index.tolist(),
                                 size=min(n_examples, len(fire_df)), replace=False))

    # Carrega seed=42 de cada config
    models = {}
    for cfg_name in CONFIGS:
        model, _ = load_model(cfg_name, seed=42, device=device)
        if model is not None:
            models[cfg_name] = model

    cfg_names = [c for c in CONFIGS if c in models]

    def norm_band(b):
        b = b - b.min()
        return b / (b.max() + 1e-8)

    col_titles = ['Falsa Cor\n(SWIR2-NIR-Red)', 'Máscara\nEsperada'] + \
                 [CONFIGS[c]['label'] for c in cfg_names]
    n_cols = len(col_titles)

    p_fire    = mpatches.Patch(color='yellow', label='Fogo (positivo)')
    p_no_fire = mpatches.Patch(color='black',  label='Não-fogo (negativo)')
    p_box     = mpatches.Patch(edgecolor='cyan', facecolor='none',
                                label='Região ampliada', linewidth=1.5)

    for ex_i, idx in enumerate(chosen):
        img_t, mask_t = test_ds[idx]
        img_np  = img_t.numpy()
        mask_np = mask_t.numpy()[0]

        rgb = np.stack([norm_band(img_np[6]),
                        norm_band(img_np[4]),
                        norm_band(img_np[3])], axis=-1)
        rgb = np.clip(rgb, 0, 1)

        preds = {}
        for cfg_name in cfg_names:
            with torch.no_grad():
                inp = img_t.unsqueeze(0).to(device)
                p   = (torch.sigmoid(models[cfg_name](inp)) >= 0.5).float()
                preds[cfg_name] = p.squeeze().cpu().numpy()

        r0, r1, c0, c1 = _fire_bbox(mask_np, pad=30)
        n_fire = int(mask_np.sum())

        # Uma figura por patch: 2 linhas (imagem completa + zoom)
        fig, axes = plt.subplots(2, n_cols, figsize=(3.5 * n_cols, 3.5 * 2))

        for ax, title in zip(axes[0], col_titles):
            ax.set_title(title, fontsize=10, fontweight='bold')

        # Linha completa
        axes[0][0].imshow(rgb)
        axes[0][1].imshow(mask_np, cmap='hot', vmin=0, vmax=1)
        axes[0][0].set_ylabel(f'Patch #{idx}\n({n_fire} px fogo)', fontsize=9)

        for col_i, cfg_name in enumerate(cfg_names, start=2):
            pred_np = preds[cfg_name]
            tp = (pred_np * mask_np).sum()
            fp = (pred_np * (1-mask_np)).sum()
            fn = ((1-pred_np) * mask_np).sum()
            iou_val = tp / (tp+fp+fn+1e-8)
            axes[0][col_i].imshow(pred_np, cmap='hot', vmin=0, vmax=1)
            axes[0][col_i].set_xlabel(f'IoU={iou_val:.3f}', fontsize=9)

        # Retângulo de zoom
        import matplotlib.patches as patches_mpl
        for col_i in range(n_cols):
            rect = patches_mpl.Rectangle((c0, r0), c1-c0, r1-r0,
                                         linewidth=1.5, edgecolor='cyan',
                                         facecolor='none')
            axes[0][col_i].add_patch(rect)

        # Linha de zoom
        axes[1][0].imshow(rgb[r0:r1, c0:c1])
        axes[1][0].set_ylabel('Zoom', fontsize=9)
        axes[1][1].imshow(mask_np[r0:r1, c0:c1], cmap='hot', vmin=0, vmax=1)

        for col_i, cfg_name in enumerate(cfg_names, start=2):
            axes[1][col_i].imshow(preds[cfg_name][r0:r1, c0:c1],
                                   cmap='hot', vmin=0, vmax=1)

        for row in range(2):
            for ax in axes[row]:
                ax.axis('off')
            axes[row][0].axis('on')
            axes[row][0].set_xticks([]); axes[row][0].set_yticks([])

        fig.legend(handles=[p_fire, p_no_fire, p_box],
                   loc='lower center', ncol=3, fontsize=9,
                   bbox_to_anchor=(0.5, -0.01))
        plt.suptitle(f'Patch {ex_i+1}: máscara esperada vs. predição '
                     f'(semente=42, linha inferior = zoom)',
                     fontsize=11)
        plt.tight_layout()
        path = FIGURES_DIR / f'4way_exemplo_{ex_i+1}.png'
        plt.savefig(path, bbox_inches='tight')
        plt.close()
        log.info(f"  Salvo: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',    type=str, default='cpu',
                        choices=['directml', 'cpu'])
    parser.add_argument('--skip-eval', action='store_true',
                        help='Pula avaliação e usa CSVs já salvos')
    args = parser.parse_args()

    if args.device == 'directml':
        import torch_directml
        device = torch_directml.device()
    else:
        device = torch.device('cpu')
    log.info(f"Dispositivo: {device}")

    if args.skip_eval:
        log.info("Pulando avaliação — carregando CSVs salvos...")
        df_metrics = pd.read_csv(RESULTS_DIR / '4way_metrics.csv')
        df_iou     = pd.read_csv(RESULTS_DIR / '4way_iou_imagem.csv')
    else:
        df_metrics, df_iou = evaluate_all(device)

    # Wilcoxon
    wilcoxon_results = run_wilcoxon(df_metrics)

    # Sumário no terminal
    log.info(f"\n{'='*65}")
    log.info("  RANKING — média ± dp (n=5 seeds por config)")
    log.info(f"{'='*65}")
    log.info(f"  {'Config':<18} {'F1':>10}  {'IoU':>10}  {'Prec':>10}  {'Rec':>10}")
    log.info(f"  {'-'*62}")
    agg = (df_metrics.groupby('config')[['f1','iou','precision','recall']]
                     .agg(['mean','std']))
    agg.columns = ['_'.join(c) for c in agg.columns]
    agg = agg.sort_values('f1_mean', ascending=False)
    for cfg, row in agg.iterrows():
        log.info(f"  {cfg:<18} "
                 f"{row['f1_mean']:>6.4f}±{row['f1_std']:>.4f}  "
                 f"{row['iou_mean']:>6.4f}±{row['iou_std']:>.4f}  "
                 f"{row['precision_mean']:>6.4f}±{row['precision_std']:>.4f}  "
                 f"{row['recall_mean']:>6.4f}±{row['recall_std']:>.4f}")

    # Figuras
    log.info("\nGerando figuras...")
    plot_boxplot(df_metrics)
    plot_iou_por_imagem(df_iou)
    plot_confusion_matrices(df_metrics)
    plot_ranking(df_metrics)
    plot_exemplos(device)

    log.info("\nFiguras geradas em figures/")
    for p in sorted(FIGURES_DIR.glob('4way_*.png')):
        log.info(f"  {p.name}")


if __name__ == '__main__':
    main()
