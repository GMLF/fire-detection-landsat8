import glob, os, numpy as np, rasterio

DATASET = r'd:\tcc2\dataset'

# Configuração: (nome, pasta autores, pasta custom, label autor, label custom)
comparisons = [
    ('Schroeder',    'masks/patches',       'masks_custom/patches',       'Schroeder',    'Schroeder'),
    ('Kumar-Roy',    'masks/patches',       'masks_custom/patches',       'Kumar-Roy',    'Kumar-Roy'),
    ('Murphy',       'masks/patches',       'masks_custom/patches',       'Murphy',       'Murphy'),
    ('Intersection', 'masks/intersection',  'masks_custom/intersection',  'intersection', 'Intersection'),
    ('Voting',       'masks/voting',        'masks_custom/voting',        'voting',       'Voting'),
]

print(f'{"Algoritmo":<15} {"Pares":<15} {"Acurácia":<10} {"Precision":<10} {"Recall":<10} {"F1-Score":<10} {"IoU":<10}')
print('-' * 80)

for name, author_rel, custom_rel, author_label, custom_label in comparisons:
    author_dir = os.path.join(DATASET, author_rel)
    custom_dir = os.path.join(DATASET, custom_rel)

    author_masks = glob.glob(os.path.join(author_dir, f'*{author_label}*.tif'))

    tp, fp, fn, tn, matches = 0, 0, 0, 0, 0

    for author_path in author_masks:
        aname = os.path.basename(author_path).replace('.tif', '')

        # Autor: LC08..._RT_<label>_p00487
        # Custom: LC08..._RT_p00487_<Label>
        parts = aname.split(f'_{author_label}_')
        if len(parts) != 2:
            continue
        prefix, patch_id = parts[0], parts[1]
        custom_name = f'{prefix}_{patch_id}_{custom_label}.tif'
        custom_path = os.path.join(custom_dir, custom_name)

        if os.path.exists(custom_path):
            matches += 1
            with rasterio.open(author_path) as src:
                a = (src.read(1) >= 1).astype(int)
            with rasterio.open(custom_path) as src:
                c = (src.read(1) >= 1).astype(int)
            tp += np.sum((c == 1) & (a == 1))
            fp += np.sum((c == 1) & (a == 0))
            fn += np.sum((c == 0) & (a == 1))
            tn += np.sum((c == 0) & (a == 0))

    total = tp + fp + fn + tn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
    acc = (tp + tn) / total if total > 0 else 0

    print(f'{name:<15} {matches}/{len(author_masks):<13} {acc:<10.4f} {prec:<10.4f} {rec:<10.4f} {f1:<10.4f} {iou:<10.4f}')
