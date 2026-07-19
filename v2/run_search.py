"""
Busca de hiperparâmetros v2 — testa combinações de loss e alpha com seed=42.
Objetivo: encontrar a configuração que maximiza F1 e recall no conjunto de validação.

Configurações testadas:
  loss             alpha
  focal_dice       0.3, 0.4, 0.5
  weighted_bce_dice 0.3, 0.4, 0.5
  bce_dice         0.3  (mais Dice que o original 0.5)

Uso:
  python v2/run_search.py
  python v2/run_search.py --model fcn
  python v2/run_search.py --quick   # só focal_dice com alphas
"""

import subprocess, sys, time, json, argparse
import pandas as pd
from pathlib import Path
from datetime import datetime

BASE_DIR    = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results_v2'
RESULTS_DIR.mkdir(exist_ok=True)

SEARCH_CONFIGS = [
    dict(loss='focal_dice',        alpha=0.3),
    dict(loss='focal_dice',        alpha=0.4),
    dict(loss='focal_dice',        alpha=0.5),
    dict(loss='weighted_bce_dice', alpha=0.3),
    dict(loss='weighted_bce_dice', alpha=0.4),
    dict(loss='weighted_bce_dice', alpha=0.5),
    dict(loss='bce_dice',          alpha=0.3),
]

QUICK_CONFIGS = [
    dict(loss='focal_dice',        alpha=0.3),
    dict(loss='focal_dice',        alpha=0.4),
    dict(loss='weighted_bce_dice', alpha=0.3),
]


def hms(s):
    h, r = divmod(int(s), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run_config(model, cfg, seed=42, epochs=100, batch_size=16, device='directml'):
    alpha_str = str(cfg['alpha']).replace('.', '')
    name      = f"{model}_f32_s{seed}_{cfg['loss']}_a{alpha_str}"

    cmd = [
        sys.executable, 'v2/src/train.py',
        '--model',        model,
        '--base-filters', '32',
        '--seed',         str(seed),
        '--loss',         cfg['loss'],
        '--alpha',        str(cfg['alpha']),
        '--epochs',       str(epochs),
        '--batch-size',   str(batch_size),
        '--device',       device,
    ]

    print(f"\n{'─'*65}")
    print(f"  {name}  |  {datetime.now():%H:%M:%S}")
    print(f"{'─'*65}")

    t0  = time.time()
    ret = subprocess.run(cmd, cwd=str(BASE_DIR)).returncode
    elapsed = time.time() - t0

    status = 'ok' if ret == 0 else f'erro({ret})'
    print(f"\n  → {name}  {status}  {hms(elapsed)}")

    # Lê val_f1, val_recall do melhor epoch no CSV
    csv = BASE_DIR / 'logs_v2' / f"{name}.csv"
    result = dict(name=name, model=model, **cfg, seed=seed,
                  status=status, elapsed_hms=hms(elapsed))
    if csv.exists():
        df = pd.read_csv(csv)
        best = df.loc[df['val_loss'].idxmin()]
        result.update({
            'best_epoch'   : int(best['epoch']),
            'val_loss'     : round(float(best['val_loss']),    4),
            'val_f1'       : round(float(best['val_f1']),      4),
            'val_iou'      : round(float(best['val_iou']),     4),
            'val_precision': round(float(best['val_precision']),4),
            'val_recall'   : round(float(best['val_recall']),  4),
        })
    return result


def print_ranking(results):
    valid = [r for r in results if 'val_f1' in r]
    if not valid:
        return
    valid.sort(key=lambda x: x['val_f1'], reverse=True)

    print(f"\n{'='*75}")
    print("  RANKING POR VAL F1")
    print(f"{'='*75}")
    print(f"  {'Config':<38} {'F1':>6}  {'IoU':>6}  {'Rec':>6}  {'Prec':>6}  {'Época':>5}")
    print(f"  {'-'*72}")
    for r in valid:
        name = f"{r['loss']} a={r['alpha']}"
        print(f"  {name:<38} {r['val_f1']:>6.4f}  {r['val_iou']:>6.4f}  "
              f"{r['val_recall']:>6.4f}  {r['val_precision']:>6.4f}  {r['best_epoch']:>5}")
    print(f"{'='*75}")
    print(f"\n  Melhor: {valid[0]['loss']}  alpha={valid[0]['alpha']}  "
          f"F1={valid[0]['val_f1']}  Recall={valid[0]['val_recall']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',   type=str, default='all', choices=['unet', 'fcn', 'all'])
    parser.add_argument('--quick',   action='store_true', help='Roda só 3 configs')
    parser.add_argument('--device',  type=str, default='directml', choices=['directml', 'cpu'])
    parser.add_argument('--epochs',  type=int, default=100)
    args = parser.parse_args()

    configs = QUICK_CONFIGS if args.quick else SEARCH_CONFIGS
    models  = ['unet', 'fcn'] if args.model == 'all' else [args.model]

    print("=" * 65)
    print(f"  Busca de hiperparâmetros v2  |  {datetime.now():%d/%m %H:%M}")
    print(f"  Modelos: {models}  |  Configs: {len(configs)}  |  seed=42")
    print("=" * 65)

    results = []
    t_total = time.time()

    for model in models:
        print(f"\n{'='*65}")
        print(f"  Modelo: {model.upper()}")
        print(f"{'='*65}")
        for cfg in configs:
            r = run_config(model, cfg, seed=42, epochs=args.epochs, device=args.device)
            results.append(r)
            print_ranking([x for x in results if x['model'] == model])

    # Salvar resultados completos
    df   = pd.DataFrame(results)
    path = RESULTS_DIR / 'search_all.csv'
    df.to_csv(path, index=False)

    # Salvar melhor config por modelo (usada pelo run_all.py --auto)
    for model in models:
        valid = [r for r in results if r['model'] == model and 'val_f1' in r]
        if valid:
            best      = max(valid, key=lambda x: x['val_f1'])
            best_path = RESULTS_DIR / f"search_{model}_best.json"
            with open(best_path, 'w') as f:
                json.dump(best, f, indent=2)
            print(f"\n  [{model.upper()}] Melhor: loss={best['loss']}  alpha={best['alpha']}  "
                  f"F1={best['val_f1']}  Recall={best['val_recall']}")

    print(f"\n  Tempo total: {hms(time.time()-t_total)}")
    print(f"  Resultados: {path}")


if __name__ == '__main__':
    main()
