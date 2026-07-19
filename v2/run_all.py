"""
Treina todos os seeds com a melhor config encontrada pelo run_search.py.

Uso (após identificar melhor config):
  python v2/run_all.py --loss focal_dice --alpha 0.4
  python v2/run_all.py --loss focal_dice --alpha 0.4 --model fcn

Ou lê automaticamente do arquivo search_best.json:
  python v2/run_all.py --auto
"""

import subprocess, sys, time, argparse, json
import pandas as pd
from pathlib import Path
from datetime import datetime

BASE_DIR    = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results_v2'

SEEDS  = [42, 123, 456, 789, 2024]
MODELS = ['unet', 'fcn']


def hms(s):
    h, r = divmod(int(s), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def run(model, seed, loss, alpha, epochs, device):
    cmd = [
        sys.executable, 'v2/src/train.py',
        '--model',        model,
        '--base-filters', '32',
        '--seed',         str(seed),
        '--loss',         loss,
        '--alpha',        str(alpha),
        '--epochs',       str(epochs),
        '--device',       device,
    ]
    alpha_str = str(alpha).replace('.', '')
    name = f"{model}_f32_s{seed}_{loss}_a{alpha_str}"
    print(f"\n{'─'*65}")
    print(f"[{model} seed={seed}]  {name}  |  {datetime.now():%H:%M:%S}")
    print(f"{'─'*65}")
    t0  = time.time()
    ret = subprocess.run(cmd, cwd=str(BASE_DIR)).returncode
    return name, 'ok' if ret == 0 else f'erro({ret})', time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--loss',    type=str,   default=None)
    parser.add_argument('--alpha',   type=float, default=None)
    parser.add_argument('--model',   type=str,   default='all', choices=['unet', 'fcn', 'all'])
    parser.add_argument('--auto',    action='store_true',
                        help='Lê melhor config de results_v2/search_unet_best.json')
    parser.add_argument('--epochs',  type=int,   default=100)
    parser.add_argument('--device',  type=str,   default='directml', choices=['directml', 'cpu'])
    args = parser.parse_args()

    models = MODELS if args.model == 'all' else [args.model]

    # Monta config por modelo
    model_configs = {}
    if args.auto:
        for model in models:
            best_file = RESULTS_DIR / f'search_{model}_best.json'
            if not best_file.exists():
                print(f"Arquivo search_{model}_best.json não encontrado. Rode run_search.py primeiro.")
                sys.exit(1)
            with open(best_file) as f:
                best = json.load(f)
            model_configs[model] = dict(loss=best['loss'], alpha=best['alpha'])
            print(f"  [{model.upper()}] Config carregada: loss={best['loss']}  alpha={best['alpha']}  val_f1={best['val_f1']}")
    else:
        if not args.loss or args.alpha is None:
            print("Informe --loss e --alpha, ou use --auto")
            sys.exit(1)
        for model in models:
            model_configs[model] = dict(loss=args.loss, alpha=args.alpha)

    print("=" * 65)
    print(f"  Treinamento completo v2  |  {datetime.now():%d/%m/%Y %H:%M}")
    print(f"  Modelos={models}  seeds={SEEDS}")
    print("=" * 65)

    results  = []
    t_total  = time.time()

    for model in models:
        cfg = model_configs[model]
        for seed in SEEDS:
            name, status, elapsed = run(model, seed, cfg['loss'], cfg['alpha'], args.epochs, args.device)
            results.append(dict(name=name, model=model, seed=seed,
                                loss=cfg['loss'], alpha=cfg['alpha'],
                                status=status, elapsed_hms=hms(elapsed)))

    print(f"\n{'='*65}")
    print(f"  RESUMO  |  Tempo total: {hms(time.time()-t_total)}")
    print(f"{'='*65}")
    for r in results:
        icon = '✓' if r['status'] == 'ok' else '✗'
        print(f"  {icon}  {r['name']:<45}  {r['status']}  {r['elapsed_hms']}")

    summary_path = RESULTS_DIR / f"run_all_{args.loss}_a{str(args.alpha).replace('.','')}.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False)
    print(f"\n  Resumo: {summary_path}")


if __name__ == '__main__':
    main()
