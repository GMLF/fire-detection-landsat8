"""
Executa todos os treinamentos em sequência, um por vez.
Ao terminar todos, roda a avaliação final e salva os resultados.

Uso:
  python run_all.py             # roda tudo
  python run_all.py --skip-done # pula runs que já têm CSV com >2 épocas
"""

import subprocess
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / 'logs'

# ── Lista de runs ──────────────────────────────────────────────────────────────
RUNS = [
    dict(model='unet', base_filters=32, seed=123),
    dict(model='unet', base_filters=32, seed=456),
    dict(model='unet', base_filters=32, seed=789),
    dict(model='unet', base_filters=32, seed=2024),
    dict(model='fcn',  base_filters=32, seed=42),
    dict(model='fcn',  base_filters=32, seed=123),
    dict(model='fcn',  base_filters=32, seed=456),
    dict(model='fcn',  base_filters=32, seed=789),
    dict(model='fcn',  base_filters=32, seed=2024),
]

COMMON = ['--epochs', '100', '--batch-size', '16', '--device', 'directml']


def run_id(r):
    return f"{r['model']}_f{r['base_filters']}_s{r['seed']}"


def already_done(r):
    """Retorna True se o CSV já existir com pelo menos 3 linhas (header + 2 épocas)."""
    csv = LOGS_DIR / f"{run_id(r)}.csv"
    if not csv.exists():
        return False
    return len(csv.read_text().strip().splitlines()) > 2


def hms(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-done', action='store_true',
                        help='Pula runs cujo CSV já existe com >2 épocas')
    args = parser.parse_args()

    results   = []
    t_total   = time.time()
    n         = len(RUNS)

    print("=" * 65)
    print(f"  TCC2 — Pipeline de treinamento  |  {datetime.now():%d/%m/%Y %H:%M}")
    print(f"  Runs programados: {n}")
    print("=" * 65)

    # ── Treinamentos ───────────────────────────────────────────────────────────
    for i, run in enumerate(RUNS, 1):
        name = run_id(run)

        if args.skip_done and already_done(run):
            print(f"\n[{i}/{n}] {name}  →  já concluído, pulando.")
            results.append((name, 'pulado', 0))
            continue

        cmd = [
            sys.executable, 'src/train.py',
            '--model',        run['model'],
            '--base-filters', str(run['base_filters']),
            '--seed',         str(run['seed']),
        ] + COMMON

        print(f"\n{'─' * 65}")
        print(f"[{i}/{n}]  {name}  |  início: {datetime.now():%H:%M:%S}")
        print(f"{'─' * 65}")

        t0 = time.time()
        try:
            ret     = subprocess.run(cmd, cwd=str(BASE_DIR)).returncode
            elapsed = time.time() - t0
            ok      = ret == 0
            status  = 'ok' if ok else f'erro (exit {ret})'
            icon    = '✓' if ok else '✗'
            print(f"\n  {icon}  {name}  |  {status}  |  {hms(elapsed)}")
            results.append((name, status, elapsed))

        except KeyboardInterrupt:
            elapsed = time.time() - t0
            print("\n\n  Interrompido pelo usuário.")
            results.append((name, 'interrompido', elapsed))
            break
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n  ✗  {name}  |  exceção: {e}")
            results.append((name, f'exceção: {e}', elapsed))

    # ── Avaliação final ────────────────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print("  Rodando avaliação final no conjunto de teste + Wilcoxon...")
    print(f"{'=' * 65}")

    eval_cmd = [sys.executable, 'src/evaluate.py', '--all', '--wilcoxon', '--device', 'directml']
    t0 = time.time()
    try:
        ret     = subprocess.run(eval_cmd, cwd=str(BASE_DIR)).returncode
        elapsed = time.time() - t0
        status  = 'ok' if ret == 0 else f'erro (exit {ret})'
        results.append(('evaluate.py', status, elapsed))
        print(f"\n  Avaliação: {status}  |  {hms(elapsed)}")
    except Exception as e:
        print(f"\n  Avaliação falhou: {e}")
        results.append(('evaluate.py', f'exceção: {e}', 0))

    # ── Resumo ─────────────────────────────────────────────────────────────────
    total_elapsed = time.time() - t_total
    print(f"\n{'=' * 65}")
    print(f"  RESUMO  |  Tempo total: {hms(total_elapsed)}")
    print(f"{'=' * 65}")

    summary_lines = ["run,status,tempo_hms"]
    for name, status, elapsed in results:
        icon = '✓' if status in ('ok', 'pulado') else '✗'
        line = f"  {icon}  {name:<30}  {status:<22}  {hms(elapsed)}"
        print(line)
        summary_lines.append(f"{name},{status},{hms(elapsed)}")

    print("=" * 65)

    # Salvar resumo em CSV
    summary_path = BASE_DIR / 'results' / 'run_summary.csv'
    summary_path.parent.mkdir(exist_ok=True)
    summary_path.write_text("\n".join(summary_lines))
    print(f"\n  Resumo salvo em: {summary_path}")


if __name__ == '__main__':
    main()
