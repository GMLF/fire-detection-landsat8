"""
Extensão pontual da análise 4-way: Wilcoxon pareado para precisão e revocação
(o run_wilcoxon original em analise_4way.py cobre apenas F1).

Uso:
  python src/wilcoxon_prec_rec.py
"""

import json
from pathlib import Path
from itertools import combinations

import pandas as pd
from scipy import stats as scipy_stats

BASE_DIR    = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / 'results_v2'

CONFIGS = ['FCN+padrão', 'UNet+padrão', 'FCN+bce', 'UNet+bce']


def run_wilcoxon_metric(df_metrics, metric):
    pairs   = list(combinations(CONFIGS, 2))
    results = []
    print(f"\n{'='*65}")
    print(f"  WILCOXON PAREADO ({metric}, n=5 seeds por config)")
    print(f"{'='*65}")
    print(f"  {'Par':<40} {'W':>8}  {'p-valor':>9}  Sig?")
    print(f"  {'-'*62}")
    for a, b in pairs:
        va = df_metrics[df_metrics['config'] == a].sort_values('seed')[metric].values
        vb = df_metrics[df_metrics['config'] == b].sort_values('seed')[metric].values
        if len(va) < 2 or len(vb) < 2:
            continue
        try:
            stat, pval = scipy_stats.wilcoxon(va, vb, alternative='two-sided')
        except ValueError:
            stat, pval = 0.0, 1.0
        sig = '*' if pval < 0.05 else ' '
        results.append(dict(config_a=a, config_b=b,
                            mean_a=float(va.mean()), std_a=float(va.std()),
                            mean_b=float(vb.mean()), std_b=float(vb.std()),
                            W=float(stat), p_value=float(pval),
                            significant=bool(pval < 0.05)))
        print(f"  {a+' vs '+b:<40} {stat:>8.1f}  {pval:>9.4f}  {sig}")
    return results


def main():
    df = pd.read_csv(RESULTS_DIR / '4way_metrics.csv')
    out = {}
    for metric in ('precision', 'recall'):
        out[metric] = run_wilcoxon_metric(df, metric)
    path = RESULTS_DIR / '4way_wilcoxon_prec_rec.json'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSalvo em: {path}")


if __name__ == '__main__':
    main()
