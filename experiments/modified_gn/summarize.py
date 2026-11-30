# Results table and plots from the training logs
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--logroot', default='logs/modified_gn')
p.add_argument('--out', default='experiments/modified_gn/results')
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

runs, finals = {}, []
for d in sorted(Path(a.logroot).iterdir()):
    log = d / 'eval.txt'
    if log.exists():
        records = {}
        for line in log.read_text().splitlines():
            r = json.loads(line)
            records[r['step']] = r
        runs[d.name] = [records[s] for s in sorted(records)]
        (out / f'{d.name}_eval.jsonl').write_text(
            ''.join(json.dumps(r) + '\n' for r in runs[d.name]))
    if (d / 'final.csv').exists():
        finals += list(csv.DictReader((d / 'final.csv').open()))
if not runs:
    raise SystemExit(f'no eval.txt found under {a.logroot}')


def plot(key, label, file, logy=False):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, recs in runs.items():
        pts = [(r['step'] / 1000, r[key]) for r in recs
               if key in r and r['step'] > 1]
        if pts:
            ax.plot(*zip(*pts), marker='o', label=name)
    if not ax.lines:
        return plt.close(fig)
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel('Training steps (k)')
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(out / file, dpi=200, bbox_inches='tight')
    plt.close(fig)


plot('FID', 'FID, G, 10k images (lower is better)', 'fid_G.png')
plot('FID_EMA', 'FID, EMA, 10k images (lower is better)', 'fid_ema.png')
plot('IS', 'Inception Score, G, 10k images', 'is_G.png')
plot('D_raw_grad_norm', 'mean ||grad_x f|| on real batch', 'd_grad_norm.png', True)
plot('D_last_weight_norm', 'norm of D last-layer weight', 'd_weight_norm.png')

with (out / 'efficiency.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['run', 'last_step', 'train_hours', 'sec_per_step',
                'peak_mem_MB', 'gpu'])
    for name, recs in runs.items():
        r = recs[-1]
        w.writerow([name, r['step'], round(r['train_seconds'] / 3600, 3),
                    round(r['sec_per_step'], 5), round(r['peak_mem_mb'], 1),
                    r['gpu']])
if finals:
    with (out / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=finals[0].keys())
        w.writeheader()
        w.writerows(finals)
    base = {(r['weights'], r['step']): r for r in finals
            if r['model'] == 'baseline'}
    print(f"{'model':16}{'weights':8}{'step':>8}{'IS':>8}{'FIDtr':>8}"
          f"{'FIDte':>8}{'dFIDtr':>8}")
    for r in finals:
        b = base.get((r['weights'], r['step']))
        delta = (f"{float(r['FID_train_50k']) - float(b['FID_train_50k']):+8.2f}"
                 if b else '     n/a')
        print(f"{r['model']:16}{r['weights']:8}{r['step']:>8}"
              f"{float(r['IS_50k']):8.3f}{float(r['FID_train_50k']):8.2f}"
              f"{float(r['FID_test_10k']):8.2f}{delta}")
print('written to', out)
