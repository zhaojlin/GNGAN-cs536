# Train and evaluate one experiment, e.g.
#   python experiments/modified_gn/run_c.py sg_gn
# Run the same command again to resume.
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
# CIFAR-10 FID statistics from the paper authors
STATS_IDS = {'train': '143zk96jHE0ZIUSDwmca-B-Q_qjU-uQG0',
             'test': '1_K66b9VJC1WdZRtKDVIbRBulKsIUfw53'}


def prepare_stats():
    import numpy as np
    (ROOT / 'stats').mkdir(exist_ok=True)
    for split, file_id in STATS_IDS.items():
        target = ROOT / 'stats' / f'cifar10.{split}.npz'
        if not target.exists():
            temp = target.with_suffix('.download')
            urlretrieve('https://drive.usercontent.google.com/download?id='
                        f'{file_id}&export=download&confirm=t', temp)
            os.replace(temp, target)
        with np.load(target) as data:
            assert data['mu'].shape == (2048,), target
            assert data['sigma'].shape == (2048, 2048), target


def main():
    p = argparse.ArgumentParser()
    p.add_argument('name', help='file name in config/modified_gn (no .txt)')
    p.add_argument('--steps', type=int, default=50000)
    p.add_argument('--logroot', default='logs/modified_gn',
                   help='on Colab, point this at Google Drive')
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--no-final-eval', action='store_true')
    a = p.parse_args()
    os.chdir(ROOT)

    config = f'./config/modified_gn/{a.name}.txt'
    if not os.path.isfile(config):
        p.error(f'no such config: {config}')
    if a.steps % 5000:
        p.error('--steps must be a multiple of 5000 (the eval interval)')
    prepare_stats()
    out = Path(a.logroot).resolve() / f'{a.name}_{a.steps // 1000}k'
    final = out / f'{a.steps:06d}.pt'
    common = [f'--flagfile={config}', f'--total_steps={a.steps}',
              f'--save_step={a.steps}', f'--logdir={out}']

    if not final.exists():
        cmd = [sys.executable, '-u', 'train.py', *common,
               f'--num_workers={a.num_workers}']
        if (out / 'model.pt').exists():
            cmd.append('--resume')
        subprocess.run(cmd, check=True)
    if a.no_final_eval:
        return

    rows = []
    for weights in ['net_G', 'ema_G']:
        scores = {}
        for count in [50000, 10000]:
            cmd = [sys.executable, '-u', 'eval_reproduction.py', *common,
                   f'--checkpoint_path={final}', f'--weights={weights}',
                   f'--num_images={count}']
            log = subprocess.run(cmd, check=True, text=True,
                                 stdout=subprocess.PIPE).stdout
            for line in log.splitlines():
                if line.startswith('RESULT '):
                    r = dict(v.split('=', 1) for v in line.split()[1:])
                    scores[count, r['split']] = r
        rows.append(dict(
            model=a.name, weights=weights, step=a.steps,
            IS_50k=scores[50000, 'train']['IS'],
            IS_std_50k=scores[50000, 'train']['IS_std'],
            FID_train_50k=scores[50000, 'train']['FID'],
            FID_test_10k=scores[10000, 'test']['FID']))
    with (out / 'final.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print((out / 'final.csv').read_text())


if __name__ == '__main__':
    main()
