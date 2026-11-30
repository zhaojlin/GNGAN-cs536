# Time per training step and peak memory (random inputs, no dataset needed)
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from losses import BCEWithLogits
from models import dcgan
from models.gradnorm import normalize_gradient, normalize_gradient_sg
from utils import module_no_grad


def bench(method, ch, device, iters, warmup):
    torch.manual_seed(0)
    cuda = device.type == 'cuda'
    G = dcgan.Generator32(128, ch=ch).to(device)
    D = dcgan.Discriminator32(ch=ch).to(device)
    if method == 'sn':
        for m in D.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
                torch.nn.utils.spectral_norm(m)
    score = {'gn': normalize_gradient, 'sg_gn': normalize_gradient_sg,
             'sn': lambda net, x: net(x)}[method]
    opt_G = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.0, 0.9))
    loss_fn = BCEWithLogits()
    real = torch.rand(64, 3, 32, 32, device=device) * 2 - 1

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    times = {'D': [], 'G': []}
    peak = 0.0
    for i in range(warmup + iters):
        if cuda and i == warmup:
            torch.cuda.reset_peak_memory_stats()
        t0 = clock()
        opt_D.zero_grad()
        with torch.no_grad():
            fake = G(torch.randn(64, 128, device=device))
        pred = score(D, torch.cat([real, fake]))
        loss_fn(*pred.split(64))[0].backward()
        opt_D.step()
        t1 = clock()
        with module_no_grad(D):
            opt_G.zero_grad()
            pred = score(D, G(torch.randn(128, 128, device=device)))
            loss_fn(pred).backward()
            opt_G.step()
        t2 = clock()
        if i >= warmup:
            times['D'].append((t1 - t0) * 1000)
            times['G'].append((t2 - t1) * 1000)
    if cuda:
        peak = torch.cuda.max_memory_allocated() / 2**20
    d, g = statistics.median(times['D']), statistics.median(times['G'])
    return dict(
        method=method, base_ch=ch,
        D_params=sum(p.numel() for p in D.parameters()),
        G_params=sum(p.numel() for p in G.parameters()),
        D_step_ms=round(d, 2), G_step_ms=round(g, 2),
        total_ms=round(d + g, 2), peak_mem_MB=round(peak, 1),
        hours_50k=round((d + g) * 50000 / 3.6e6, 2),
        hours_200k=round((d + g) * 200000 / 3.6e6, 2),
        device=torch.cuda.get_device_name(0) if cuda else 'cpu')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--iters', type=int, default=200)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--out', default=str(ROOT / 'experiments/modified_gn/benchmark.csv'))
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    for method, ch in [('gn', 64), ('sg_gn', 64), ('sn', 64),
                       ('gn', 32), ('gn', 128)]:
        runs = [bench(method, ch, device, a.iters, a.warmup)
                for _ in range(a.repeats)]
        runs.sort(key=lambda r: r['total_ms'])
        rows.append(runs[len(runs) // 2])
        print(rows[-1], flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print('saved', a.out)
    print('hours_* cover training updates only (no data loading or FID).')
