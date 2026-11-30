# Sample images from trained generators using the same noise
# usage: python experiments/modified_gn/demo.py label=checkpoint.pt ...
import argparse
import os
import sys
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import dcgan

# needed to load our checkpoints on newer torch
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
p = argparse.ArgumentParser()
p.add_argument('runs', nargs='+', help='label=checkpoint.pt')
p.add_argument('--weights', default='ema_G', choices=['ema_G', 'net_G'])
p.add_argument('--seed', type=int, default=123)
p.add_argument('--out', default='demo_samples')
a = p.parse_args()
Path(a.out).mkdir(exist_ok=True)
z = torch.randn(64, 128, generator=torch.Generator().manual_seed(a.seed))
for item in a.runs:
    label, path = item.split('=', 1)
    state = torch.load(path, map_location='cpu')[a.weights]
    ch = state['main.0.weight'].shape[0] // 8
    G = dcgan.Generator32(128, ch=ch)
    G.load_state_dict(state)
    G.eval()
    with torch.no_grad():
        images = (G(z) + 1) / 2
    file = Path(a.out) / f'{label}.png'
    save_image(make_grid(images, nrow=8), file)
    print('saved', file)
