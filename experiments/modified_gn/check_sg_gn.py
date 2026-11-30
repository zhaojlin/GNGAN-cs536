# Sanity checks comparing GN and stop-gradient GN
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from losses import BCEWithLogits
from models import dcgan
from models.gradnorm import normalize_gradient, normalize_gradient_sg

torch.manual_seed(0)
D = dcgan.Discriminator32().double()
G = dcgan.Generator32(128).double()
loss_fn = BCEWithLogits()
real = torch.rand(8, 3, 32, 32).double() * 2 - 1
z = torch.randn(8, 128).double()
results = {}
for name, fn in [('gn', normalize_gradient), ('sg_gn', normalize_gradient_sg)]:
    # output and input gradient
    x = real.clone()
    out = fn(D, x)
    slope = torch.autograd.grad(out.sum(), x, retain_graph=True)[0]
    # D gradients
    D.zero_grad()
    fake = G(z).detach()
    loss_fn(*fn(D, torch.cat([real, fake])).split(8))[0].backward()
    d_grad = torch.cat([p.grad.flatten().clone() for p in D.parameters()])
    last = D.linear
    radial = ((last.weight * last.weight.grad).sum()
              + (last.bias * last.bias.grad).sum()).item()
    # G gradients
    G.zero_grad()
    loss_fn(fn(D, G(z))).backward()
    g_grad = torch.cat([p.grad.flatten().clone() for p in G.parameters()])
    results[name] = dict(out=out.detach(), g=g_grad, d=d_grad, radial=radial,
                         slope=slope.flatten(1).norm(dim=1).max().item())

a, b = results['gn'], results['sg_gn']
out_err = (a['out'] - b['out']).abs().max().item()
g_err = ((a['g'] - b['g']).norm() / a['g'].norm()).item()
d_err = ((a['d'] - b['d']).norm() / a['d'].norm()).item()
d_cos = torch.nn.functional.cosine_similarity(a['d'], b['d'], dim=0).item()
print(f'1. max |forward GN - SG|            : {out_err:.2e}   (expect ~0)')
print(f'2. max input-gradient norm GN / SG  : {a["slope"]:.4f} / {b["slope"]:.4f}   (expect <= 1)')
print(f'3. relative G-gradient difference   : {g_err:.2e}   (expect ~0)')
print(f'4. relative D-gradient difference   : {d_err:.3f}, cosine {d_cos:.3f}   (expect > 0)')
print(f'5. D gradient along last-layer scale: GN {a["radial"]:.2e}, SG {b["radial"]:.2e}')
assert out_err < 1e-10
assert max(a['slope'], b['slope']) <= 1 + 1e-8
assert g_err < 1e-8
assert d_err > 1e-3
assert abs(a['radial']) < 1e-8 < abs(b['radial'])
print('All checks passed.')
