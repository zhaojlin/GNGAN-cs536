# GN-GAN modification and extended experiments

CIFAR-10, standard CNN. Each run is 50k steps and is compared with our own
50k baseline.

Modification: stop-gradient GN, `f / (stopgrad(||grad f||) + |f|)`.

| Config | Change from baseline |
|---|---|
| `baseline` | none (original GN-GAN) |
| `sg_gn` | stop-gradient GN |
| `h1_wide` | `base_ch` 64 -> 128 |
| `h2_cr` | consistency regularization, `cr` 0 -> 5 |
| `h3_rmsprop` | Adam -> RMSprop |

Optional: `baseline_seed1`, `h1_narrow`, and `h3_sgd_*` (SGD learning rates).

## Running

`MemberC_Colab.ipynb` has all the steps. From the command line (repo root):

```bash
python experiments/modified_gn/check_sg_gn.py
python experiments/modified_gn/benchmark.py
python experiments/modified_gn/run_c.py baseline
python experiments/modified_gn/summarize.py --logroot logs/modified_gn
```
