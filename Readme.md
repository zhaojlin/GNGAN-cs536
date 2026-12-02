# CS 536 Final Project — GN-GAN Reproduction and Extension

This repository is a fork of the official implementation of [*Gradient
Normalization for Generative Adversarial
Networks*](https://arxiv.org/abs/2109.02235) (ICCV 2021).

## Project Overview

This project reproduces the original Gradient Normalization GAN (GN-GAN)
on CIFAR-10 using the standard DCGAN architecture. We also implement a
Spectral Normalization GAN (SN-GAN) baseline for comparison and explore
modifications to the original GN-GAN.

The project focuses on model performance, including Inception Score (IS)
and Fréchet Inception Distance (FID), as well as computational
efficiency.

## Team Members and Contributions

| Member | GitHub Username | Responsibility |
|---|---|---|
| Member A | [@zhaojlin](https://github.com/zhaojlin) | GN-GAN reproduction and environment setup |
| Member B | [@mannan-ab](https://github.com/mannan-ab) | SN-GAN baseline and comparison |
| Member C | [@akovalc1](https://github.com/akovalc1) | GN-GAN modification and extended experiments |

## Experimental Results

The following results summarize the current GN-GAN and SN-GAN experiments on CIFAR-10 using the DCGAN architecture.

| Model | Training Steps | IS (50k) | FID Train (50k) | FID Test (10k) |
|---|---:|---:|---:|---:|
| GN-GAN Best G | 160k | 7.5558 | 19.1991 | 23.0810 |
| GN-GAN Final G | 200k | 7.5158 | 19.4485 | 23.3293 |
| GN-GAN Final EMA | 200k | 7.8877 | 16.2115 | 20.1145 |
| SN-GAN Best G | 200k | 7.7857 | 16.7694 | 20.8075 |
| SN-GAN Final G | 200k | 7.7857 | 16.7693 | 20.8078 |
| SN-GAN Final EMA | 200k | **8.0320** | **15.7323** | **19.6835** |
| Modified GN-GAN (SG-GN) Final G | 200k | 7.6416 | 24.0000 | 28.0247 |
| Modified GN-GAN (SG-GN) Final EMA | 200k | 7.5495 | 22.6399 | 26.8626 |


**Current observation:** Comparing the final EMA checkpoints, SN-GAN achieves a higher IS and lower FID than GN-GAN in these runs. The difference is modest: IS improves from 7.8877 to 8.0320, while FID decreases from 16.2115 to 15.7323 on the training statistics and from 20.1145 to 19.6835 on the test statistics. This is an observation from the current experiments, not a multi-seed statistical conclusion.

**Evaluation protocol:** IS is reported using 50,000 generated images; FID against the training statistics uses 50,000 generated images; FID against the test statistics uses 10,000 generated images. Keep these evaluation settings consistent when adding further results.

## Modified GN-GAN and Hypothesis Tests

**Modification (stop-gradient GN, SG-GN):** GN divides the discriminator output by its input-gradient norm, which needs double backpropagation. SG-GN treats that norm as a constant, `f / (stopgrad(||grad f||) + |f|)`. The forward output is unchanged, but the second backward pass is skipped.

| Model (width 64) | ms / step | Peak memory (MB) |
|---|---:|---:|
| GN-GAN baseline | 95.7 | 1062 |
| SG-GN | **56.8** | 473 |
| SN-GAN | 45.2 | 453 |

SG-GN is 41% faster and uses 55% less memory than GN, but it does not match GN on quality. After 200k steps its final EMA scores are IS 7.5495 and FID 22.6399 (train) / 26.8626 (test), compared with FID 16.2115 / 20.1145 for the reproduced GN-GAN. The same gap appears during training, where SG-GN stays about 5 FID points above our own GN baseline from roughly 25k steps onward (10k-image scores). Its discriminator weights and input-gradient norms grow without bound (last-layer weight norm about 480 vs. about 18).

**Hypothesis tests:** each test changes one setting and is compared with a baseline of the same length. A change counts only if it exceeds twice the FID gap between two baseline seeds. H1 uses 50k steps (EMA generator, 10k-image FID). H2 and H3 use 20k steps (generator, 50k-image FID).

| Hypothesis | Change | Baseline FID | Test FID | Change | Noise threshold | Confirmed? |
|---|---|---:|---:|---:|---:|---|
| H1: larger model | width 64 → 128 | 23.67 | 20.15 | -3.52 | 12.5 | No |
| H1: smaller model | width 64 → 32 | 23.67 | 23.98 | +0.31 | 12.5 | No |
| H2: more regularization | consistency regularization (weight 5) | 33.64 | 30.23 | -3.41 | 14.5 | No |
| H3: different optimizer | Adam → RMSprop | 33.64 | 31.73 | -1.91 | 14.5 | No |

**Current observation:** The wide model has a lower FID at every checkpoint, but it costs 3.2x the time and 3.3x the memory of the baseline, and its gain is smaller than the noise threshold. Consistency regularization and RMSprop learn faster early on and end slightly better, also within noise. These are single-seed results from short runs, so they are not directly comparable with the 200k results above and are not a multi-seed statistical conclusion.

Detailed results:
- [GN-GAN results](https://github.com/zhaojlin/GNGAN-cs536/blob/feature/gn-baseline/experiments/gn_baseline/results.csv)
- [SN-GAN results](https://github.com/zhaojlin/GNGAN-cs536/blob/feature/sn-baseline/Part_B_GitHub_Upload/experiments/sn_baseline/results.csv)
- [SN-GAN comparison table](https://github.com/zhaojlin/GNGAN-cs536/blob/feature/sn-baseline/Part_B_GitHub_Upload/experiments/sn_baseline/comparison.csv)
- [Modified GN-GAN experiemnts](https://github.com/zhaojlin/GNGAN-cs536/blob/feature/modified-gn/experiments/modified_gn/modified_results/gngan_results_200k/gngan_logs/sg_gn_200k/final.csv)

## Individual Contributions

Each team member maintains an independent feature branch containing
their implementation, experimental configurations, and relevant results.

-   [GN-GAN
    Reproduction](https://github.com/zhaojlin/GNGAN-cs536/tree/feature/gn-baseline)
-   [SN-GAN
    Baseline](https://github.com/zhaojlin/GNGAN-cs536/tree/feature/sn-baseline)
-   [Modified
    GN-GAN](https://github.com/zhaojlin/GNGAN-cs536/tree/feature/modified-gn)

## Experimental Scope

1.  Reproduce the original GN-GAN on CIFAR-10 using the DCGAN
    architecture.
2.  Implement and compare an SN-GAN baseline under comparable
    experimental settings.
3.  Explore modifications to GN-GAN and investigate their potential
    impact on model performance and computational efficiency.

Experimental results and implementation details are documented in the
corresponding feature branches.

------------------------------------------------------------------------

# Gradient Normalization for Generative Adversarial Networks

Yi-Lun Wu, Hong-Han Shuai, Zhi-Rui Tam, Hong-Yu Chiu

Paper: https://arxiv.org/abs/2109.02235

This is the official implementation of Gradient Normalized GAN (GN-GAN).

## Requirements

-   Python 3.8.9
-   Python packages

``` sh
# Update pip for installing tensorboard.
pip install -U pip setuptools
pip install -r requirements.txt
```

## Datasets
- CIFAR-10

    Pytorch build-in CIFAR-10 will be downloaded automatically.

- STL-10

    Pytorch build-in STL-10 will be downloaded automatically.

- CelebA-HQ 128/256

    We obtain celeba-hq from [this repository](https://github.com/suvojit-0x55aa/celebA-HQ-dataset-download) and preprocess it into `lmdb` file.
    - 256x256
        ```
        python dataset.py path/to/celebahq/256 ./data/celebahq/256
        ```
    - 128x128

        We split data into train test splits by filenames, the test set contains images from `27001.jpg` to `30000.jpg`.
        ```
        python dataset.py path/to/celebahq/128/train ./data/celebahq/128
        ```
    The folder structure:
    ```
    ./data/celebahq
    ├── 128
    │   ├── data.mdb
    │   └── lock.mdb
    └── 256
        ├── data.mdb
        └── lock.mdb
    ```

- LSUN Church Outdoor 256x256 (training set)

    The folder structure:
    ```
    ./data/lsun/church/
    ├── data.mdb
    └── lock.mdb
    ```

## Preprocessing Datasets for FID
Pre-calculated statistics for FID can be downloaded [here](https://drive.google.com/drive/folders/1UBdzl6GtNMwNQ5U-4ESlIer43tNjiGJC?usp=sharing):
- cifar10.train.npz - Training set of CIFAR10
- cifar10.test.npz - Testing set of CIFAR10
- stl10.unlabeled.48.npz - Unlabeled set of STL10 in resolution 48x48
- celebahq.3k.128.npz - Last 3k images of CelebA-HQ 128x128
- celebahq.all.256.npz - Full dataset of CelebA-HQ 256x256
- church.train.256.npz - Training set of LSUN Church Outdoor

Folder structure:
```
./stats
├── celebahq.3k.128.npz
├── celebahq.all.256.npz
├── church.train.256.npz
├── cifar10.test.npz
├── cifar10.train.npz
└── stl10.unlabeled.48.npz
```

**NOTE**

All the reported values (Inception Score and FID) in our paper are calculated by official implementation instead of our implementation. 


## Training
- Configuration files
    - We use `absl-py` to parse, save and reload the command line arguments.
    - All the configuration files can be found in `./config`. 
    - The compatible configuration list is shown in the following table:

        |Script           |Configurations|Multi-GPU|
        |-----------------|--------------|:-------:|
        |`train.py`       |`GN-GAN_CIFAR10_CNN.txt`<br>`GN-GAN_CIFAR10_RES.txt`<br>`GN-GAN_CIFAR10_BIGGAN.txt`<br>`GN-GAN_STL10_CNN.txt`<br>`GN-GAN_STL10_RES.txt`<br>`GN-GAN-CR_CIFAR10_CNN.txt`<br>`GN-GAN-CR_CIFAR10_RES.txt`<br>`GN-GAN-CR_CIFAR10_BIGGAN.txt`<br>`GN-GAN-CR_STL10_CNN.txt`<br>`GN-GAN-CR_STL10_RES.txt`||
        |`train_ddp.py`|`GN-GAN_CELEBAHQ128_RES.txt`<br>`GN-GAN_CELEBAHQ256_RES.txt`<br>`GN-GAN_CHURCH256_RES.txt`|:heavy_check_mark:|

- Run the training script with the compatible configuration, e.g.,
    - `train.py` supports training gan on `CIFAR10` and `STL10`, e.g.,
        ```sh
        python train.py \
            --flagfile ./config/GN-GAN_CIFAR10_RES.txt
        ```
    - `train_ddp.py` is optimized for multi-gpu training, e.g.,
        ```
        CUDA_VISIBLE_DEVICES=0,1,2,3 python train_ddp.py \
            --flagfile ./config/GN-GAN_CELEBAHQ256_RES.txt
        ```

- Generate images from checkpoints, e.g.,

    `--eval`: evaluate best checkpoint.

    `--save PATH`: save the generated images to `PATH`
    ```
    python train.py \
        --flagfile ./logs/GN-GAN_CIFAR10_RES/flagfile.txt \
        --eval \
        --save path/to/generated/images
    ```

## How to integrate Gradient Normalization into your work?
The function `normalize_gradient` is implemented based on `torch.autograd` module, which can easily normalize your forward propagation of discriminator by updating a single line.
```python
from torch.nn import BCEWithLogitsLoss
from models.gradnorm import normalize_gradient

net_D = ...     # discriminator
net_G = ...     # generator
loss_fn = BCEWithLogitsLoss()

# Update discriminator
x_real = ...                                    # real data
x_fake = net_G(torch.randn(64, 3, 32, 32))      # fake data
pred_real = normalize_gradient(net_D, x_real)   # net_D(x_real)
pred_fake = normalize_gradient(net_D, x_fake)   # net_D(x_fake)
loss_real = loss_fn(pred_real, torch.ones_like(pred_real))
loss_fake = loss_fn(pred_fake, torch.zeros_like(pred_fake))
(loss_real + loss_fake).backward()              # backward propagation
...

# Update generator
x_fake = net_G(torch.randn(64, 3, 32, 32))      # fake data
pred_fake = normalize_gradient(net_D, x_fake)   # net_D(x_fake)
loss_fake = loss_fn(pred_fake, torch.ones_like(pred_fake))
loss.backward()                                 # backward propagation
...

```

## Citation
If you find our work is relevant to your research, please cite:
```
@InProceedings{GNGAN_2021_ICCV,
    author = {Yi-Lun Wu, Hong-Han Shuai, Zhi Rui Tam, Hong-Yu Chiu},
    title = {Gradient Normalization for Generative Adversarial Networks},
    booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
    month = {Oct},
    year = {2021}
}
```
