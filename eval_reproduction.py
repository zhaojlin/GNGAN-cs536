
import os
import torch

from absl import app, flags
import compat  # has to come before pytorch_gan_metrics
from pytorch_gan_metrics import get_inception_score_and_fid

import train

FLAGS = flags.FLAGS

flags.DEFINE_string(
    "checkpoint_path", None, "Path to trained checkpoint"
)
flags.DEFINE_enum(
    "weights", "ema_G", ["net_G", "ema_G"],
    "Generator weights to evaluate"
)


def main(argv):
    del argv

    train.set_seed(FLAGS.seed)

    # load the checkpoint requested
    ckpt = torch.load(
        FLAGS.checkpoint_path,
        map_location=train.device
    )
    print("Checkpoint step:", ckpt["step"])
    print("Generator weights:", FLAGS.weights)

    # original generator architecture
    generator = train.build_generator()

    generator.load_state_dict(ckpt[FLAGS.weights])
    generator.eval()

    print("Generating", FLAGS.num_images, "images...")
    images = train.generate_images(generator)

    # evaluate the same images against both reference sets
    for split in ["train", "test"]:
        stats_path = f"./stats/cifar10.{split}.npz"

        if not os.path.isfile(stats_path):
            raise FileNotFoundError(stats_path)

        print(f"\nEvaluating CIFAR-10 {split}...")
        (is_score, is_std), fid = get_inception_score_and_fid(
            images, stats_path, verbose=True
        )

        print(
            f"RESULT step={ckpt['step']} "
            f"weights={FLAGS.weights} split={split} "
            f"IS={is_score:.4f} IS_std={is_std:.4f} "
            f"FID={fid:.4f}",
            flush=True
        )


if __name__ == "__main__":
    app.run(main)
