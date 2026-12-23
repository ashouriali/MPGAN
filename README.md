# MPGAN: Multi-Palette GAN for Grayscale Image Colorization

MPGAN is a PyTorch implementation of a two-generator conditional GAN for
grayscale image colorization. I developed it as part of my master's research
to compare three approaches: a supervised U-Net, a single-generator
conditional GAN, and a two-generator conditional GAN.

This repository contains the two-generator model and its training code.
It does not include the other two models or pretrained weights.

## How MPGAN works

Several colors can produce the same shade of gray. MPGAN uses two generator
branches to explore different plausible colorizations of the same input.
Given the lightness channel (`L*`) of a 32 x 32 CIELAB image, each branch
predicts the two color channels (`a*` and `b*`) while preserving lightness.

| Network | Role |
| --- | --- |
| [U-Net generator](models/unet.py) | Selects one of two input blocks using `switch`. Both branches share the rest of the encoder and decoder, including the skip connections. |
| [Discriminator](models/discriminator.py) | Learns to distinguish reference images from generated images. |
| [Auxiliary classifier](models/classifier.py) | Predicts which branch produced a generated image. Its labels are branch IDs, not CIFAR-10 object classes. |

The [training loop](train/training.py) alternates branches between mini-batches
and updates each network with a separate Adam optimizer. The generator minimizes:

$$
\mathcal{L}_G = \mathcal{L}_{\mathrm{adv}} + 100\,\mathcal{L}_{\mathrm{L1}} + \beta\,\mathcal{L}_{\mathrm{branch}}
$$

The adversarial term rewards realistic images, the L1 term penalizes deviations
from the reference, and the branch term encourages distinguishable outputs.
The [configuration](configs/config.py) sets the branch weight `beta` to 0.1 by default.

The branches have no predefined color palettes. Changing `switch` in evaluation
mode shows how the two branches colorize the same input. Both branches share
trained weights, so selecting one is not equivalent to training a separate
single-generator baseline.

## Run a training check

The example below runs two small CPU batches, one per branch. The
[notebook](notebooks/colorization_gray_scale_images.ipynb) uses a
[loader](data/data_utils.py) that returns normalized RGB, while the
[visualization code](utils/image_utils.py) expects Lab. The example converts
RGB to Lab before separating lightness from color.

From the repository root, create the [Conda environment](environment.yml):

```bash
conda env create -f environment.yml
conda activate mpgan_env
```

Run the following Python code from the same directory. It downloads CIFAR-10
on first use.

```python
from itertools import islice

import numpy as np
import torch
from skimage.color import rgb2lab
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from configs.config import Config
from train.training import Trainer


def to_lab(image):
    lab = rgb2lab(np.asarray(image)).astype(np.float32)
    lab[..., 0] = lab[..., 0] / 50 - 1
    lab[..., 1:] = np.clip(lab[..., 1:], -110, 110) / 110
    return torch.from_numpy(lab).permute(2, 0, 1)


torch.manual_seed(0)
Config.device = "cpu"
dataset = CIFAR10(root="./data", train=True, download=True, transform=to_lab)
loader = DataLoader(dataset, batch_size=4, shuffle=True)
trainer = Trainer()
trainer.initialize()
trainer.train(n_epochs=1, dataloader=islice(loader, 2))
```

Each step displays the grayscale input, reference image, and generated image
for the first sample in the batch. This checks the training pipeline; two
updates are not enough to judge colorization quality.

For a longer experiment, pass `loader` directly to `trainer.train` so it can be
iterated over each epoch. Set `Config.display_step` to a larger interval to
reduce plotting. The default configuration specifies 125 epochs and a batch
size of 128.

## License

[MIT](LICENSE)
