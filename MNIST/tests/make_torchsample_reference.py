"""Generate reference outputs from torchsample's Rotate, Translate and Zoom.

The MNIST transformation task originally used torchsample for its image
transforms. This script records what torchsample produces for a fixed input
so tests can check that the replacement in crl/dataloader/image_transforms.py
behaves identically.

It needs torchsample installed at the commit the code was written against:

    pip install "torchsample @ git+https://github.com/ncullen93/torchsample.git@ea4d1b3975f68be0521941e733887ed667a1b46e" pandas nibabel

Run from the MNIST/ directory:

    python tests/make_torchsample_reference.py
"""
import collections
import collections.abc

import numpy as np
import torch

# torchsample imports names that moved to collections.abc in Python 3.10.
for _name in ("Iterable", "Mapping", "Sequence", "Callable"):
    if not hasattr(collections, _name):
        setattr(collections, _name, getattr(collections.abc, _name))

from torchsample.transforms import Rotate, Translate, Zoom  # noqa: E402

from transform_cases import CASES, INPUT_SHAPE, REFERENCE_PATH as OUTPUT  # noqa: E402


def build(kind, param):
    if kind == "rotate":
        return Rotate(param)
    if kind == "translate":
        return Translate(param)
    if kind == "zoom":
        return Zoom(param)
    raise ValueError(kind)


def main():
    generator = torch.Generator().manual_seed(0)
    image = torch.rand(INPUT_SHAPE, generator=generator)

    arrays = {"input": image.numpy()}
    for name, kind, param in CASES:
        arrays[name] = build(kind, param)(image.clone()).numpy()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **arrays)
    print(f"wrote {len(CASES)} cases to {OUTPUT}")


if __name__ == "__main__":
    main()
