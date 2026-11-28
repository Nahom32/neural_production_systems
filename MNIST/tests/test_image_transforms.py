"""Tests for the affine image transforms used to build MNIST trajectories."""
import numpy as np
import pytest
import torch

from crl.dataloader.image_transforms import Rotate, Scale, Translate
from transform_cases import CASES, REFERENCE_PATH

BUILDERS = {
    "rotate": lambda p: Rotate(p)(),
    "translate": lambda p: Translate(*p)(),
    "zoom": lambda p: Scale(p)(),
}


@pytest.fixture(scope="module")
def reference():
    return np.load(REFERENCE_PATH)


@pytest.mark.parametrize("name,kind,param", CASES, ids=[c[0] for c in CASES])
def test_matches_torchsample(reference, name, kind, param):
    """Outputs must equal what torchsample produced for the same input."""
    image = torch.from_numpy(reference["input"])
    out = BUILDERS[kind](param)(image.clone())
    np.testing.assert_allclose(out.numpy(), reference[name], rtol=0, atol=1e-6)


@pytest.mark.parametrize("name,kind,param", CASES, ids=[c[0] for c in CASES])
def test_batch_matches_single(reference, name, kind, param):
    """A (B, C, H, W) batch is transformed image by image."""
    image = torch.from_numpy(reference["input"])
    batch = torch.stack([image, image.flip(-1)])
    transform = BUILDERS[kind](param)
    out = transform(batch)
    assert out.shape == batch.shape
    for i in range(batch.size(0)):
        torch.testing.assert_close(out[i], transform(batch[i]))


def dot_image(row, col, size=64):
    image = torch.zeros(1, size, size)
    image[0, row, col] = 1.0
    return image


def peak(image):
    flat = int(image[0].argmax())
    return divmod(flat, image.size(-1))


@pytest.mark.parametrize("h,v,expected", [
    (0.25, 0, (16, 32)),    # translate_up
    (-0.25, 0, (48, 32)),   # translate_down
    (0, 0.25, (32, 16)),    # translate_left
    (0, -0.25, (32, 48)),   # translate_right
])
def test_translation_direction(h, v, expected):
    """Translate(h, v) moves content by h*H rows up and v*W columns left."""
    out = Translate(h, v)()(dot_image(32, 32))
    assert peak(out) == expected


def test_rotation_round_trip():
    """Rotating and then applying the inverse gets back close to the input."""
    image = torch.zeros(1, 64, 64)
    image[0, 24:40, 28:36] = 1.0
    transform = Rotate(60)
    out = transform.invert()(transform()(image))
    assert (out - image).abs().mean() < 0.05


def test_rotation_direction():
    """Rotate(90) moves a point above the centre to the right of it."""
    out = Rotate(90)()(dot_image(16, 32))
    row, col = peak(out)
    assert abs(row - 32) <= 1 and col > 32


def test_translation_rejects_out_of_range():
    with pytest.raises(ValueError):
        Translate(1.5, 0)()
