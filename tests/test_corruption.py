"""Tests for the image-corruption wrapper (src/dataset.py:CorruptedDataset).

Regression for the bug fixed 2026-11-26: a normalized tensor was cast to uint8
as if it were in [0, 1], so about half of the values overflowed and the
corrupted image came back unnormalized.
Both corruption libraries are covered (CORRUPTION_LIBRARY "endoscopy", the
default since 2026-12-09, and "imagenet_c").
Run: python tests/test_corruption.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.dataset as D  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class _OneImage(torch.utils.data.Dataset):
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return 1

    def __getitem__(self, i):
        return self.x, 3


def _normalized_image(seed=0, size=64):
    g = torch.Generator().manual_seed(seed)
    pix = torch.rand(3, size, size, generator=g)                 # [0, 1] pixels
    m, s = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return pix, (pix - m) / s


LIBS = {"endoscopy": "endo_corrupt", "imagenet_c": "corrupt"}


def _identity(lib, x):
    attr = LIBS[lib]
    real = getattr(D, attr)
    setattr(D, attr, lambda img, corruption_name, severity: img)
    try:
        return D.CorruptedDataset(_OneImage(x), mean=MEAN, std=STD, library=lib)[0]
    finally:
        setattr(D, attr, real)


def test_identity_corruption_round_trip():
    """With an identity 'corruption' the output equals the input up to uint8
    quantization, in the same normalized space."""
    pix, x = _normalized_image()
    for lib in LIBS:
        out, label = _identity(lib, x)
        assert label == 3
        tol = 0.5 / 255 / min(STD) + 1e-6
        assert torch.max(torch.abs(out - x)) <= tol, (lib, float(torch.max(torch.abs(out - x))))


def test_output_stays_in_normalized_space():
    """A real corruption returns a normalized tensor (values below 0 exist),
    not [0, 1] pixels as before the fix."""
    _, x = _normalized_image(seed=1)
    for lib in LIBS:
        out, _ = D.CorruptedDataset(_OneImage(x), severity=3, seed=0, mean=MEAN, std=STD, library=lib)[0]
        assert out.shape == x.shape
        assert float(out.min()) < 0.0
        assert abs(float(out.mean()) - float(x.mean())) < 1.5


def test_no_overflow_of_out_of_range_values():
    """The uint8 conversion sees [0, 1] pixels only (no wrap-around): an
    all-black image stays black under the identity corruption."""
    m, s = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    x = ((torch.zeros(3, 32, 32)) - m) / s                       # black, normalized (all < 0)
    for lib in LIBS:
        out, _ = _identity(lib, x)
        assert torch.allclose(out, x, atol=1e-5), lib


def test_every_endoscopy_corruption_runs():
    """All 16 endoscopy corruptions run at severities 3 and 5 on a 256x256
    image (MyStone patch size) and keep shape and normalized space."""
    _, x = _normalized_image(seed=2, size=256)
    _, names = D.corruption_backend("endoscopy")
    assert len(names) == 16 and "specular_reflection" in names
    ds = D.CorruptedDataset(_OneImage(x), severity=3, mean=MEAN, std=STD, library="endoscopy")
    for name in names:
        for sev in (3, 5):
            ds.corruption_types[0], ds.severity = name, sev
            out, _ = ds[0]
            assert out.shape == x.shape and torch.isfinite(out).all(), (name, sev)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
