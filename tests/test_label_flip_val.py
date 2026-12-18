"""Label-flip protocol variants (2026-12-17): clean client validation and the
run-key tags. Run: python tests/test_label_flip_val.py"""
import os
import sys

import torch
from torch.utils.data import Dataset, random_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import LabelFlipDataset, clean_label_flip_val  # noqa: E402
from src.tracking import make_run_key  # noqa: E402


class Toy(Dataset):
    def __init__(self, n=200, c=6):
        self.y = [i % c for i in range(n)]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.tensor([float(i)]), self.y[i]


def split(ds, seed=0):
    nv = len(ds) // 10
    return random_split(ds, [len(ds) - nv, nv], generator=torch.Generator().manual_seed(seed))


def test_clean_val_keeps_true_labels_and_train_flip():
    base = Toy()
    flipped = LabelFlipDataset(base, num_classes=6, flip_ratio=1.0, seed=7)
    tr, va = split(flipped)
    va_clean = clean_label_flip_val(flipped, va)
    assert list(va_clean.indices) == list(va.indices)          # same images
    for i in range(len(va)):
        x, y = va_clean[i]
        assert y == base[va.indices[i]][1]                       # true label
        assert va[i][1] != y                                     # poisoned split differs
    for i in range(len(tr)):                                     # training untouched
        assert tr[i][1] == flipped[tr.indices[i]][1] != base[tr.indices[i]][1]


def test_benign_client_unchanged():
    base = Toy()
    tr, va = split(base)
    assert clean_label_flip_val(base, va) is va


def test_partial_ratio():
    base = Toy(n=4000)
    f = LabelFlipDataset(base, num_classes=6, flip_ratio=0.25, seed=3)
    frac = sum(f[i][1] != base[i][1] for i in range(len(base))) / len(base)
    assert 0.22 < frac < 0.28, frac


def test_run_key_tags():
    c = dict(strategy="FedAgain", dataset="DAUDON_MIX", data_distribution="non-iid-label",
             num_clients=10, num_rounds=10, local_epochs=1, corrupt_clients=True,
             corrupt_ratio=0.6, corruption_severity=3, poison_mode="label_flip",
             trust_mode="combined_mult", trust_ema=0.5, val_split="group", seed=42)
    base = make_run_key(c)
    assert make_run_key({**c, "label_flip_ratio": 1.0, "label_flip_val": "poisoned"}) == base
    assert "_lf0.25_" in make_run_key({**c, "label_flip_ratio": 0.25})
    assert "_lfvclean_" in make_run_key({**c, "label_flip_val": "clean"})
    img = {**c, "poison_mode": "image", "label_flip_ratio": 0.25, "label_flip_val": "clean"}
    assert "lf" not in make_run_key(img).replace("label_flip", "")


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            n += 1
            print("ok", name)
    print(f"{n}/{n} passed")
