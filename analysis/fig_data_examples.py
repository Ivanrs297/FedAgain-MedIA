"""Data figures of the manuscript (round 2): Fed-ISIC2019 samples and examples of
the endoscopy-specific image corruptions at every severity.

Uses only public data (MyStone, Fed-ISIC2019), at the resolution the model sees
(MyStone patches 256x256; ISIC images centre-cropped to 224x224), and the same
corruption functions as the training pipeline (endoscopycorruptions, the default
CORRUPTION_LIBRARY of src/dataset.py:CorruptedDataset). Noise is seeded, so the figure is reproducible.

  python analysis/fig_data_examples.py
  -> results_v2/analysis/final/paper/figures/{isic_samples.png, corruption_examples.png}
"""
import csv
import glob
import os
import sys

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.dataset import FED_ISIC2019_CLASSES, corruption_backend  # noqa: E402

corrupt, _ = corruption_backend("endoscopy")

OUT = os.path.join(ROOT, "results_v2", "analysis", "final", "paper", "figures")
ISIC = os.path.join(ROOT, "data", "fed_isic2019")
MYSTONE = os.path.join(ROOT, "data", "MyStone", "MyStone (w256, 1k)", "test")
CLASS_NAME = {"MEL": "melanoma", "NV": "nevus", "BCC": "basal cell carc.", "AK": "actinic keratosis",
              "BKL": "benign keratosis", "DF": "dermatofibroma", "VASC": "vascular lesion",
              "SCC": "squamous cell carc."}
CORRUPTIONS = [("specular_reflection", "specular refl."), ("darkness", "darkness"),
               ("lens_distortion", "lens distortion"), ("color_changes", "colour changes"),
               ("motion_blur", "motion blur"), ("iso_noise", "ISO noise")]


def isic_image(name):
    im = Image.open(os.path.join(ISIC, "preprocessed", name + ".jpg")).convert("RGB")
    w, h = im.size
    s = 224
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def isic_rows():
    rows = [r for r in csv.DictReader(open(os.path.join(ISIC, "fed_isic2019_split.csv"))) if r["fold"] == "train"]
    rng = np.random.RandomState(0)
    by_class = {c: [r for r in rows if int(r["target"]) == c] for c in range(8)}
    by_centre = {c: [r for r in rows if int(r["center"]) == c] for c in range(6)}
    cls = [by_class[c][rng.randint(len(by_class[c]))]["image"] for c in range(8)]
    cen = [by_centre[c][rng.randint(len(by_centre[c]))] for c in range(6)]
    n_centre = {c: len(by_centre[c]) for c in range(6)}
    return cls, cen, n_centre


def fig_isic():
    cls, cen, n_centre = isic_rows()
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.6))
    for j, name in enumerate(cls):
        axes[0, j].imshow(isic_image(name))
        axes[0, j].set_title(f"{FED_ISIC2019_CLASSES[j]}\n{CLASS_NAME[FED_ISIC2019_CLASSES[j]]}", fontsize=11)
    for j, r in enumerate(cen):
        axes[1, j + 1].imshow(isic_image(r["image"]))
        axes[1, j + 1].set_title(f"centre {r['center']}\n({n_centre[int(r['center'])]:,} train)", fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    for ax in (axes[1, 0], axes[1, 7]):
        ax.axis("off")
    axes[0, 0].set_ylabel("one per class", fontsize=12)
    axes[1, 1].set_ylabel("one per centre", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "isic_samples.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def corrupted(img, name, sev, seed):
    np.random.seed(seed)
    return np.uint8(np.clip(corrupt(np.asarray(img), corruption_name=name, severity=sev), 0, 255))


def fig_corruptions():
    stone = Image.open(sorted(glob.glob(os.path.join(MYSTONE, "7_Subtype_UA_IIIa", "patch", "*")))[0]).convert("RGB")
    stone = stone.resize((256, 256)) if stone.size != (256, 256) else stone
    cls, _, _ = isic_rows()
    skin = isic_image(cls[0])                       # the melanoma sample of fig_isic
    fig, axes = plt.subplots(len(CORRUPTIONS), 13, figsize=(17, 8.6),
                             gridspec_kw=dict(width_ratios=[1] * 6 + [0.18] + [1] * 6))
    for i, (cname, label) in enumerate(CORRUPTIONS):
        for blk, img in ((0, stone), (7, skin)):
            for j in range(6):
                ax = axes[i, blk + j]
                ax.imshow(img if j == 0 else corrupted(img, cname, j, seed=i * 10 + j))
                ax.set_xticks([]), ax.set_yticks([])
                if i == 0:
                    ax.set_title("clean" if j == 0 else f"severity {j}", fontsize=11)
            axes[i, blk].set_ylabel(label, fontsize=11)
        axes[i, 6].axis("off")
    fig.text(0.27, 1.0, "(a) kidney stone patch (MyStone, uric acid IIIa)", ha="center", fontsize=13)
    fig.text(0.76, 1.0, "(b) dermoscopic image (Fed-ISIC2019, melanoma)", ha="center", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(os.path.join(OUT, "corruption_examples.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_isic()
    fig_corruptions()
    print("->", OUT)
