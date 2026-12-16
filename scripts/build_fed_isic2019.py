"""
Build the Fed-ISIC2019 dataset (FLamby; du Terrail et al., NeurIPS 2022 D&B)
for this framework.

Inputs (data/fed_isic2019/):
  raw/ISIC_2019_Training_Input.zip   ISIC 2019 training images
                                     (https://isic-archive.s3.amazonaws.com/challenges/2019/)
  flamby_src/.../train_test_split    FLamby's official split: image, target,
                                     center (0-5), fold (train/test)
Outputs:
  data/fed_isic2019/preprocessed/<image>.jpg
  data/fed_isic2019/fed_isic2019_split.csv   image, target, center, fold

Preprocessing follows FLamby's resize_images.py: shorter side resized to 224 px
(bilinear, aspect ratio kept) and "Shades of Gray" colour constancy (p=6). One
deliberate difference: the colour-constancy output is clipped to [0, 255]
before the cast to uint8, where FLamby casts directly (platform-dependent
overflow). Only the 23,247 images of the official split are kept.
"""
import csv
import io
import os
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data", "fed_isic2019")
ZIP = os.path.join(BASE, "raw", "ISIC_2019_Training_Input.zip")
SPLIT = os.path.join(BASE, "flamby_src", "flamby", "datasets", "fed_isic2019",
                     "dataset_creation_scripts", "train_test_split")
OUT_DIR = os.path.join(BASE, "preprocessed")
OUT_CSV = os.path.join(BASE, "fed_isic2019_split.csv")
SIZE = 224


def color_constancy(img, power=6):
    """Shades-of-Gray colour constancy (FLamby/melonama), output clipped."""
    img = img.astype("float32")
    rgb_vec = np.power(np.mean(np.power(img, power), (0, 1)), 1 / power)
    rgb_vec = rgb_vec / np.sqrt(np.sum(np.power(rgb_vec, 2.0)))
    rgb_vec = 1 / (rgb_vec * np.sqrt(3))
    return np.clip(img * rgb_vec, 0, 255).astype(np.uint8)


def process(args):
    name, data = args
    out = os.path.join(OUT_DIR, name + ".jpg")
    if os.path.exists(out):
        return name
    img = Image.open(io.BytesIO(data)).convert("RGB")
    ratio = SIZE / min(img.size)
    img = img.resize(tuple(int(x * ratio) for x in img.size), resample=Image.BILINEAR)
    Image.fromarray(color_constancy(np.array(img))).save(out, quality=95)
    return name


def main():
    rows = list(csv.DictReader(open(SPLIT)))
    wanted = {r["image"] for r in rows}
    os.makedirs(OUT_DIR, exist_ok=True)
    zf = zipfile.ZipFile(ZIP)
    members = {os.path.splitext(os.path.basename(n))[0]: n for n in zf.namelist()
               if n.lower().endswith(".jpg")}
    missing = wanted - set(members)
    if missing:
        sys.exit(f"{len(missing)} images of the split are not in the archive, e.g. {sorted(missing)[:3]}")

    def jobs():
        for name in sorted(wanted):
            yield name, zf.read(members[name])

    done = 0
    with Pool(8) as pool:
        for _ in pool.imap_unordered(process, jobs(), chunksize=32):
            done += 1
            if done % 2000 == 0:
                print(f"  {done}/{len(wanted)}", flush=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "target", "center", "fold"])
        for r in rows:
            w.writerow([r["image"], r["target"], r["center"], r["fold"]])
    print(f"wrote {done} images to {OUT_DIR} and {OUT_CSV}")


if __name__ == "__main__":
    main()
