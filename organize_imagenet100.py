"""
Organize ImageNet-100 from Kaggle archive into a standard ImageFolder layout.

Source structure (dataset/archive/):
    train.X1/ ... train.X4/  ->  25 classes each (130,000 images total)
    val.X/                   ->  100 classes     (  5,000 images total)

Output (dataset/ImageNet100/):
    train/  ->  70% of all images per class  (~94,500 images)
    val/    ->  30% of all images per class  (~40,500 images)

Reproducible: random seed is fixed at 42.
"""

import os
import random
import shutil

SEED         = 42
TRAIN_RATIO  = 0.7
ARCHIVE_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "archive")
OUTPUT_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "ImageNet100")

random.seed(SEED)

train_sources = ["train.X1", "train.X2", "train.X3", "train.X4"]
val_source    = "val.X"

# ── Step 1: collect all image paths per class ──────────────────────────────
print("Collecting all image paths...")

class_to_files: dict[str, list[str]] = {}

for src in train_sources:
    src_path = os.path.join(ARCHIVE_DIR, src)
    if not os.path.isdir(src_path):
        print(f"  Skip missing: {src_path}")
        continue
    for class_name in os.listdir(src_path):
        class_dir = os.path.join(src_path, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = [os.path.join(class_dir, f) for f in os.listdir(class_dir)]
        class_to_files.setdefault(class_name, []).extend(files)

val_path = os.path.join(ARCHIVE_DIR, val_source)
for class_name in os.listdir(val_path):
    class_dir = os.path.join(val_path, class_name)
    if not os.path.isdir(class_dir):
        continue
    files = [os.path.join(class_dir, f) for f in os.listdir(class_dir)]
    class_to_files.setdefault(class_name, []).extend(files)

n_classes = len(class_to_files)
total_imgs = sum(len(v) for v in class_to_files.values())
print(f"  Found {n_classes} classes, {total_imgs:,} images total")

# ── Step 2: clear and recreate output directories ─────────────────────────
print("Preparing output directories...")
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
train_dir = os.path.join(OUTPUT_DIR, "train")
val_dir   = os.path.join(OUTPUT_DIR, "val")
os.makedirs(train_dir)
os.makedirs(val_dir)

# ── Step 3: split per class and copy ──────────────────────────────────────
print(f"Splitting {TRAIN_RATIO:.0%} train / {1-TRAIN_RATIO:.0%} val and copying...")

train_total = val_total = 0
for i, (class_name, files) in enumerate(sorted(class_to_files.items()), 1):
    random.shuffle(files)
    split_idx   = max(1, int(len(files) * TRAIN_RATIO))
    train_files = files[:split_idx]
    val_files   = files[split_idx:]

    dst_train = os.path.join(train_dir, class_name)
    dst_val   = os.path.join(val_dir,   class_name)
    os.makedirs(dst_train, exist_ok=True)
    os.makedirs(dst_val,   exist_ok=True)

    for j, src in enumerate(train_files):
        ext  = os.path.splitext(src)[1]
        dst  = os.path.join(dst_train, f"{class_name}_{j:05d}{ext}")
        shutil.copy2(src, dst)

    for j, src in enumerate(val_files):
        ext  = os.path.splitext(src)[1]
        dst  = os.path.join(dst_val, f"{class_name}_{j:05d}{ext}")
        shutil.copy2(src, dst)

    train_total += len(train_files)
    val_total   += len(val_files)

    if i % 10 == 0 or i == n_classes:
        print(f"  [{i:3d}/{n_classes}] {class_name}  "
              f"train={len(train_files)}  val={len(val_files)}")

# ── Summary ────────────────────────────────────────────────────────────────
print(f"\nDataset ready at: {OUTPUT_DIR}")
print(f"  train/ -> {len(os.listdir(train_dir))} classes, {train_total:,} images")
print(f"  val/   -> {len(os.listdir(val_dir))} classes, {val_total:,} images")
print(f"  Ratio  -> {train_total/(train_total+val_total):.1%} / "
      f"{val_total/(train_total+val_total):.1%}")