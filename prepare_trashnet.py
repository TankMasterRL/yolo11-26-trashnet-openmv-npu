#!/usr/bin/env python3
"""
TrashNet Dataset Preparation
============================

Fetches the TrashNet image-classification dataset from HuggingFace
(``garythung/trashnet``) and materialises it as an Ultralytics-compatible
ImageFolder tree under ``datasets/trashnet/{train,val}/<class>/<NNNNNN>.jpg``.

TrashNet is a small (~2,500 images) single-label classification dataset
with 6 classes: cardboard, glass, metal, paper, plastic, trash. It has no
standard train/val split, so we perform a stratified 80/20 split with a
fixed seed for reproducibility.

This script is idempotent — re-running it on a populated dataset directory
is a no-op unless ``--force`` is passed.

Usage:
    python prepare_trashnet.py
    python prepare_trashnet.py --val-fraction 0.15 --seed 42
    python prepare_trashnet.py --force            # re-download / re-split

Requires the ``data`` optional-dependency group:

    uv sync --extra data
"""

from __future__ import annotations

import argparse
import io
import os
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Dataset constants — single source of truth (imported by the training and
# tuning scripts so the class list / on-disk layout / HF dataset id all
# stay aligned automatically).
# ---------------------------------------------------------------------------

TRASHNET_HF_ID = "garythung/trashnet"

# Sorted alphabetically — Ultralytics' ImageFolder loader indexes classes
# by sorted directory name, so this *must* match what `os.listdir` would
# return after ``materialize()`` writes the per-class folders. The
# ``write_labels()`` helper in ``train_and_export.py`` writes a sorted
# copy of this list to ``labels.txt`` so the OpenMV scripts pick up the
# same ordering. Keep this list sorted.
TRASHNET_CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

TRASHNET_DIR = "datasets/trashnet"
DEFAULT_VAL_FRACTION = 0.2
DEFAULT_SEED = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"\n{'='*72}\n  {msg}\n{'='*72}\n")


def is_already_prepared(root: Path) -> bool:
    """
    Return True if ``root`` already contains a populated train/val tree for
    every TrashNet class. Used as the idempotency check so re-running the
    script is a cheap no-op.
    """
    for split in ("train", "val"):
        for cls in TRASHNET_CLASSES:
            d = root / split / cls
            if not d.is_dir():
                return False
            try:
                next(d.iterdir())
            except StopIteration:
                return False
    return True


def load_trashnet(hf_id: str):
    """
    Load the TrashNet split from HuggingFace, returning ``(records,
    image_col, label_col, names)`` where ``records`` is the HF Dataset.

    ``datasets`` is imported lazily and with a clear hint if missing —
    same pattern the tuner uses for the ``ray`` optional extra so the
    base CLI ``--help`` works even without the heavy dependency.
    """
    try:
        from datasets import load_dataset, ClassLabel  # type: ignore
    except ImportError:
        print(
            "ERROR: the 'datasets' library is required for TrashNet prep.\n"
            "Install the data extras with:\n"
            "    uv sync --extra data\n"
            "or directly with pip:\n"
            "    pip install 'datasets>=2.16' 'pillow>=10.0'",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"  Downloading {hf_id} from HuggingFace ...")
    ds = load_dataset(hf_id)

    # TrashNet ships a single 'train' split; we'll re-split ourselves.
    if "train" in ds:
        records = ds["train"]
    else:
        # Fall back to the first available split if the upstream layout changes.
        split_name = next(iter(ds))
        records = ds[split_name]

    cols = records.column_names

    # Image column — HF datasets usually call it 'image'; fall back to first
    # PIL.Image-typed column otherwise.
    image_col = "image" if "image" in cols else None
    if image_col is None:
        for c in cols:
            feat = records.features[c]
            if type(feat).__name__ == "Image":
                image_col = c
                break
    if image_col is None:
        raise RuntimeError(
            f"Could not find an image column in {hf_id}; columns: {cols}"
        )

    # Label column — HF datasets usually call it 'label'.
    label_col = "label" if "label" in cols else None
    if label_col is None:
        for c in cols:
            feat = records.features[c]
            if isinstance(feat, ClassLabel):
                label_col = c
                break
    if label_col is None:
        raise RuntimeError(
            f"Could not find a ClassLabel column in {hf_id}; columns: {cols}"
        )

    feat = records.features[label_col]
    if not isinstance(feat, ClassLabel):
        raise RuntimeError(
            f"Column '{label_col}' is not a ClassLabel: {feat}"
        )
    names = list(feat.names)

    # Sort our expected class list and confirm HF's index→name mapping
    # contains exactly those names (order may differ — that's fine since
    # we materialize by class name).
    if sorted(names) != sorted(TRASHNET_CLASSES):
        raise RuntimeError(
            f"TrashNet class list mismatch.\n"
            f"  Expected (sorted): {sorted(TRASHNET_CLASSES)}\n"
            f"  Got (sorted):      {sorted(names)}"
        )

    print(f"  Loaded {len(records)} records, {len(names)} classes: {names}")
    return records, image_col, label_col, names


def stratified_split(
    records, label_col: str, val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """
    Build train/val index lists with a per-class stratified split.

    ``records`` is a HuggingFace Dataset; we group its row indices by the
    integer label, shuffle each group with a seeded RNG, and slice off
    ``val_fraction`` of each group for validation. This guarantees every
    class is represented in both splits even for the rare classes
    (TrashNet's 'trash' class has only ~130 images).
    """
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = {}
    for i, lbl in enumerate(records[label_col]):
        by_label.setdefault(int(lbl), []).append(i)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for lbl, idxs in by_label.items():
        rng.shuffle(idxs)
        n_val = max(1, int(round(val_fraction * len(idxs))))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def materialize(
    records,
    indices: list[int],
    image_col: str,
    label_col: str,
    names: list[str],
    split_dir: Path,
) -> dict[str, int]:
    """
    Write each indexed sample to ``split_dir/<class_name>/<NNNNNN>.jpg``,
    converting PIL images to RGB before JPEG encoding (TrashNet has a
    few RGBA / L-mode images that would otherwise fail JPEG save).
    Returns a per-class count for the summary table.
    """
    # Pillow is installed transitively via `datasets`, but import it
    # explicitly here so the error message is clear if someone has a
    # broken environment.
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        print(
            "ERROR: Pillow is required to materialize images.\n"
            "Install the data extras with:  uv sync --extra data",
            file=sys.stderr,
        )
        sys.exit(1)

    counts: dict[str, int] = {n: 0 for n in names}
    # Pre-create per-class subdirs so we don't pay the mkdir cost in the
    # hot loop on the ~2.5k samples.
    for n in names:
        (split_dir / n).mkdir(parents=True, exist_ok=True)

    for j, i in enumerate(indices):
        sample = records[i]
        img = sample[image_col]
        lbl = int(sample[label_col])
        cls_name = names[lbl]

        if img.mode != "RGB":
            img = img.convert("RGB")

        out_path = split_dir / cls_name / f"{j:06d}.jpg"
        # ``quality=95`` matches what Ultralytics' own dataset prep uses;
        # the small dataset size makes the disk cost negligible.
        img.save(out_path, format="JPEG", quality=95)
        counts[cls_name] += 1

    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Download the TrashNet image-classification dataset from "
            "HuggingFace and lay it out as an Ultralytics ImageFolder "
            "tree under datasets/trashnet/."
        )
    )
    p.add_argument(
        "--output", type=str, default=TRASHNET_DIR,
        help=f"Output directory for the prepared dataset "
             f"(default: {TRASHNET_DIR})",
    )
    p.add_argument(
        "--val-fraction", type=float, default=DEFAULT_VAL_FRACTION,
        help=f"Fraction of each class to hold out as the validation set "
             f"(default: {DEFAULT_VAL_FRACTION})",
    )
    p.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"Random seed for the stratified split (default: {DEFAULT_SEED})",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-prepare the dataset even if the output directory looks "
             "populated (overwrites existing files in place)",
    )
    p.add_argument(
        "--hf-id", type=str, default=TRASHNET_HF_ID,
        help=f"HuggingFace dataset id (default: {TRASHNET_HF_ID})",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.output)

    log(f"TrashNet preparation → {root}")

    if not args.force and is_already_prepared(root):
        print(
            f"  ℹ  {root} already contains a populated train/val tree for all "
            f"{len(TRASHNET_CLASSES)} classes – skipping (pass --force to "
            f"re-prepare)."
        )
        return

    records, image_col, label_col, names = load_trashnet(args.hf_id)

    print(f"\n  Stratified split (val_fraction={args.val_fraction}, "
          f"seed={args.seed}) ...")
    train_idx, val_idx = stratified_split(
        records, label_col, args.val_fraction, args.seed
    )
    print(f"    train: {len(train_idx)}  val: {len(val_idx)}")

    train_dir = root / "train"
    val_dir = root / "val"

    print("\n  Materializing train split ...")
    train_counts = materialize(
        records, train_idx, image_col, label_col, names, train_dir
    )
    print("  Materializing val split ...")
    val_counts = materialize(
        records, val_idx, image_col, label_col, names, val_dir
    )

    # ----- Summary --------------------------------------------------------
    print(f"\n  {'class':<12} {'train':>8} {'val':>8} {'total':>8}")
    print("  " + "-" * 40)
    for n in TRASHNET_CLASSES:
        t = train_counts.get(n, 0)
        v = val_counts.get(n, 0)
        print(f"  {n:<12} {t:>8} {v:>8} {t + v:>8}")
    print("  " + "-" * 40)
    tr_total = sum(train_counts.values())
    va_total = sum(val_counts.values())
    print(f"  {'TOTAL':<12} {tr_total:>8} {va_total:>8} {tr_total + va_total:>8}")

    print(
        f"\n  ✓ TrashNet ready at {root}\n"
        f"     Pass --data={root} to train_and_export.py / "
        f"tune_hyperparameters.py.\n"
    )


if __name__ == "__main__":
    main()
