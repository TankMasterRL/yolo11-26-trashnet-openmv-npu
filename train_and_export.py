#!/usr/bin/env python3
"""
YOLO Image Classification Training Pipeline for OpenMV AE3 & N6
================================================================

Trains YOLO11n-cls, YOLO11s-cls, YOLO26n-cls, YOLO26s-cls on the
TrashNet dataset, exports INT8 TFLite models, then compiles
NPU-optimised images for:

  - OpenMV AE3  (Alif Ensemble E3 / Ethos-U55)  → Vela-compiled TFLite
  - OpenMV N6   (STM32N6 / Neural-ART NPU)       → stedgeai network binary

Usage:
    python prepare_trashnet.py                       # one-time dataset prep
    python train_and_export.py                       # full pipeline
    python train_and_export.py --skip-train          # export only (re-uses best.pt)
    python train_and_export.py --models yolo11n      # single model
    python train_and_export.py --imgsz 192           # custom input size

Requirements:
    pip install ultralytics ethos-u-vela             # vela for AE3
    # stedgeai CLI from ST must be on PATH for N6    # or skip N6 compilation

TrashNet classes (6):
    cardboard, glass, metal, paper, plastic, trash
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Dataset constants live in prepare_trashnet.py — single source of truth so
# the class list, on-disk layout, and labels.txt stay aligned automatically.
from prepare_trashnet import TRASHNET_CLASSES, TRASHNET_DIR

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Models to train: (friendly name, Ultralytics model id).
# ``-cls`` variants are the classification heads of YOLO11 / YOLO26.
ALL_MODELS = {
    "yolo11n": "yolo11n-cls.pt",
    "yolo11s": "yolo11s-cls.pt",
    "yolo26n": "yolo26n-cls.pt",
    "yolo26s": "yolo26s-cls.pt",
}

# Board-specific export targets
BOARDS = {
    "ae3": {
        "description": "OpenMV AE3 – Alif Ensemble E3, Ethos-U55 NPU",
        "npu_tool": "vela",
        # Ethos-U55 256 MAC config matching the AE3 primary NPU
        "vela_args": [
            "--accelerator-config", "ethos-u55-256",
            "--system-config", "Ethos_U55_High_End_Embedded",
            "--memory-mode", "Shared_Sram",
            "--optimise", "Performance",
        ],
    },
    "n6": {
        "description": "OpenMV N6 – STM32N6, ST Neural-ART 600 GOPS NPU",
        "npu_tool": "stedgeai",
        "stedgeai_args": [
            "--target", "stm32n6",
            "--input-data-type", "uint8",
            "--inputs-ch-position", "chlast",
        ],
    },
}

# Default training hyper-parameters (tuned for TrashNet classification).
#
# GPU-utilisation knobs (``batch`` / ``cache`` / ``workers``) are listed
# here as the safe defaults but are also overridable from the CLI – see
# the ``--batch`` / ``--cache`` / ``--workers`` / ``--device`` flags in
# ``parse_args`` and the "GPU performance & autobatching" section of the
# README for the trade-offs. ``batch=-1`` runs Ultralytics' AutoBatch
# helper which sizes the batch to ~60% of free GPU memory; passing a
# float in (0, 1) on the CLI (e.g. ``--batch 0.85``) targets that
# fraction instead, which is the most reliable single-knob speedup on a
# dedicated GPU.
#
# For TrashNet specifically, the dataset is small (~2,500 images / 6
# classes) and trash photos are taken top-down on a uniform background,
# so we set ``flipud`` and ``erasing`` relatively high — there's no
# canonical orientation and random erasing is cheap regularization on a
# small dataset. ``auto_augment="randaugment"`` adds Ultralytics'
# default classification augmentation policy on top.
DEFAULT_TRAIN_ARGS = dict(
    data=TRASHNET_DIR,
    epochs=100,
    patience=20,
    batch=-1,            # auto-batch (~60% GPU memory; CLI-overridable)
    imgsz=224,           # classification standard
    optimizer="auto",
    cos_lr=True,
    amp=True,            # mixed precision – major GPU speedup, default on
    cache="disk",
    workers=8,
    verbose=True,
    exist_ok=True,
    # --- Classification augmentation ---------------------------------
    hsv_h=0.015,
    hsv_s=0.4,
    hsv_v=0.4,
    fliplr=0.5,
    flipud=0.5,          # raised: no canonical orientation for top-down trash photos
    erasing=0.4,         # raised: cheap regularization on a small dataset
    auto_augment="randaugment",
)

# TFLite export parameters (INT8 quantisation with calibration data)
DEFAULT_EXPORT_ARGS = dict(
    format="tflite",
    int8=True,
    data=TRASHNET_DIR,   # calibration data
)

# ---------------------------------------------------------------------------
# Per-model training overrides
# ---------------------------------------------------------------------------
#
# Light classification recipe: TrashNet is small (~2.5k images) so the
# ``-s`` variants — which have ~9M params vs the ``-n`` variants' ~2.5M —
# overfit quickly. ``dropout=0.1`` curbs that without affecting the nano
# models, which generalise fine without it. Anything not listed falls
# back to ``DEFAULT_TRAIN_ARGS`` above.
#
# Kept as a top-level symbol because ``tune_hyperparameters.py`` imports
# it for the ``_recipe_seed_for`` warm-start path even on classification
# — when the table is empty for a given model, no seed is added (the
# tuner degrades to a plain cold-start sweep).
MODEL_TRAIN_OVERRIDES: dict[str, dict] = {
    "yolo11n": dict(),
    "yolo11s": dict(dropout=0.1),
    "yolo26n": dict(),
    "yolo26s": dict(dropout=0.1),
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"\n{'='*72}\n  {msg}\n{'='*72}\n")


def which(tool: str) -> str | None:
    """Return path to tool or None."""
    return shutil.which(tool)


def parse_batch(value):
    """
    Parse a ``--batch`` argument supporting Ultralytics' three modes:

      * ``-1``               → AutoBatch to ~60% of free GPU memory
                               (Ultralytics' default safe target).
      * ``0 < f < 1``        → AutoBatch to ``f`` * free GPU memory,
                               e.g. ``0.85`` for 85% (more aggressive).
      * positive integer N   → fixed batch size of N images.

    Floats outside (0, 1) are coerced to int so e.g. ``--batch 32`` is
    accepted as a fixed batch even when typed as ``32.0``.
    """
    if value is None:
        return -1
    f = float(value)
    if f == -1.0:
        return -1
    if 0.0 < f < 1.0:
        return f
    return int(f)


def enable_gpu_fast_path() -> None:
    """
    Enable cuDNN benchmark + TF32 matmul for maximum CUDA throughput.

    Ultralytics already turns on AMP autocast (``amp=True``) and
    pinned-memory dataloaders by default. The two extra knobs we toggle
    here are the ones it does **not** flip:

      * ``torch.backends.cudnn.benchmark = True`` — picks the fastest
        cuDNN convolution algorithm per input shape. Worth ~5-15% on
        fixed-resolution training.
      * ``torch.set_float32_matmul_precision("high")`` — enables TF32
        matmuls on Ampere+ GPUs (A100, L4, T4-next, RTX 30xx/40xx),
        ~20% faster than full FP32 with no measurable accuracy impact
        at YOLO scale.

    Both are no-ops on CPU and on GPUs that don't support them, so it
    is safe to call unconditionally at the top of ``main``.
    """
    try:
        import torch
    except Exception:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    try:
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info()
        print(
            f"  GPU fast path: {name}  "
            f"({free / 1e9:.1f} / {total / 1e9:.1f} GB free) "
            f"– cuDNN benchmark on, TF32 matmul on"
        )
    except Exception:
        pass


def run_cmd(cmd: list[str], cwd: str | None = None) -> int:
    """Run a subprocess, stream stdout/stderr, return exit code."""
    print(f"  → {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    return result.returncode


# ---------------------------------------------------------------------------
# Step 1: Training
# ---------------------------------------------------------------------------

def train_model(
    model_name: str,
    pretrained: str,
    imgsz: int,
    epochs: int,
    project_dir: Path,
    *,
    batch=-1,
    cache: str | bool = "disk",
    workers: int = 8,
    device: str | None = None,
) -> Path:
    """Train one YOLO classifier on TrashNet. Returns path to best.pt."""
    from ultralytics import YOLO

    # Pre-train guard: classification ``data=`` is a directory (ImageFolder)
    # not a YAML. Surface a clear error early instead of letting Ultralytics
    # complain about a missing dataset deep inside its loader.
    data_dir = Path(DEFAULT_TRAIN_ARGS["data"])
    train_dir = data_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(
            f"TrashNet train split not found at {train_dir}. "
            f"Run `python prepare_trashnet.py` first to download and "
            f"materialize the dataset."
        )

    log(f"TRAINING {model_name} on TrashNet ({epochs} epochs, imgsz={imgsz})")

    model = YOLO(pretrained)

    # Start from the TrashNet-tuned classification baseline, then layer
    # any per-model overrides (e.g. dropout on the ``-s`` variants).
    train_args = {**DEFAULT_TRAIN_ARGS}
    overrides = MODEL_TRAIN_OVERRIDES.get(model_name)
    if overrides:
        print(f"  Applying {model_name} training recipe overrides "
              f"({len(overrides)} hyperparameters)")
        train_args.update(overrides)

    train_args["imgsz"] = imgsz
    train_args["epochs"] = epochs
    train_args["project"] = str(project_dir)
    train_args["name"] = model_name

    # GPU-utilisation knobs (CLI-overridable). See ``parse_batch`` and
    # ``enable_gpu_fast_path`` for the rationale.
    train_args["batch"] = batch
    train_args["cache"] = cache
    train_args["workers"] = workers
    if device is not None:
        train_args["device"] = device

    print(
        f"  Runtime: batch={batch}  cache={cache}  workers={workers}  "
        f"device={device or 'auto'}"
    )

    model.train(**train_args)

    best_pt = project_dir / model_name / "weights" / "best.pt"
    assert best_pt.exists(), f"Training failed – {best_pt} not found"
    print(f"  ✓ Best weights: {best_pt}")
    return best_pt


# ---------------------------------------------------------------------------
# Step 2: TFLite INT8 Export
# ---------------------------------------------------------------------------

def export_tflite_int8(
    best_pt: Path,
    model_name: str,
    imgsz_export: int,
    output_dir: Path,
) -> Path:
    """Export trained model to INT8 TFLite. Returns path to .tflite file."""
    from ultralytics import YOLO

    log(f"EXPORTING {model_name} → TFLite INT8 (imgsz={imgsz_export})")

    model = YOLO(str(best_pt))
    export_args = {**DEFAULT_EXPORT_ARGS}
    export_args["imgsz"] = imgsz_export

    result_path = model.export(**export_args)

    # Ultralytics places the tflite alongside best.pt or in a _saved_model dir
    result_path = Path(result_path)

    # Copy to our organised output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    dst = output_dir / f"{model_name}_int8.tflite"
    shutil.copy2(result_path, dst)
    print(f"  ✓ TFLite INT8: {dst}  ({dst.stat().st_size / 1024:.0f} KB)")
    return dst


# ---------------------------------------------------------------------------
# Step 3a: Vela Compilation (AE3 – Ethos-U55)
# ---------------------------------------------------------------------------

def compile_vela(tflite_path: Path, model_name: str, output_dir: Path) -> Path | None:
    """Compile INT8 TFLite with Arm Vela for AE3 Ethos-U55 NPU."""
    log(f"COMPILING {model_name} with Vela for OpenMV AE3 (Ethos-U55)")

    if not which("vela"):
        print("  ⚠  'vela' not found on PATH – install with: pip install ethos-u-vela")
        print("     Skipping AE3 NPU compilation.")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "vela",
        str(tflite_path),
        "--output-dir", str(output_dir),
        *BOARDS["ae3"]["vela_args"],
    ]
    rc = run_cmd(cmd)
    if rc != 0:
        print(f"  ✗ Vela compilation failed (exit {rc})")
        return None

    # Vela output name: <stem>_vela.tflite
    vela_out = output_dir / f"{tflite_path.stem}_vela.tflite"
    if vela_out.exists():
        print(f"  ✓ Vela model: {vela_out}  ({vela_out.stat().st_size / 1024:.0f} KB)")
        return vela_out

    # Try alternative naming
    for f in output_dir.glob("*.tflite"):
        print(f"  ✓ Vela model: {f}  ({f.stat().st_size / 1024:.0f} KB)")
        return f

    print("  ✗ No Vela output found")
    return None


# ---------------------------------------------------------------------------
# Step 3b: STEdgeAI Compilation (N6 – ST Neural-ART)
# ---------------------------------------------------------------------------

def compile_stedgeai(
    tflite_path: Path, model_name: str, output_dir: Path
) -> Path | None:
    """Compile INT8 TFLite with STEdgeAI for OpenMV N6 Neural-ART NPU."""
    log(f"COMPILING {model_name} with STEdgeAI for OpenMV N6 (Neural-ART)")

    stedgeai_bin = which("stedgeai") or which("stedgeai.exe")
    if not stedgeai_bin:
        print("  ⚠  'stedgeai' not found on PATH.")
        print("     Install STM32Cube.AI / X-CUBE-AI and add Utilities/ to PATH.")
        print("     Skipping N6 NPU compilation – the INT8 TFLite can still be")
        print("     loaded directly by OpenMV N6 firmware (with CPU fallback).")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a minimal neural-art JSON config for the OpenMV N6 profile
    neuralart_cfg = {
        "Profiles": {
            "default": {
                "options": (
                    "--native-float --mvei --cache-maintenance "
                    "--Ocache-opt --enable-virtual-mem-pools --Os --Oauto"
                ),
            }
        }
    }
    cfg_path = output_dir / "neuralart_openmv_n6.json"
    cfg_path.write_text(json.dumps(neuralart_cfg, indent=2))

    cmd = [
        stedgeai_bin,
        "generate",
        "--model", str(tflite_path),
        "--st-neural-art", f"default@{cfg_path}",
        *BOARDS["n6"]["stedgeai_args"],
    ]
    rc = run_cmd(cmd, cwd=str(output_dir))
    if rc != 0:
        print(f"  ✗ STEdgeAI compilation failed (exit {rc})")
        return None

    # stedgeai outputs to st_ai_output/ with .raw network binary + .h headers
    st_out = output_dir / "st_ai_output"
    if st_out.exists():
        raw_files = list(st_out.glob("*.raw"))
        if raw_files:
            print(f"  ✓ Neural-ART binary: {raw_files[0]}")
            return raw_files[0]

    print("  ℹ  No .raw binary found – the INT8 TFLite will still work on")
    print("     OpenMV N6 (firmware handles NPU acceleration automatically).")
    return None


# ---------------------------------------------------------------------------
# Step 4: Generate labels file
# ---------------------------------------------------------------------------

def write_labels(output_dir: Path) -> Path:
    """
    Write TrashNet labels.txt for OpenMV.

    The list is written sorted so the on-disk class-index order matches
    Ultralytics' ImageFolder loader (which indexes by sorted directory
    name) — see CLAUDE.md §Gotchas for why this matters.
    """
    labels_path = output_dir / "labels.txt"
    labels_path.write_text("\n".join(sorted(TRASHNET_CLASSES)) + "\n")
    print(f"  ✓ Labels: {labels_path}")
    return labels_path


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train YOLO classifiers on TrashNet and export for OpenMV AE3/N6"
    )
    p.add_argument(
        "--models", nargs="+", default=list(ALL_MODELS.keys()),
        choices=list(ALL_MODELS.keys()),
        help="Which models to train/export (default: all four)",
    )
    p.add_argument("--imgsz", type=int, default=224, help="Training image size")
    p.add_argument(
        "--imgsz-export", type=int, default=None,
        help="Export image size (default: 224 for all models)"
    )
    p.add_argument("--epochs", type=int, default=100, help="Training epochs")
    # ---- GPU performance knobs --------------------------------------
    p.add_argument(
        "--batch", type=parse_batch, default=-1,
        help="Batch size: int N (fixed), -1 (AutoBatch ~60%% GPU mem, "
             "default), or 0<f<1 (AutoBatch f%% GPU mem, e.g. 0.85)",
    )
    p.add_argument(
        "--cache", choices=["ram", "disk", "none"], default="disk",
        help="Dataset cache mode (default: disk; 'ram' is fastest if "
             "the dataset + augmentations fit in host RAM)",
    )
    p.add_argument(
        "--workers", type=int, default=8,
        help="Dataloader worker processes per GPU (default: 8; raise on "
             "high-core hosts, lower on RAM-constrained Colab runtimes)",
    )
    p.add_argument(
        "--device", type=str, default=None,
        help="CUDA device(s) for training, e.g. '0', '0,1', or 'cpu' "
             "(default: auto-detect; multi-GPU triggers DDP)",
    )
    p.add_argument(
        "--skip-train", action="store_true",
        help="Skip training, only export from existing best.pt"
    )
    p.add_argument(
        "--skip-npu", action="store_true",
        help="Skip NPU compilation (Vela / STEdgeAI)"
    )
    p.add_argument(
        "--project", type=str, default="runs/trashnet",
        help="Project directory for training outputs"
    )
    p.add_argument(
        "--output", type=str, default="export",
        help="Root output directory for exported models"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = Path(args.project)
    output_root = Path(args.output)

    # Determine per-model export size — for classification all four models
    # share the same 224 default since the NPU memory budget that drove
    # the old 256/320 split no longer applies (whole-frame classification
    # has a much smaller activation footprint than detection).
    def get_export_imgsz(model_name: str) -> int:
        if args.imgsz_export is not None:
            return args.imgsz_export
        return 224

    log("YOLO × TrashNet → OpenMV NPU Pipeline")
    print(f"  Models : {', '.join(args.models)}")
    print(f"  Epochs : {args.epochs}")
    print(f"  Train sz: {args.imgsz}")
    print(f"  Project: {project_dir}")
    print(f"  Output : {output_root}")

    # Flip on cuDNN benchmark + TF32 before any CUDA work happens.
    enable_gpu_fast_path()

    # Translate "none" sentinel into Ultralytics' False (cache disabled).
    cache_arg: str | bool = False if args.cache == "none" else args.cache

    # Write labels once
    output_root.mkdir(parents=True, exist_ok=True)
    write_labels(output_root)

    for model_name in args.models:
        pretrained = ALL_MODELS[model_name]
        export_imgsz = get_export_imgsz(model_name)

        # --- Train --------------------------------------------------------
        best_pt = project_dir / model_name / "weights" / "best.pt"
        if not args.skip_train:
            best_pt = train_model(
                model_name, pretrained, args.imgsz, args.epochs, project_dir,
                batch=args.batch,
                cache=cache_arg,
                workers=args.workers,
                device=args.device,
            )
        else:
            if not best_pt.exists():
                print(f"  ✗ {best_pt} not found – cannot skip training")
                continue
            print(f"  ℹ  Re-using existing weights: {best_pt}")

        # --- Export TFLite INT8 -------------------------------------------
        tflite_dir = output_root / "tflite"
        tflite_path = export_tflite_int8(
            best_pt, model_name, export_imgsz, tflite_dir
        )

        if args.skip_npu:
            continue

        # --- Compile for AE3 (Vela) --------------------------------------
        ae3_dir = output_root / "ae3" / model_name
        compile_vela(tflite_path, model_name, ae3_dir)

        # Also copy the raw INT8 TFLite for AE3 (fallback / CPU mode)
        shutil.copy2(tflite_path, ae3_dir / tflite_path.name)

        # --- Compile for N6 (STEdgeAI) -----------------------------------
        n6_dir = output_root / "n6" / model_name
        compile_stedgeai(tflite_path, model_name, n6_dir)

        # Also copy the raw INT8 TFLite for N6 (firmware loads it directly)
        n6_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tflite_path, n6_dir / tflite_path.name)

    # --- Summary ----------------------------------------------------------
    log("PIPELINE COMPLETE")
    print("Output directory structure:")
    for dirpath, dirnames, filenames in os.walk(output_root):
        depth = dirpath.replace(str(output_root), "").count(os.sep)
        indent = "  " * (depth + 1)
        print(f"{indent}{os.path.basename(dirpath)}/")
        sub_indent = "  " * (depth + 2)
        for f in sorted(filenames):
            fpath = Path(dirpath) / f
            size_kb = fpath.stat().st_size / 1024
            print(f"{sub_indent}{f}  ({size_kb:.0f} KB)")

    print(
        "\n  Next steps:\n"
        "  1. Copy the model .tflite (or _vela.tflite for AE3) + labels.txt\n"
        "     to your OpenMV Cam's internal flash or SD card.\n"
        "  2. Upload the matching MicroPython script from openmv-scripts/.\n"
        "  3. Run from OpenMV IDE or on boot.\n"
    )


if __name__ == "__main__":
    main()
