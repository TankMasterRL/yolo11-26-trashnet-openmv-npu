#!/usr/bin/env python3
"""
Hyperparameter Tuning for YOLO Classifiers on TrashNet
========================================================================

Drives Ultralytics' built-in Ray Tune integration
(``model.tune(use_ray=True, ...)``) with a TrashNet-tuned classification
search space and an **OptunaSearch** (TPE) algorithm. The search space
covers the classification-relevant knobs (optimiser, dropout, label
smoothing, color/geometric augmentation, auto_augment policy, mixup,
cutmix) and drops everything that only applies to detection (box / cls
/ dfl loss gains, mosaic, copy_paste, close_mosaic, shear).

Ultralytics ≥ 8.4.33 (PR ultralytics/ultralytics#23946) added
``search_alg`` forwarding to ``run_ray_tune``, which is what lets us
pass a pre-instantiated ``OptunaSearch(points_to_evaluate=[...])``
straight through. Previous releases hard-coded
``BasicVariantGenerator`` (random search), so this script used to
build its own ``tune.Tuner`` on top of a custom trainable — that
workaround has been removed.

Ultralytics builds its own ``ASHAScheduler`` internally (time_attr=
"epoch", metric="metrics/accuracy_top1", mode="max", reduction_factor=3)
and wires per-epoch metric reporting into the YOLO training callback,
so trials that underperform are stopped early and ``--iterations``
can be set relatively high.

TensorBoard integration:
    Ultralytics writes per-trial TFEvent logs into each trial's
    training directory (``runs/tune/<name>/.../``). Launch TensorBoard
    against the root output directory to compare every trial of every
    model in one UI:

        tensorboard --logdir runs/tune

    Or point at Ray Tune's own storage (default ``~/ray_results``):

        tensorboard --logdir ~/ray_results

    The script prints the exact commands at the end of the run.

Usage:
    # Default: tune all 4 models, 10 trials each, 30 epochs, grace 10,
    # OptunaSearch TPE, AutoBatch on
    uv run python tune_hyperparameters.py

    # Subset of models, more trials, 1 GPU per trial
    uv run python tune_hyperparameters.py \\
        --models yolo11s yolo26s --iterations 30 --gpu-per-trial 1

    # Push the GPU harder: 85% memory AutoBatch + RAM-cached dataset
    uv run python tune_hyperparameters.py --batch 0.85 --cache ram

    # Two trials per GPU – use a fractional batch so they coexist
    uv run python tune_hyperparameters.py --gpu-per-trial 0.5 --batch 0.4

    # Fall back to plain random search (no Optuna dependency)
    uv run python tune_hyperparameters.py --search-algo random

    # Use a different dataset directory (not a YAML — classification
    # expects an ImageFolder root)
    uv run python tune_hyperparameters.py --data datasets/trashnet --epochs 50

GPU performance knobs:
    ``--batch``     int / -1 / 0<f<1   AutoBatch fraction or fixed
    ``--cache``     ram | disk | none  Dataset cache mode (default: disk)
    ``--workers``   int                Dataloader workers per trial
    ``--gpu-per-trial``  float         Fractional GPU sharing for ASHA

    See README §"GPU performance & autobatching" for the full
    decision matrix and the OOM-avoidance rules when sharing one GPU
    across multiple concurrent trials.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

# Models to tune: (friendly name → Ultralytics weights id).
# Matches ALL_MODELS in train_and_export.py so downstream workflows
# share a consistent set of model keys.
ALL_MODELS = {
    "yolo11n": "yolo11n-cls.pt",
    "yolo11s": "yolo11s-cls.pt",
    "yolo26n": "yolo26n-cls.pt",
    "yolo26s": "yolo26s-cls.pt",
}

# Metric both the ASHA scheduler and OptunaSearch optimise.
# Must match the key Ultralytics reports in ``trainer.metrics`` after
# each validation pass — for classification this is top-1 accuracy.
_METRIC_NAME = "metrics/accuracy_top1"
_METRIC_MODE = "max"


def _trashnet_cls_space():
    """
    TrashNet-focused hyperparameter search space for YOLO classifiers.

    Built around Ultralytics' classification trainer surface area. The
    space is tuned to TrashNet's specifics:

      * **Small dataset** (~2,500 images, 6 classes) — wide ``dropout``,
        ``label_smoothing`` and ``erasing`` ranges so the tuner can
        explore regularisation strengths against overfitting.
      * **No canonical orientation** — top-down trash photos can be
        viewed from any angle, so ``flipud`` ranges over 0–0.5 just
        like ``fliplr`` (Ultralytics' default would pin it at 0).
      * **Background is largely uniform** — ``hsv_*`` ranges are wide
        and ``mixup`` / ``cutmix`` are both enabled with modest upper
        bounds.

    Detection-only knobs (``box``, ``cls``, ``dfl``, ``mosaic``,
    ``copy_paste``, ``close_mosaic``, ``shear``, ``perspective``) are
    deliberately omitted — they have no effect on the classification
    trainer.
    """
    from ray import tune

    return {
        # --- Optimiser -------------------------------------------------
        "lr0":          tune.loguniform(1e-5, 1e-2),
        "lrf":          tune.uniform(0.01, 0.2),
        "momentum":     tune.uniform(0.85, 0.98),
        "weight_decay": tune.uniform(0.0, 5e-4),
        "warmup_epochs":   tune.uniform(0.0, 5.0),
        "warmup_momentum": tune.uniform(0.5, 0.95),

        # --- Regularisation -------------------------------------------
        # Wide ``dropout`` so the tuner can pick the right strength for
        # the model size (the ``-s`` variants overfit at dropout=0 on
        # ~2.5k images; the ``-n`` variants don't need any).
        "dropout":         tune.uniform(0.0, 0.4),
        "label_smoothing": tune.uniform(0.0, 0.2),

        # --- Augmentation ---------------------------------------------
        "hsv_h":    tune.uniform(0.0, 0.03),
        "hsv_s":    tune.uniform(0.3, 0.9),
        "hsv_v":    tune.uniform(0.2, 0.7),
        "degrees":  tune.uniform(0.0, 10.0),
        "translate": tune.uniform(0.0, 0.2),
        "scale":    tune.uniform(0.2, 0.6),
        # No canonical orientation for top-down trash photos — both
        # flips range over the same interval.
        "flipud":   tune.uniform(0.0, 0.5),
        "fliplr":   tune.uniform(0.0, 1.0),
        "erasing":  tune.uniform(0.0, 0.4),
        "auto_augment": tune.choice([
            "randaugment", "autoaugment", "augmix",
        ]),
        # Mixing augmentations.
        "mixup":    tune.uniform(0.0, 0.2),
        "cutmix":   tune.uniform(0.0, 0.3),
    }


def build_search_space(model_key: str):
    """
    Return a Ray Tune search space tailored to ``model_key``.

    Classification is much less recipe-sensitive than YOLO26 detection,
    so all four model variants share a single TrashNet-focused space.
    The function is kept as a per-model dispatcher because:

      * It mirrors the structure of the detection-era tuner (one
        function, called per model) and keeps room for per-variant
        adjustments down the line.
      * ``tune_one_model`` calls it once per model and forwards the
        result straight into ``model.tune(..., space=space)``.
    """
    return _trashnet_cls_space()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ray Tune hyperparameter search for YOLO classifiers on TrashNet"
    )
    p.add_argument(
        "--models", nargs="+", default=list(ALL_MODELS.keys()),
        choices=list(ALL_MODELS.keys()),
        help="Which models to tune (default: all four)",
    )
    p.add_argument(
        "--data", default="datasets/trashnet",
        help="Classification dataset directory (default: datasets/trashnet). "
             "Must contain train/<class> and val/<class> subdirectories.",
    )
    p.add_argument(
        "--epochs", type=int, default=30,
        help="Max epochs per trial (ASHA will stop early – default: 30)",
    )
    p.add_argument(
        "--iterations", type=int, default=10,
        help="Number of Ray Tune trials to sample per model (default: 10)",
    )
    p.add_argument(
        "--grace-period", type=int, default=10,
        help="ASHA grace period in epochs before a trial can be pruned "
             "(default: 10)",
    )
    p.add_argument(
        "--gpu-per-trial", type=float, default=None,
        help="GPUs per trial (fractional allowed, e.g. 0.5 for 2 trials/GPU). "
             "Default: None (auto-detect)",
    )
    p.add_argument(
        "--imgsz", type=int, default=224,
        help="Training image size (default: 224)",
    )
    # ---- GPU performance knobs (forwarded to every Ray Tune trial) --
    # These are the most impactful runtime settings *outside* of the
    # tuned hyperparameter space. Without them, every trial silently
    # falls back to Ultralytics' defaults (batch=16, cache=False),
    # leaving most of the GPU idle.
    p.add_argument(
        "--batch", default=-1,
        help="Per-trial batch size: int N (fixed), -1 (AutoBatch ~60%% "
             "GPU mem, default), or 0<f<1 (AutoBatch f%% GPU mem). "
             "When --gpu-per-trial < 1.0, prefer a *fraction* like 0.4 so "
             "two co-tenant trials don't both reach for 60%% and OOM.",
    )
    p.add_argument(
        "--cache", choices=["ram", "disk", "none"], default="disk",
        help="Per-trial dataset cache mode (default: disk). Ultralytics' "
             "own default is 'none' which re-reads images every epoch — "
             "use 'disk' or 'ram' for a 1.5-3x epoch speedup.",
    )
    p.add_argument(
        "--workers", type=int, default=8,
        help="Dataloader worker processes per trial (default: 8). "
             "Lower this when running many concurrent trials per GPU "
             "to avoid CPU/RAM contention.",
    )
    p.add_argument(
        "--device", type=str, default=None,
        help="CUDA device(s) per trial, e.g. '0' or 'cpu' "
             "(default: auto-detect; Ray sets CUDA_VISIBLE_DEVICES per trial)",
    )
    p.add_argument(
        "--output", default="runs/tune",
        help="Root directory for tuning results (default: runs/tune)",
    )
    p.add_argument(
        "--name-prefix", default="trashnet_raytune",
        help="Experiment name prefix; each model gets '<prefix>_<model>' "
             "(default: trashnet_raytune)",
    )
    p.add_argument(
        "--search-algo",
        choices=["optuna", "random"],
        default="optuna",
        help="Ray Tune search algorithm. 'optuna' uses OptunaSearch "
             "(TPE) with optional warm-starting via "
             "points_to_evaluate; 'random' uses Ray's default "
             "BasicVariantGenerator. Default: optuna",
    )
    args = p.parse_args()
    # Reuse train_and_export.parse_batch so int / -1 / float-fraction
    # all behave identically across the two scripts.
    args.batch = _parse_batch_arg(args.batch)
    return args


def _parse_batch_arg(value):
    """
    Mirror of ``train_and_export.parse_batch`` so the tuning script can
    accept the same int / -1 / 0<f<1 syntax for ``--batch`` without
    a hard import dependency on the sibling module at argparse time.
    """
    if value is None or value == -1:
        return -1
    f = float(value)
    if f == -1.0:
        return -1
    if 0.0 < f < 1.0:
        return f
    return int(f)


def _enable_gpu_fast_path() -> None:
    """
    Flip on cuDNN benchmark + TF32 matmul before any Ray actor starts a
    YOLO trainer. See ``train_and_export.enable_gpu_fast_path`` for the
    full rationale; this is a local copy so the tuner does not have to
    import the sibling module at startup (it does so lazily, on the
    workers, via ``_recipe_seed_for``).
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


def _recipe_seed_for(model_key: str, space: dict) -> list[dict] | None:
    """
    Return any per-model training overrides as an ``OptunaSearch``
    ``points_to_evaluate`` seed, filtered to the keys that actually
    exist in ``space``. Returns ``None`` when no overrides are defined
    for ``model_key`` or the recipe import fails.

    Kept structurally identical to the detection-era warm-start path so
    that any future per-model classification recipe (e.g. larger
    ``dropout`` defaults on a ``-l`` variant) plugs in by adding entries
    to ``train_and_export.MODEL_TRAIN_OVERRIDES``. With the current
    light recipe (just ``dropout=0.1`` for the ``-s`` variants) the
    YOLO11s / YOLO26s sweeps get one seeded trial; the YOLO11n /
    YOLO26n sweeps fall through to a plain cold-start TPE.
    """
    # Import lazily + defensively: train_and_export lives in the repo
    # root next to this script, but Ray Tune workers may have a
    # different cwd, so we also ensure our directory is on sys.path.
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        from train_and_export import MODEL_TRAIN_OVERRIDES
    except Exception:
        return None

    recipe = MODEL_TRAIN_OVERRIDES.get(model_key)
    if not recipe:
        return None
    seed = {k: v for k, v in recipe.items() if k in space}
    return [seed] if seed else None


def tune_one_model(
    model_key: str,
    weights: str,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict | None:
    """
    Run a Ray Tune sweep for a single model via Ultralytics' built-in
    ``model.tune(use_ray=True, ...)`` integration. Trial #0 is seeded
    with ``train_and_export.MODEL_TRAIN_OVERRIDES[model_key]`` when one
    is defined (via ``OptunaSearch(points_to_evaluate=[recipe])``),
    otherwise the sweep cold-starts.

    Ultralytics handles all the Ray Tune plumbing internally (trainable
    dispatch, per-epoch metric reporting callback, ASHA scheduler, and
    RunConfig), so this function is a thin wrapper around:

      1. Build the model-family-aware search space.
      2. Build the search algorithm (OptunaSearch with optional recipe
         seed, or the string ``"random"`` for plain random search).
      3. Call ``YOLO(weights).tune(use_ray=True, space=space,
         search_alg=search_alg, iterations=..., grace_period=...,
         gpu_per_trial=..., data=..., batch=..., cache=..., ...)``.
      4. Extract the best trial from the returned ``ResultGrid``.

    Returns a summary dict (model, name, best metrics + cfg path) on
    success, or None if the sweep failed.
    """
    from ultralytics import YOLO

    exp_name = f"{args.name_prefix}_{model_key}"
    space = build_search_space(model_key)

    # ---- Search algorithm ---------------------------------------------
    # Ultralytics ≥ 8.4.33 resolves a string like "random" / "optuna"
    # internally, but pre-instantiated searchers are also accepted and
    # used as-is. We pre-instantiate OptunaSearch so we can attach any
    # per-model recipe overrides via ``points_to_evaluate`` — the one
    # feature Ultralytics' string resolver does not expose.
    search_alg: object
    search_desc: str
    if args.search_algo == "optuna":
        try:
            from ray.tune.search.optuna import OptunaSearch
        except ImportError:
            print(
                "ERROR: optuna is not installed; install it via\n"
                "    uv sync --extra tune\n"
                "or re-run with --search-algo random to use plain random search.",
                file=sys.stderr,
            )
            return None
        points_to_evaluate = _recipe_seed_for(model_key, space)
        search_alg = OptunaSearch(
            metric=_METRIC_NAME,
            mode=_METRIC_MODE,
            points_to_evaluate=points_to_evaluate,
        )
        if points_to_evaluate:
            search_desc = (
                f"OptunaSearch (TPE, seeded with {model_key} recipe, "
                f"{len(points_to_evaluate[0])} anchors)"
            )
        else:
            search_desc = "OptunaSearch (TPE, cold start)"
    else:
        # Plain random – let Ultralytics resolve the string to its
        # default BasicVariantGenerator.
        search_alg = "random"
        search_desc = "Random (BasicVariantGenerator)"

    # ---- OOM safety net -----------------------------------------------
    # If the user shares one GPU across multiple trials but also leaves
    # --batch on AutoBatch (-1 → 60% GPU mem), each co-tenant trial
    # will independently try to claim 60% and the second one will OOM
    # at startup. Warn loudly and recommend a fractional batch instead.
    # We do not silently override the user's value — they may be
    # running on a beefy multi-GPU host where 60%/60% is fine.
    gpt = args.gpu_per_trial
    if gpt is not None and 0.0 < gpt < 1.0 and args.batch == -1:
        print(
            f"  ⚠  --gpu-per-trial={gpt} with --batch=-1 "
            f"(AutoBatch 60%% mem): co-tenant trials may OOM. "
            f"Consider --batch {round(0.5 * gpt, 2)} "
            f"or a fixed integer batch."
        )

    # ---- Training kwargs forwarded into every trial -------------------
    # Ultralytics' ``run_ray_tune`` merges these into each trial's
    # ``model.train(**config)`` call via ``config.update(train_args)``,
    # so our GPU-utilisation knobs (batch / cache / workers / amp)
    # reach the trainer.
    train_kwargs: dict = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        cache=False if args.cache == "none" else args.cache,
        workers=args.workers,
        amp=True,
        project=str(output_dir),
        name=f"{exp_name}_trial",
        exist_ok=True,
        verbose=False,
    )
    if args.device is not None:
        train_kwargs["device"] = args.device

    print("\n" + "=" * 72)
    print(f" [{model_key}]  Ray Tune sweep → {exp_name}")
    print("=" * 72)
    print(f"  Weights      : {weights}")
    print(f"  Iterations   : {args.iterations}")
    print(f"  Epochs/trial : {args.epochs} (grace={args.grace_period})")
    print(f"  Image size   : {args.imgsz}")
    print(f"  GPU/trial    : {gpt if gpt is not None else 'auto'}")
    print(f"  Batch        : {args.batch}")
    print(f"  Cache / wkrs : {args.cache} / {args.workers}")
    print(f"  Search algo  : {search_desc}")

    # ---- Dispatch into Ultralytics' built-in Ray Tune integration -----
    try:
        result_grid = YOLO(weights).tune(
            use_ray=True,
            space=space,
            search_alg=search_alg,
            iterations=args.iterations,
            grace_period=args.grace_period,
            gpu_per_trial=gpt,
            **train_kwargs,
        )
    except Exception as e:
        print(f"  ✗ Tuning failed for {model_key}: {e}")
        traceback.print_exc()
        return None

    # ---- Extract & persist best trial ---------------------------------
    summary = {"model": model_key, "name": exp_name, "weights": weights}
    try:
        best_result = result_grid.get_best_result(
            metric=_METRIC_NAME, mode=_METRIC_MODE
        )
        best_cfg = best_result.config
        best_metrics = best_result.metrics or {}

        print(f"\n  Best trial config for {model_key}:")
        for k, v in sorted(best_cfg.items()):
            print(f"    {k:20s} = {v}")

        top1 = best_metrics.get(_METRIC_NAME)
        top5 = best_metrics.get("metrics/accuracy_top5")
        if top1 is not None:
            print(f"\n  accuracy_top1 : {top1:.4f}")
        if top5 is not None:
            print(f"  accuracy_top5 : {top5:.4f}")

        best_cfg_path = output_dir / f"{exp_name}_best_hyperparameters.json"
        best_cfg_path.write_text(json.dumps(best_cfg, indent=2, default=str))
        print(f"\n  Best hyperparameters saved to: {best_cfg_path}")

        summary["best_cfg_path"] = str(best_cfg_path)
        summary["accuracy_top1"] = top1
        summary["accuracy_top5"] = top5
    except Exception as e:
        print(f"  Could not extract best trial for {model_key}: {e}")
        print("  Inspect the ResultGrid manually via the saved Ray experiment.")

    return summary


def main() -> None:
    args = parse_args()

    # ------------------------------------------------------------------
    # Dependency checks – Ray Tune + TensorBoard are optional extras
    # ------------------------------------------------------------------
    try:
        import ray  # noqa: F401
        from ray import tune  # noqa: F401
    except ImportError:
        print(
            "ERROR: Ray Tune is not installed.\n"
            "Install the tuning extras with:\n"
            "    uv sync --extra tune\n"
            "or directly with pip:\n"
            "    pip install 'ray[tune]' 'optuna>=3.4' tensorboard",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Flip cuDNN benchmark + TF32 on the *driver* process before any
    # Ray worker is spawned. Workers inherit the env so this propagates.
    _enable_gpu_fast_path()

    print("=" * 72)
    print(" Ray Tune × Ultralytics YOLO × TrashNet")
    print("=" * 72)
    print(f"  Models       : {', '.join(args.models)}")
    print(f"  Data         : {args.data}")
    print(f"  Iterations   : {args.iterations}  (per model)")
    print(f"  Epochs/trial : {args.epochs} (grace={args.grace_period})")
    print(f"  Image size   : {args.imgsz}")
    print(f"  Batch        : {args.batch}")
    print(f"  Cache / wkrs : {args.cache} / {args.workers}")
    print(f"  GPU/trial    : {args.gpu_per_trial if args.gpu_per_trial else 'auto'}")
    print(f"  Device       : {args.device or 'auto'}")
    print(f"  Output       : {output_dir}")
    print(f"  Search algo  : {args.search_algo}")
    print(f"  Search space : TrashNet classification")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Run one Ray Tune sweep per model.
    # Each sweep is independent – a failure in one does not abort the
    # rest; results are collected into a summary printed at the end.
    # ------------------------------------------------------------------
    summaries: list[dict] = []
    for model_key in args.models:
        weights = ALL_MODELS[model_key]
        summary = tune_one_model(model_key, weights, args, output_dir)
        if summary is not None:
            summaries.append(summary)

    # ------------------------------------------------------------------
    # Final summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(" TUNING COMPLETE")
    print("=" * 72)
    if summaries:
        print(f"\n  {'Model':<10} {'top1':>10} {'top5':>10}  Best hyperparameters")
        print("  " + "-" * 68)
        for s in summaries:
            top1 = s.get("accuracy_top1")
            top5 = s.get("accuracy_top5")
            top1_str = f"{top1:.4f}" if top1 is not None else "   -  "
            top5_str = f"{top5:.4f}" if top5 is not None else "   -  "
            cfg_path = s.get("best_cfg_path", "(unavailable)")
            print(f"  {s['model']:<10} {top1_str:>10} {top5_str:>10}  {cfg_path}")
    else:
        print("\n  No successful tuning runs – see errors above.")

    # ------------------------------------------------------------------
    # TensorBoard instructions
    # ------------------------------------------------------------------
    print("\n" + "-" * 72)
    print(" TensorBoard")
    print("-" * 72)
    print("  Ultralytics writes TFEvent logs for every trial of every model.")
    print("  Compare all sweeps in one UI with:")
    print(f"    uv run tensorboard --logdir {output_dir}")
    print("  Or view Ray Tune's own metrics (default ~/ray_results):")
    print("    uv run tensorboard --logdir ~/ray_results")
    print(
        "\n  Next step – re-train each model with its best hyperparameters\n"
        "  by passing the *_best_hyperparameters.json values into\n"
        "  train_and_export.py.\n"
    )


if __name__ == "__main__":
    main()
