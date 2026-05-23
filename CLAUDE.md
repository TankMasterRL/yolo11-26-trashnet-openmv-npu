# CLAUDE.md

Guidance for Claude Code (and other LLM agents) working in this repo.

## What this project is

End-to-end pipeline that **trains** YOLO11n-cls / YOLO11s-cls /
YOLO26n-cls / YOLO26s-cls on the **TrashNet** image-classification
dataset (~2,500 photos across 6 classes — cardboard, glass, metal,
paper, plastic, trash), **exports** them to INT8 TFLite, **compiles**
NPU-optimised binaries, and ships ready-to-run **OpenMV MicroPython**
scripts for on-device whole-frame classification on two boards:

- **OpenMV AE3** — Alif Ensemble E3 / dual Ethos-U55 NPU, compiled via
  **Arm Vela** → `*_vela.tflite`.
- **OpenMV N6** — STM32N6 / ST Neural-ART NPU, compiled via **STEdgeAI**
  → `*_int8.tflite` (firmware auto-routes ops to the NPU).

It is a **script collection**, not an installable package
(`pyproject.toml` sets `[tool.uv] package = false`). Treat
`prepare_trashnet.py`, `train_and_export.py`, and
`tune_hyperparameters.py` as the real entry points; everything else
supports them.

## Repo layout

```
.
├── prepare_trashnet.py        # One-time TrashNet fetch + 80/20 stratified split
├── train_and_export.py        # Train + INT8 TFLite export + Vela / STEdgeAI compile
├── tune_hyperparameters.py    # Ray Tune (Optuna TPE + ASHA) sweep
├── pyproject.toml             # Single source of truth for deps + extras
├── docker/Dockerfile          # GPU image: ultralytics/ultralytics + uv layer
├── docker-compose.yml         # Services: prepare / train / tune / export / tensorboard / shell
├── notebooks/trashnet_pipeline.ipynb   # End-to-end Colab/Paperspace notebook
├── openmv-scripts/
│   ├── classifier.py          # Shared MicroPython smoother + overlay module
│   ├── ae3/main_yolo*.py      # Per-model AE3 entry points (4 scripts)
│   └── n6/main_yolo*.py       # Per-model N6 entry points (4 scripts)
└── README.md                  # Long-form user docs (architecture + recipes)
```

There is **no test suite, linter, formatter, or pre-commit hook** in
this repo. Don't fabricate one. Validation = `python -c "import ast; ..."`
syntax checks and `--help` smoke tests on the three CLIs.

## Toolchain

- **Python 3.14** (`.python-version`).
- **uv** for dependency management. Optional-dependency groups defined
  in `pyproject.toml`:
  - `ae3` → `ethos-u-vela` (AE3 NPU compiler)
  - `data` → `datasets`, `pillow` (HuggingFace TrashNet fetch + prep)
  - `tune` → `ray[tune]`, `optuna`, `tensorboard`
  - `export` → full TFLite INT8 chain (`tensorflow`, `tf_keras`, `onnx`,
    `onnx2tf`, `onnxslim`, `onnxruntime`, `ai-edge-litert`, `protobuf`, ...)
  - `all` → everything pip-installable
- **STEdgeAI** is proprietary (ST), download separately and bind-mount
  at `/opt/stedgeai` for the Docker `export` service.

## Common commands

```bash
# Install deps (host)
uv sync                       # base only (ultralytics)
uv sync --extra all           # everything pip-installable

# One-time TrashNet preparation (HF download + 80/20 split). Idempotent.
uv run python prepare_trashnet.py

# Train + export + NPU compile (all four models)
uv run python train_and_export.py --epochs 100 --imgsz 224

# Single model, custom export size
uv run python train_and_export.py --models yolo26n --imgsz-export 192

# Hyperparameter sweep (Optuna TPE + ASHA, all four models)
uv run python tune_hyperparameters.py

# Tuning with aggressive GPU usage (85% AutoBatch + RAM cache)
uv run python tune_hyperparameters.py --batch 0.85 --cache ram

# Two trials per GPU – fractional batch is REQUIRED to avoid OOM
uv run python tune_hyperparameters.py --gpu-per-trial 0.5 --batch 0.4

# TensorBoard for all training runs and tuning trials
uv run tensorboard --logdir runs

# Docker (GPU host with NVIDIA Container Toolkit)
docker compose build
docker compose run --rm prepare      # one-time dataset prep
docker compose run --rm train
docker compose run --rm tune
docker compose run --rm export       # skip-train: re-uses runs/trashnet/*/best.pt
docker compose up tensorboard        # http://localhost:6006
```

The Docker image uses the **same `pyproject.toml`** the host uses (via
`uv pip install --system -r pyproject.toml --extra all`), so host and
container dependency resolution stay byte-for-byte aligned. If you add
a dependency, add it to `pyproject.toml` only — never to the Dockerfile
directly.

## Architecture notes

### `prepare_trashnet.py`
- **Single source of truth** for the dataset constants (`TRASHNET_HF_ID`,
  `TRASHNET_CLASSES`, `TRASHNET_DIR`). `train_and_export.py` and
  `tune_hyperparameters.py` import from here so the class list /
  on-disk layout / labels.txt all stay aligned automatically.
- Lazy-imports `datasets` and `PIL` inside `load_trashnet()` /
  `materialize()` with a clear "run `uv sync --extra data`" hint when
  missing — same defensive pattern the tuner uses for `ray`. The
  argparse layer is stdlib-only so `--help` works without the data
  extras installed.
- **Idempotent**: `is_already_prepared(dir)` short-circuits the re-run
  case unless `--force` is passed.
- Stratified per-class shuffle + slice keeps every class represented in
  both splits (the `trash` class only has ~130 images, so a global
  shuffle could miss it in val).
- Materialises **by class name** (`datasets/trashnet/<split>/<name>/...`)
  — Ultralytics' ImageFolder indexes classes by sorted directory name,
  so our `TRASHNET_CLASSES` list **must** be kept sorted and matched
  by the `labels.txt` writer in `train_and_export.py`. See "Gotchas"
  below.

### `train_and_export.py`
- `DEFAULT_TRAIN_ARGS` — TrashNet-tuned classification baseline.
  Notable from-default tweaks: `flipud=0.5` (top-down trash photos
  have no canonical orientation) and `erasing=0.4` (cheap regularization
  on a small dataset). `auto_augment="randaugment"` adds Ultralytics'
  default classification augmentation policy on top.
- `DEFAULT_EXPORT_ARGS` — INT8 TFLite with `data=TRASHNET_DIR` for
  calibration. **No `nms=False`** (classification has no NMS to disable).
- `MODEL_TRAIN_OVERRIDES` — light recipe table:
  `yolo11s` / `yolo26s` get `dropout=0.1` to curb overfitting on
  ~2.5k images, `yolo11n` / `yolo26n` are empty. Kept as a top-level
  symbol because `tune_hyperparameters.py` imports it for the
  `_recipe_seed_for` warm-start path (which degrades gracefully when
  the entry is empty).
- GPU runtime knobs (`--batch` / `--cache` / `--workers` / `--device`)
  are CLI-overridable. `parse_batch` handles Ultralytics' three-mode
  syntax: int (fixed), `-1` (AutoBatch ~60% mem), `0 < f < 1` (AutoBatch
  to f% mem). `enable_gpu_fast_path()` flips on cuDNN benchmark + TF32.
- Per-model export size defaults to **224** for all four variants —
  the detection-era nano/small 256/320 split was driven by the NPU
  activation budget for object detection, which no longer applies for
  whole-frame classification.
- `write_labels()` writes `sorted(TRASHNET_CLASSES)` to `export/labels.txt`
  so the on-disk class-index order matches Ultralytics' ImageFolder
  loader. The OpenMV scripts read this file at startup.

### `tune_hyperparameters.py`
- Drives Ultralytics' built-in `model.tune(use_ray=True, ...)`
  integration. Ultralytics ≥ **8.4.33** (PR
  ultralytics/ultralytics#23946) added `search_alg` forwarding to
  `run_ray_tune`, which is what lets us plug in `OptunaSearch`; the
  repo used to ship a full in-house `tune.Tuner(...)` driver as a
  workaround for that missing forwarding — it has been removed.
  **Do not reintroduce it.** `pyproject.toml` pins `ultralytics>=8.4.33`
  for this reason.
- Ultralytics internally builds the `ASHAScheduler` (time_attr=epoch,
  metric=`metrics/accuracy_top1`, reduction_factor=3), constructs the
  Ray `RunConfig`, and wires per-epoch metric reporting via its own
  training callback. We only assemble the search space and search
  algorithm on top.
- **Search space** (`_trashnet_cls_space`, dispatched by
  `build_search_space`) covers optimiser, regularisation (`dropout`,
  `label_smoothing`), and classification augmentation (`hsv_*`,
  `degrees`, `translate`, `scale`, `fliplr`, `flipud`, `erasing`,
  `auto_augment` via `tune.choice`, `mixup`, `cutmix`). Detection-only
  knobs (`box`, `cls`, `dfl`, `mosaic`, `copy_paste`, `close_mosaic`,
  `shear`) are deliberately omitted.
- **Warm-start** (`_recipe_seed_for`) injects any per-model overrides
  from `train_and_export.MODEL_TRAIN_OVERRIDES` as Optuna's
  `points_to_evaluate`. With the current light recipe (`dropout=0.1`
  for the `-s` variants) only YOLO11s / YOLO26s get a seeded trial #0;
  the `-n` variants cold-start.
- `batch` / `cache` / `workers` / `amp=True` flow through
  `model.tune(..., **train_kwargs)` into each trial's
  `model.train(**config)` via Ultralytics' `config.update(train_args)`.
  Without those knobs trials silently fall back to the vanilla
  `batch=16` / `cache=False` defaults and burn ~50% of throughput.

### `openmv-scripts/`
- `classifier.py` is a small MicroPython module — pure stdlib +
  `image`. It provides a `ClassSmoother` class that takes a flat list
  of per-class scores per frame, argmaxes, majority-votes over a ring
  buffer, and returns the smoothed `(label, conf)` pair. Don't import
  host-side libs into it.
- The `main_yolo*.py` scripts are board-specific entry points that
  `import classifier` and run the corresponding `*_int8.tflite` /
  `*_vela.tflite` model from on-board flash or SD. They load the model
  **without** a postprocessor and parse `model.predict([img])[0]
  .flatten().tolist()` as the raw class-score vector. Keep them small
  — the OpenMV firmware has tight RAM budgets.

## Branching & commit conventions

- Develop on a `claude/<topic>-<suffix>` branch (e.g.
  `claude/trashnet-pipeline`).
- Branches are **fast-forward merged** into `main`
  (`git checkout main && git merge <branch>`). This keeps the history
  linear and bisectable. If the branch is behind `main`, rebase it
  first (`git rebase main`) rather than creating a merge commit.
- **Pull requests are squash-merged.** When a PR lands via GitHub, all
  commits on the branch are squashed into a single commit on `main`.
  Write the PR title as if it were the final commit message (imperative,
  concise) and use the PR body for detail.
- Commit messages: imperative, single-line subject, optional body
  explaining *why*. The human submitter is responsible for reviewing all AI-generated code, compliance, and taking responsibility for the contribution. Only humans can use "Signed-off", and the AI tools must be reported with the "Assisted-by" tag. e.g: Assisted-by: Claude:claude-3-opus coccinelle sparse
  Don't include any references to session links from agentic coding tools
  in commit messages **or PR descriptions** — e.g. https://claude.ai/code/
- **Never** push directly to `main` from a working branch — always
  merge via the local `git checkout main && git merge <branch>` flow
  or open a pull request.

## PR workflow

These are the actions to perform when shepherding a PR end-to-end.
Follow them in order; skip steps only when the user explicitly
declines them.

1. **Branch.** Start from an up-to-date `main`
   (`git checkout main && git pull origin main`), then create the
   `claude/<topic>-<suffix>` branch the task specifies.
2. **Implement + commit.** Keep changes focused. Before committing,
   run the repo's validation: `python -c "import ast;
   ast.parse(open('<changed_file>').read())"` syntax-checks on any
   edited Python files, plus `uv run python prepare_trashnet.py --help`,
   `uv run python train_and_export.py --help`, and `uv run python
   tune_hyperparameters.py --help` smoke tests when any CLI's surface
   changed. There is no test suite, linter, or formatter — don't
   fabricate one. Use the commit-message conventions above, including
   the `Assisted-by:` trailer.
3. **Push.** `git push -u origin <branch>`. Retry with exponential
   backoff on network failures only.
4. **Open the PR only when asked.** Use a short imperative title and
   a body with a `## Summary` section and a `## Test plan` checklist.
   The checklist should enumerate what *must* be true for the change
   to ship (green CI, manual verification steps, cache/artefact paths,
   etc.). **The agentic harness may auto-append a
   `_Generated by [Claude Code](...)_` footer to the PR body —
   always strip it immediately after creation via `update_pull_request`,
   as it violates the no-session-links rule above.**
5. **Subscribe to PR activity automatically** via
   `subscribe_pr_activity` immediately after the PR is opened — don't
   wait for the user to ask. Investigate CI failures and review
   comments; make small fixes directly, ask the user when ambiguous.
   The PR-merged webhook unsubscribes on its own.
6. **Keep the test plan up to date continuously.** Update the PR body
   via `update_pull_request` after *every* event that changes the
   status of a checklist item — don't batch updates to the end.
   - **CI check passes:** tick the box and annotate inline, e.g.
     `- [x] Docker image builds — green on \`abc1234\` in 2m44s`
   - **CI check fails:** leave the box unticked and append the failure
     summary inline, e.g.
     `- [ ] Docker image builds — FAILED on \`abc1234\`: <one-line reason>`,
     then investigate and push a fix.
   - **New commit pushed to the branch:** review every previously-ticked
     item; if the commit touches code that the item covers, un-tick it
     and annotate with `(re-opened by \`<sha>\`)` so the reviewer knows
     it needs re-verification on the new head.
   - **Manual check completed:** tick the box and note how it was
     verified, e.g.
     `- [x] \`--help\` smoke test — verified locally`
   - **Item not exercised in this PR:** mark it
     `- [ ] <item> — N/A: <short reason>` rather than deleting it, so
     the scope of the PR remains visible to reviewers.
7. **Merge only on explicit request.** PRs are squash-merged via
   `merge_pull_request` with `merge_method: squash`. Write the squash
   commit title as the final imperative subject; put the body detail
   in the squash commit message. The `Assisted-by:` trailer must
   appear in the squash message.
8. **Clean up.** Delete any local worktree branches that are no
   longer needed after the squash-merge lands.

## Gotchas (read these before debugging)

1. **`datasets` on Python 3.14 may lack wheels.** `prepare_trashnet.py`
   needs HuggingFace `datasets`, which pulls `pyarrow` / `pandas` /
   `huggingface-hub` transitively. Any of those packages may lag on a
   brand-new Python release, breaking `uv sync --extra data` with a
   "no matching distribution" error. Per the project policy, **wait for
   the upstream wheel** rather than downgrade Python; the fallback
   workaround is to stream the HF parquet shard via `huggingface_hub`
   + `pyarrow` directly without the full `datasets` library.

2. **ImageFolder class-index ordering must match `labels.txt`.**
   Ultralytics' classification loader indexes classes by
   `sorted(os.listdir(data_dir/'train'))`, so the chain
   `prepare_trashnet.py` (writes per-class directories) →
   `write_labels()` (writes `sorted(TRASHNET_CLASSES)`) → OpenMV
   `classifier.py` (reads `labels.txt`) must produce the same order at
   every step or on-device predictions will silently map to the wrong
   class. If you add a class, **add it to `TRASHNET_CLASSES` and keep
   the list sorted**.

3. **Classification `data=` is a directory, not a YAML.** The
   detection pipeline used `data=VisDrone.yaml`; classification uses
   `data=datasets/trashnet/` (an ImageFolder root containing
   `train/` and `val/`). Passing a YAML to a `-cls` model produces a
   confusing error deep inside Ultralytics' loader. The `train_model`
   guard in `train_and_export.py` checks for `datasets/trashnet/train/`
   up front and points to `prepare_trashnet.py` if missing.

4. **Ray 2.x version drift lives in Ultralytics now.** The Colab Ray
   build moves between v1 and v2 of the Train API roughly every
   release (RunConfig `verbose` bugs, `ray.tune.report` vs
   `ray.train.report` deprecations, `get_context` namespace shifts).
   Our code used to carry a stack of `try/except` shims for those,
   but since we now dispatch through `model.tune(use_ray=True, ...)`
   those shims live inside Ultralytics' `run_ray_tune` — if Colab
   ships a Ray version that breaks tuning, the fix is to bump
   `ultralytics>=<next-version>` in `pyproject.toml`, not to
   reintroduce a local driver.

5. **AutoBatch + fractional GPU sharing OOMs.** `--batch -1` targets
   60% of free GPU memory. With `--gpu-per-trial 0.5`, two co-tenant
   trials each see the full GPU and both reach for 60% → OOM. The
   safe rule is `--batch ≤ 0.5 × --gpu-per-trial`. The tuner already
   warns at trial-launch time but does not silently override.

6. **Python 3.14.** The `.python-version` is intentional. Some older
   wheels (notably parts of the TFLite export chain) may not yet ship
   3.14 builds — if you hit a wheel-not-found error in CI, the fix is
   to wait for the upstream wheel, not to downgrade Python.

7. **`runs/`, `export/`, `datasets/`, `*.pt`, `*.tflite`, `*.onnx`
   are gitignored.** Don't commit training artefacts, weights, or the
   materialized dataset (~150 MB of JPEGs).

## When in doubt

- The README is the long-form user-facing documentation; **this file
  is for agents**. Don't duplicate the README into CLAUDE.md — link
  to its sections by anchor instead (e.g. "see README §GPU performance
  & autobatching").
- If a Colab error trace lands in your lap with no obvious local
  cause, suspect **Ray version drift inside Ultralytics**
  (bump `ultralytics>=...` in `pyproject.toml`) or **a missing
  Python 3.14 wheel** in the `data` / `export` chain before suspecting
  our code.
- Prefer small, focused branches. The git history shows the cadence:
  one bug = one branch = one commit on `main`.
