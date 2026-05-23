"""
Whole-Frame Trash Classification — OpenMV AE3 + YOLO11n-cls (TrashNet)
========================================================================

Board  : OpenMV AE3 (Alif Ensemble E3, Ethos-U55 256-MAC NPU)
Model  : YOLO11n-cls trained on TrashNet, INT8 quantised, Vela-compiled
Input  : 224×224 RGB565

Classifies each frame into one of six TrashNet classes
(cardboard, glass, metal, paper, plastic, trash) and prints the
smoothed label + confidence over the serial console.

Files required on the camera (internal flash or SD):
  - yolo11n_int8_vela.tflite   (Vela-compiled model)
  - labels.txt                  (TrashNet class names, one per line)
  - classifier.py               (shared smoother / overlay module)

TODO: The OpenMV ``ml`` classification path is verified against the
firmware shipped at the time of writing (no postprocessor for
classification; ``predict([img])[0].flatten().tolist()`` gives a flat
score vector). Re-validate against your OpenMV firmware version if
predictions look wrong.
"""

import sensor
import time
import gc
import micropython
import ml
from classifier import ClassSmoother

micropython.alloc_emergency_exception_buf(100)

# ── Configuration ─────────────────────────────────────────────────────
MODEL_PATH = "yolo11n_int8_vela.tflite"
LABELS_PATH = "labels.txt"
INPUT_SIZE = 224      # must match export --imgsz-export
SMOOTHING_WINDOW = 5  # frames of majority voting

# ── Camera Setup ──────────────────────────────────────────────────────
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)       # 320×240
sensor.skip_frames(time=2000)

# ── Load Model ────────────────────────────────────────────────────────
# Classification models are loaded *without* a postprocessor — the raw
# output tensor is a per-class score vector. ``load_to_fb=True`` places
# model weights in the frame-buffer stack so the heap stays free for
# image and inference scratch.
model = ml.Model(MODEL_PATH, load_to_fb=True)

# ── Load Labels ───────────────────────────────────────────────────────
# Missing labels.txt is a hard error: without it the smoother has no
# class names to attach to argmax indices, which would silently print
# "?" forever.
try:
    with open(LABELS_PATH, "r") as f:
        labels = [l.strip() for l in f if l.strip()]
except OSError:
    raise RuntimeError(
        "labels.txt not found on the camera. Copy export/labels.txt "
        "from the host to the OpenMV filesystem and reset the board."
    )

if not labels:
    raise RuntimeError("labels.txt is empty.")

# ── Smoother ──────────────────────────────────────────────────────────
smoother = ClassSmoother(labels, window=SMOOTHING_WINDOW)

# ── Main Loop ─────────────────────────────────────────────────────────
clock = time.clock()
frame_n = 0

while True:
    try:
        clock.tick()
        img = sensor.snapshot()

        # Run classification — auto-resizes to INPUT_SIZE internally.
        scores = model.predict([img])[0].flatten().tolist()

        # Smooth across recent frames + overlay
        label, conf = smoother.update(scores)
        smoother.draw(img, label, conf)

        print("FPS:%.1f class=%s conf=%.2f" % (clock.fps(), label, conf))

        frame_n += 1
        if frame_n % 50 == 0:
            gc.collect()

    except MemoryError:
        gc.collect()
    except Exception as e:
        print("ERR:", e)
        time.sleep_ms(200)
