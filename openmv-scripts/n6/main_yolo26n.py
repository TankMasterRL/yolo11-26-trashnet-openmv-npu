"""
Whole-Frame Trash Classification — OpenMV N6 + YOLO26n-cls (TrashNet)
=======================================================================

Board  : OpenMV N6 (STM32N6 800 MHz CM55, ST Neural-ART 600 GOPS NPU)
Model  : YOLO26n-cls trained on TrashNet, INT8 quantised
Input  : 224×224 RGB565

Files required on the camera:
  - yolo26n_int8.tflite         (INT8 quantised model)
  - labels.txt                   (TrashNet class names)
  - classifier.py                (shared smoother / overlay module)
"""

import sensor
import time
import gc
import micropython
import ml
from classifier import ClassSmoother

micropython.alloc_emergency_exception_buf(100)

# ── Configuration ─────────────────────────────────────────────────────
MODEL_PATH = "yolo26n_int8.tflite"
LABELS_PATH = "labels.txt"
INPUT_SIZE = 224
SMOOTHING_WINDOW = 5

# ── Camera Setup ──────────────────────────────────────────────────────
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.VGA)        # 640×480 — N6 has 32 MB PSRAM
sensor.skip_frames(time=2000)

# ── Load Model ────────────────────────────────────────────────────────
model = ml.Model(MODEL_PATH, load_to_fb=True)

# ── Load Labels ───────────────────────────────────────────────────────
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
        scores = model.predict([img])[0].flatten().tolist()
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
