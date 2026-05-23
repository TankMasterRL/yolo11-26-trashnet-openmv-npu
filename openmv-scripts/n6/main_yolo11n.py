"""
Whole-Frame Trash Classification — OpenMV N6 + YOLO11n-cls (TrashNet)
=======================================================================

Board  : OpenMV N6 (STM32N6 800 MHz CM55, ST Neural-ART 600 GOPS NPU)
Model  : YOLO11n-cls trained on TrashNet, INT8 quantised
Input  : 224×224 RGB565

The N6 firmware automatically routes INT8 TFLite ops to the
Neural-ART NPU — no manual compilation required.  If you did run
stedgeai, the resulting .raw binary is flashed separately; the
MicroPython script still loads the .tflite file normally.

Files required on the camera:
  - yolo11n_int8.tflite         (INT8 quantised model)
  - labels.txt                   (TrashNet class names)
  - classifier.py                (shared smoother / overlay module)

The N6 has 32 MB PSRAM so we can use VGA (640×480) for a wider
field-of-view and still run YOLO at good frame rates.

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
MODEL_PATH = "yolo11n_int8.tflite"
LABELS_PATH = "labels.txt"
INPUT_SIZE = 224
SMOOTHING_WINDOW = 5

# ── Camera Setup ──────────────────────────────────────────────────────
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.VGA)        # 640×480 — N6 has plenty of RAM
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
