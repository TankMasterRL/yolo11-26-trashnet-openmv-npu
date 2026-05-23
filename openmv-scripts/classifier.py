"""
classifier.py — Whole-frame classification helpers for OpenMV
==============================================================

Provides a small ``ClassSmoother`` class that turns a stream of raw
classifier scores into a stable label + confidence, plus a tiny
``draw()`` helper that overlays the result on a frame.

Designed for YOLO11/YOLO26 ``-cls`` models exported as INT8 TFLite and
loaded via ``ml.Model(path, load_to_fb=True)`` — i.e. **no postprocessor**.
For those models, ``model.predict([img])[0].flatten().tolist()`` returns
a flat list of per-class scores (one float per class, in the same order
as ``labels.txt``).

Usage in main script:
    from classifier import ClassSmoother

    labels = [l.strip() for l in open("labels.txt") if l.strip()]
    smoother = ClassSmoother(labels, window=5)

    # Each frame:
    scores = model.predict([img])[0].flatten().tolist()
    label, conf = smoother.update(scores)
    smoother.draw(img, label, conf)
"""


class ClassSmoother:
    """
    Majority-vote smoother over a ring buffer of recent argmax labels.

    Single-frame classifier outputs jitter a lot on a moving camera —
    the per-frame argmax can flip between similar classes (paper ↔
    cardboard, glass ↔ plastic) when the input drifts near a decision
    boundary. ``update`` keeps the last ``window`` argmax indices in a
    ring buffer and reports the most common label, paired with the
    running average confidence for that label across the window.

    ``labels``  — list of class names; index order must match the order
                  the model emits scores in.
    ``window``  — number of recent frames to vote over (default 5).
    """

    def __init__(self, labels, window=5):
        self._labels = labels
        self._n = max(1, int(window))
        # Ring buffers — pre-allocated to keep allocations off the hot path.
        self._idxs = [0] * self._n
        self._confs = [0.0] * self._n
        self._pos = 0
        self._filled = 0

    # ------------------------------------------------------------------
    def update(self, scores):
        """
        Push one frame's class scores in, return ``(label, conf)`` for
        the smoothed prediction.

        ``scores`` is a flat list of floats, one per class. We take the
        argmax + its score, add them to the ring buffer, then return the
        majority-voted label and the *average* score for that label
        across the window (clamped to [0, 1] for INT8 outputs that may
        come back as small negative numbers near zero).
        """
        # ---- Argmax of this frame ----
        best_i = 0
        best_s = scores[0]
        for i in range(1, len(scores)):
            s = scores[i]
            if s > best_s:
                best_s = s
                best_i = i

        # ---- Push into ring buffer ----
        self._idxs[self._pos] = best_i
        self._confs[self._pos] = best_s
        self._pos = (self._pos + 1) % self._n
        if self._filled < self._n:
            self._filled += 1

        # ---- Majority vote over the populated portion ----
        counts = {}
        for i in range(self._filled):
            k = self._idxs[i]
            counts[k] = counts.get(k, 0) + 1

        # argmax of counts dict
        winner = 0
        winner_n = -1
        for k, n in counts.items():
            if n > winner_n:
                winner = k
                winner_n = n

        # ---- Average confidence for the winning label ----
        total = 0.0
        ncw = 0
        for i in range(self._filled):
            if self._idxs[i] == winner:
                total += self._confs[i]
                ncw += 1
        conf = total / ncw if ncw else 0.0
        if conf < 0.0:
            conf = 0.0
        elif conf > 1.0:
            conf = 1.0

        return self._labels[winner], conf

    # ------------------------------------------------------------------
    def draw(self, img, label, conf):
        """
        Overlay ``label`` + confidence near the top-left of ``img``.

        Kept deliberately minimal — the OpenMV firmware's
        ``draw_string`` font is a single fixed size; users who want a
        fancier HUD can subclass or replace this method.
        """
        text = "%s %.2f" % (label, conf)
        # White text for visibility against most backgrounds; OpenMV's
        # ``draw_string`` is RGB565-aware and handles tuple colors.
        img.draw_string(4, 4, text, color=(255, 255, 255), scale=2)
