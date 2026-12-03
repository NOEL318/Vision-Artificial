"""Detector que imita a MediaPipe sobre los datos sintéticos (solo pruebas).

* video(): regresa la verdad + ruido; falla al azar, más en cuadros oscuros
  y con movimiento rápido (como reporta arXiv 2303.04566).
* imagen(): busca la marca azul de la palma; si la imagen está muy oscura
  no la encuentra (por eso la corrección de iluminación sí ayuda aquí).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class DetectorFalso:
    def __init__(self, ruta_npz, base=False):
        self.ruta = Path(ruta_npz)
        self.base = base
        self._cache = {}
        self.i = 0
        self.gt = None

    def set_verdad(self, ruta):
        d = np.load(ruta)
        self.gt = d["puntos"]
        self.oscuro = d["oscuro"] if "oscuro" in d else np.zeros(len(self.gt), bool)

    def video(self, frame, ts_ms):
        if self.gt is None:
            self.set_verdad(self.ruta)
        self.i = i = int(round(ts_ms * 30 / 1000.0))
        if i >= len(self.gt):
            return []
        rng = np.random.default_rng(1000 + i)
        v = np.linalg.norm(self.gt[i, 0] - self.gt[max(i - 1, 0), 0])
        p_falla = 0.08 + (0.6 if self.oscuro[i] else 0) + (0.45 if v > 7 else 0)
        if rng.random() < p_falla:
            return []
        return [(self.gt[i] + rng.normal(0, 2.0, (21, 2)), 0.9)]

    def imagen(self, img):
        if self.base or self.gt is None or self.i >= len(self.gt):
            return []
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (105, 120, 110), (135, 255, 255))
        n, _, st, cent = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return []
        relleno = st[1:, 4] / np.maximum(st[1:, 2] * st[1:, 3], 1)
        circular = (relleno > 0.6) & (relleno < 0.92) & (st[1:, 4] >= 12)
        if not circular.any():
            return []
        k = 1 + int(np.argmax(np.where(circular, st[1:, 4], -1)))
        gt = self.gt[self.i]
        palma = gt[[0, 5, 9, 13, 17]].mean(axis=0)
        s = np.linalg.norm(gt[0] - gt[9])
        r_gt = 0.15 * s
        r_img = np.sqrt(st[k, 4] / np.pi)
        rng = np.random.default_rng(5000 + self.i)
        pts = (gt - palma) * (r_img / r_gt) + cent[k] + rng.normal(0, 2.0 * r_img / r_gt, (21, 2))
        return [(pts, 0.8)]

    def cerrar(self):
        pass
