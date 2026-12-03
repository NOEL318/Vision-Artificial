"""Segmentación de piel por color (1.5) + umbral adaptativo (3.5) y limpieza
de la máscara con morfología (4.3-4.5).

Se usa para proponer regiones candidatas donde buscar la mano cuando
MediaPipe no la encontró y no hay una pista previa (por ejemplo, al inicio
o después de perderla mucho tiempo).
"""
from __future__ import annotations

import cv2
import numpy as np


def mascara_piel(bgr: np.ndarray) -> np.ndarray:
    """Máscara binaria de piel.

    1) Rango fijo clásico en YCrCb (Cr 133-173, Cb 77-127).
    2) Umbral adaptativo: Otsu sobre el canal Cr dentro de la zona candidata,
       para adaptarse al tono de piel y a la iluminación del video.
    3) Morfología: apertura (quita puntos sueltos), cierre (tapa huecos entre
       dedos) y relleno de agujeros.
    """
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    _, cr, cb = cv2.split(ycrcb)
    fija = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))

    # Umbral adaptativo (Otsu) en Cr suavizado
    cr_s = cv2.GaussianBlur(cr, (5, 5), 0)
    _, otsu = cv2.threshold(cr_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = cv2.bitwise_and(fija, otsu) if cv2.countNonZero(cv2.bitwise_and(fija, otsu)) > 0.3 * max(cv2.countNonZero(fija), 1) else fija

    k = max(3, int(round(min(bgr.shape[:2]) / 160)) | 1)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo, iterations=1)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, nucleo, iterations=2)
    return mascara


def regiones_candidatas(bgr: np.ndarray, max_regiones: int = 3, area_min_frac: float = 0.002):
    """Cajas (x0,y0,x1,y1) de las regiones de piel más grandes."""
    mascara = mascara_piel(bgr)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    area_min = area_min_frac * mascara.size
    cajas = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < area_min:
            continue
        # descartar regiones muy alargadas (brazos completos, muebles)
        if max(w, h) > 6 * max(min(w, h), 1):
            continue
        cajas.append((area, (x, y, x + w, y + h)))
    cajas.sort(key=lambda t: -t[0])
    return [c for _, c in cajas[:max_regiones]], mascara
