"""Métricas del enunciado.

* Tasa de detección (%): cuadros con mano visible (según la verdad) en los
  que el sistema entregó puntos.
* PCK@10 px (%): puntos a <= 10 px de su posición real. Se reporta de dos
  formas: sobre todos los cuadros con mano visible (un cuadro sin detección
  cuenta como 21 fallas) y solo sobre los cuadros detectados.
* Temblor (px/cuadro²): norma media de la aceleración p[t+1]-2p[t]+p[t-1]
  de los 21 puntos, en tríos de cuadros consecutivos con puntos.
* F1 de eventos (%): un evento predicho es correcto si hay un evento real
  del mismo tipo a ±5 cuadros (emparejamiento uno a uno).

NOTA: el evaluador oficial del profesor es la referencia final; este
módulo replica las definiciones del enunciado para medir avance y ablación.
"""
from __future__ import annotations

import numpy as np


def _hay(p):
    return np.all(np.isfinite(p.reshape(len(p), -1)), axis=1)


def tasa_deteccion(pred, visible):
    if visible.sum() == 0:
        return np.nan
    return 100.0 * (_hay(pred) & visible).sum() / visible.sum()


def pck(pred, gt, visible, umbral=10.0):
    """Regresa (pck_todos, pck_detectados, n_puntos)."""
    hay = _hay(pred)
    if visible.sum() == 0:
        return np.nan, np.nan, 0
    d = np.linalg.norm(pred - gt, axis=2)                 # (N, 21), NaN si no hay
    gt_ok = np.all(np.isfinite(gt), axis=2) & visible[:, None]
    aciertos = (d <= umbral) & gt_ok & hay[:, None]
    todos = 100.0 * aciertos.sum() / max(gt_ok.sum(), 1)
    det_ok = gt_ok & hay[:, None]
    detect = 100.0 * aciertos.sum() / max(det_ok.sum(), 1) if det_ok.sum() else np.nan
    return todos, detect, int(gt_ok.sum())


def error_medio(pred, gt, visible):
    hay = _hay(pred) & visible
    if not hay.any():
        return np.nan
    return float(np.nanmean(np.linalg.norm(pred[hay] - gt[hay], axis=2)))


def temblor(pred):
    """Aceleración media (px/cuadro²) y número de tríos usados."""
    hay = _hay(pred)
    trio = hay[:-2] & hay[1:-1] & hay[2:] if len(pred) >= 3 else np.zeros(0, bool)
    if not trio.any():
        return np.nan, 0
    idx = np.flatnonzero(trio)
    acel = pred[idx + 2] - 2 * pred[idx + 1] + pred[idx]
    return float(np.linalg.norm(acel, axis=2).mean()), int(len(idx))


def emparejar_eventos(pred, real, tolerancia=5, tipos=None):
    """Regresa (vp, fp, fn). `tipos` limita qué eventos se evalúan
    (en DexYCB solo 'agarrar')."""
    if tipos is not None:
        pred = [e for e in pred if e[1] in tipos]
        real = [e for e in real if e[1] in tipos]
    usados = set()
    vp = 0
    # emparejar primero los pares más cercanos
    pares = sorted(((abs(p[0] - r[0]), i, j) for i, p in enumerate(pred)
                    for j, r in enumerate(real) if p[1] == r[1] and abs(p[0] - r[0]) <= tolerancia))
    usados_p = set()
    for _, i, j in pares:
        if i in usados_p or j in usados:
            continue
        usados_p.add(i); usados.add(j); vp += 1
    return vp, len(pred) - vp, len(real) - vp


def f1(vp, fp, fn):
    if vp == 0:
        return 0.0
    p = vp / (vp + fp); r = vp / (vp + fn)
    return 100.0 * 2 * p * r / (p + r)
