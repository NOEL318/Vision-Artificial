"""Seguimiento temporal de los 21 puntos.

* Flujo óptico Lucas-Kanade piramidal (tema 6.5) para propagar los puntos a
  los cuadros donde MediaPipe no encontró la mano, con verificación
  adelante-atrás para descartar puntos mal seguidos.
* Filtro de Kalman de velocidad constante (tema 6.1) con suavizador
  Rauch-Tung-Striebel (RTS): como el video se procesa completo, se puede
  usar información pasada y futura. Elimina el temblor y rellena huecos cortos.
"""
from __future__ import annotations

import cv2
import numpy as np

# Fuente de cada medición
NADA, DETECCION, RECORTE, FLUJO = 0, 1, 2, 3
NOMBRE_FUENTE = {NADA: "nada", DETECCION: "deteccion", RECORTE: "reintento", FLUJO: "flujo"}


def tamano_mano(pts: np.ndarray) -> float:
    """Distancia muñeca - nudillo del medio (escala de la mano en px)."""
    return float(max(np.linalg.norm(pts[0] - pts[9]), 8.0))


# ----------------------------------------------------------------------
# Flujo óptico
# ----------------------------------------------------------------------
def propagar_flujo(gris_ant: np.ndarray, gris: np.ndarray, pts: np.ndarray):
    """Mueve los 21 puntos del cuadro anterior al actual.
    Regresa (puntos, fracción_buena) o (None, 0) si el seguimiento no es confiable."""
    s = tamano_mano(pts)
    ventana = int(np.clip(s * 0.35, 11, 41)) | 1
    p0 = pts.astype(np.float32).reshape(-1, 1, 2)
    params = dict(winSize=(ventana, ventana), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(gris_ant, gris, p0, None, **params)
    if p1 is None:
        return None, 0.0
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gris, gris_ant, p1, None, **params)
    err_fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
    buenos = (st1.ravel() == 1) & (st2.ravel() == 1) & (err_fb < max(1.5, 0.06 * s))
    frac = float(buenos.mean())
    if frac < 0.5:
        return None, frac
    p1 = p1.reshape(-1, 2).astype(np.float64)
    desplaz = p1[buenos] - pts[buenos]
    mediana = np.median(desplaz, axis=0)
    # puntos mal seguidos: se mueven con el desplazamiento mediano de la mano
    p1[~buenos] = pts[~buenos] + mediana
    # rechazar deformaciones grandes (la forma de la mano no cambia tanto en 1 cuadro)
    if np.median(np.linalg.norm(p1 - (pts + mediana), axis=1)) > 0.25 * s:
        return None, frac
    return p1, frac


# ----------------------------------------------------------------------
# Kalman + RTS
# ----------------------------------------------------------------------
def _segmentos(validos: np.ndarray, max_hueco: int):
    """Agrupa los cuadros con medición en segmentos separados por huecos
    de más de `max_hueco` cuadros."""
    idx = np.flatnonzero(validos)
    if idx.size == 0:
        return []
    segs, ini, ant = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - ant - 1 > max_hueco:
            segs.append((ini, ant))
            ini = i
        ant = i
    segs.append((ini, ant))
    return segs


def kalman_suavizar(medidas: np.ndarray, sigma_med: np.ndarray, sigma_acel: float,
                    max_hueco: int, offline: bool = True) -> np.ndarray:
    """Suaviza (N, 21, 2) con un Kalman de velocidad constante por coordenada.

    `sigma_med[t]` es la desviación de la medición del cuadro t en px
    (np.inf si no hay medición). Como F, Q, H y R son iguales para las 42
    coordenadas, la covarianza (2x2) se calcula una sola vez y se aplica a
    todas a la vez (vectorizado).
    """
    n = medidas.shape[0]
    salida = np.full_like(medidas, np.nan, dtype=np.float64)
    validos = np.isfinite(sigma_med) & np.all(np.isfinite(medidas.reshape(n, -1)), axis=1)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    q = sigma_acel ** 2
    Q = q * np.array([[1 / 4, 1 / 2], [1 / 2, 1.0]])  # aceleración aleatoria, dt = 1

    for ini, fin in _segmentos(validos, max_hueco):
        L = fin - ini + 1
        z = medidas[ini:fin + 1].reshape(L, -1)          # (L, 42)
        x_pred = np.zeros((L, 2, z.shape[1])); P_pred = np.zeros((L, 2, 2))
        x_filt = np.zeros((L, 2, z.shape[1])); P_filt = np.zeros((L, 2, 2))
        x = np.vstack([z[0], np.zeros(z.shape[1])])
        P = np.diag([sigma_med[ini] ** 2, (10 * sigma_acel) ** 2])
        for k in range(L):
            if k > 0:
                x = F @ x
                P = F @ P @ F.T + Q
            x_pred[k], P_pred[k] = x, P
            t = ini + k
            if validos[t]:
                r = sigma_med[t] ** 2
                S = P[0, 0] + r
                K = P[:, 0] / S                            # (2,)
                x = x + np.outer(K, z[k] - x[0])
                P = P - np.outer(K, P[0, :])
            x_filt[k], P_filt[k] = x, P
        if offline:
            xs = x_filt.copy()
            for k in range(L - 2, -1, -1):
                C = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1])
                xs[k] = x_filt[k] + C @ (xs[k + 1] - x_pred[k + 1])
            res = xs[:, 0, :]
        else:
            res = x_filt[:, 0, :]
        salida[ini:fin + 1] = res.reshape(L, 21, 2)
    return salida
