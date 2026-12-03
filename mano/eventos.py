"""Objetivo 2: detectar cuándo la mano agarra y cuándo suelta un objeto.

Descriptores por cuadro (normalizados por el tamaño de la mano):
  * forma: qué tan cerrada está la mano y apertura pulgar-índice;
  * movimiento: rapidez y velocidad vertical de la palma;
  * "el objeto acompaña a la mano" (flujo óptico, tema 6.5): fracción de
    píxeles que NO son piel en la zona de agarre que se mueven igual que la
    mano. Antes de agarrar, esa zona (mesa u objeto) está quieta mientras la
    mano se mueve; al cargar el objeto, se mueve junto con la mano.

Decisión "sosteniendo / no sosteniendo" por cuadro con:
  * lógica difusa (5.7) — no necesita entrenamiento, o
  * SVM / k-NN (5.1, 5.5) entrenados en subject-01.
Luego una decisión temporal de 2 estados (Viterbi con costo de cambio, que
funciona como histéresis) da segmentos limpios. Inicio de segmento = agarrar,
fin = soltar, con un ajuste fino del cuadro exacto.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import Config, ruta_proyecto
from .video_io import Fuente

PALMA = [0, 5, 9, 13, 17]
PUNTAS = [8, 12, 16, 20]

NOMBRES_CARACT = [
    "cierre", "pinza", "rapidez", "vel_y", "acompana", "acompana_def",
    "rapidez_pasada", "rapidez_futura", "acompana_pasada", "acompana_futura",
    "cambio_cierre", "subida_futura", "mov_objeto",
]


# ----------------------------------------------------------------------
# utilidades
# ----------------------------------------------------------------------
def _rellenar(x: np.ndarray) -> np.ndarray:
    """Interpola linealmente los NaN de una serie 1D (y extiende los bordes)."""
    x = np.asarray(x, dtype=np.float64).copy()
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return np.zeros_like(x)
    idx = np.arange(len(x))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def _media_movil(x, k):
    if k <= 1:
        return x
    nucleo = np.ones(k) / k
    xp = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(xp, nucleo, mode="valid")


def _ventana(x, i, a, b, f=np.nanmean):
    lo, hi = max(0, i + a), min(len(x), i + b + 1)
    if hi <= lo:
        return np.nan
    v = x[lo:hi]
    if not np.isfinite(v).any():
        return np.nan
    return f(v)


# ----------------------------------------------------------------------
# flujo óptico en la zona de agarre
# ----------------------------------------------------------------------
HUESOS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11),
          (11, 12), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def silueta_mano(pts: np.ndarray, forma) -> np.ndarray:
    """Máscara aproximada de la mano a partir de sus 21 puntos: dedos como
    trazos gruesos y palma como polígono, más una dilatación (morfología)
    para cubrir el borde."""
    s = max(np.linalg.norm(pts[0] - pts[9]), 8.0)
    m = np.zeros(forma[:2], np.uint8)
    g = max(2, int(0.32 * s))
    for a, b in HUESOS:
        cv2.line(m, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), 255, g)
    cv2.fillConvexPoly(m, cv2.convexHull(pts[[0, 1, 2, 5, 9, 13, 17]].astype(np.int32)), 255)
    cv2.circle(m, tuple(pts[[0, 5, 9, 13, 17]].mean(axis=0).astype(int)), int(0.5 * s), 255, -1)
    k = max(3, int(0.08 * s)) | 1
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def flujo_zona_agarre(entrada, puntos: np.ndarray, verbose=False):
    """Para cada cuadro t: fracción de puntos con textura (no piel) cerca de
    los dedos que se mueven JUNTO con la mano, y su movimiento mediano.

    Se buscan esquinas de Harris (tema 3.1) en un disco alrededor del punto de agarre
    del cuadro t-1, excluyendo la silueta de la mano, y se siguen al cuadro t con
    Lucas-Kanade piramidal. Cada esquina se clasifica como
      * "acompaña": se desplazó como la mano  (|d - v_mano| < 0.4 |v_mano|)
      * "quieta":   no se movió               (|d| < 0.4 |v_mano|)
    Solo se usan esquinas porque en zonas lisas el flujo no es confiable.
    Si la mano está quieta, el descriptor queda indefinido (NaN).
    """
    n = len(puntos)
    acompana = np.full(n, np.nan)
    mov_rel = np.full(n, np.nan)
    gris_ant = frame_ant = None
    lk = dict(winSize=(15, 15), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for t, frame in enumerate(Fuente(entrada)):
        if t >= n:
            break
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p = puntos[t]
        q = puntos[t - 1] if t > 0 else None
        if gris_ant is not None and np.isfinite(p).all() and q is not None and np.isfinite(q).all():
            s = max(np.linalg.norm(q[0] - q[9]), 8.0)
            g_ant = q[[4, 8, 12]].mean(axis=0)
            vh = p[[0, 5, 9, 13, 17, 4, 8, 12]].mean(axis=0) - q[[0, 5, 9, 13, 17, 4, 8, 12]].mean(axis=0)
            vel = np.linalg.norm(vh)
            r = 0.9 * s
            mascara = np.zeros_like(gris_ant)
            cv2.circle(mascara, (int(g_ant[0]), int(g_ant[1])), int(r), 255, -1)
            # se excluye la mano: silueta dibujada con los 21 puntos (no por color,
            # porque objetos de cartón o madera tienen color de piel)
            sin_piel = cv2.bitwise_and(mascara, cv2.bitwise_not(silueta_mano(q, gris_ant.shape)))
            if cv2.countNonZero(sin_piel) > 0.15 * max(cv2.countNonZero(mascara), 1):
                mascara = sin_piel
            # esquinas de Harris (tema 3.1): R = det(M) - k*traza(M)^2, k = 0.04
            esquinas = cv2.goodFeaturesToTrack(gris_ant, maxCorners=40, qualityLevel=0.01,
                                               minDistance=max(3, int(0.08 * s)), mask=mascara,
                                               useHarrisDetector=True, k=0.04)
            if esquinas is not None and len(esquinas) >= 4:
                nuevas, st, _ = cv2.calcOpticalFlowPyrLK(gris_ant, gris, esquinas, None, **lk)
                ok = st.ravel() == 1
                if ok.sum() >= 4:
                    d = (nuevas - esquinas).reshape(-1, 2)[ok]
                    mov_rel[t] = float(np.median(np.linalg.norm(d - vh, axis=1))) / s
                    if vel > 0.03 * s:
                        con_mano = np.linalg.norm(d - vh, axis=1) < 0.4 * vel
                        quietas = np.linalg.norm(d, axis=1) < 0.4 * vel
                        tot = con_mano.sum() + quietas.sum()
                        if tot >= 3:
                            acompana[t] = float(con_mano.sum() / tot)
        gris_ant, frame_ant = gris, frame
    return acompana, mov_rel


# ----------------------------------------------------------------------
# descriptores
# ----------------------------------------------------------------------
def caracteristicas(puntos: np.ndarray, acompana=None, mov_obj=None) -> np.ndarray:
    n = len(puntos)
    validos = np.all(np.isfinite(puntos.reshape(n, -1)), axis=1)
    if acompana is None:
        acompana = np.full(n, np.nan)
    if mov_obj is None:
        mov_obj = np.full(n, np.nan)
    tam = np.where(validos, np.linalg.norm(puntos[:, 0] - puntos[:, 9], axis=1), np.nan)
    s_ref = np.nanmedian(tam) if validos.any() else 50.0
    tam = np.maximum(_rellenar(tam), 0.3 * s_ref)
    palma = puntos[:, PALMA].mean(axis=1)                                   # (n,2)
    cierre = np.linalg.norm(puntos[:, PUNTAS + [4]] - palma[:, None], axis=2).mean(axis=1) / tam
    pinza = np.linalg.norm(puntos[:, 4] - puntos[:, 8], axis=1) / tam
    cierre, pinza = _rellenar(cierre), _rellenar(pinza)
    px, py = _rellenar(palma[:, 0]), _rellenar(palma[:, 1])
    vx = np.gradient(px) / s_ref if n > 1 else np.zeros(n)
    vy = np.gradient(py) / s_ref if n > 1 else np.zeros(n)
    rapidez = _media_movil(np.hypot(vx, vy), 3)
    vy = _media_movil(vy, 3)
    cierre_s = _media_movil(cierre, 3)

    # normalizar el cierre respecto a la mano abierta/cerrada de este video
    abierta, cerrada = np.percentile(cierre_s, 90), np.percentile(cierre_s, 10)
    cierre_n = np.clip((abierta - cierre_s) / max(abierta - cerrada, 1e-3), 0, 1)

    X = np.zeros((n, len(NOMBRES_CARACT)))
    for t in range(n):
        X[t] = [
            cierre_n[t], pinza[t], rapidez[t], vy[t],
            acompana[t] if np.isfinite(acompana[t]) else 0.5,
            float(np.isfinite(acompana[t])),
            _ventana(rapidez, t, -6, -1), _ventana(rapidez, t, 1, 6),
            _ventana(acompana, t, -6, 0), _ventana(acompana, t, 0, 6),
            _ventana(cierre_n, t, 3, 6) - _ventana(cierre_n, t, -6, -3),
            -(_ventana(py, t, 4, 8) - py[t]) / s_ref,        # subida en los próximos cuadros
            mov_obj[t] if np.isfinite(mov_obj[t]) else 0.0,
        ]
    X = np.where(np.isfinite(X), X, 0.5)
    return X


# ----------------------------------------------------------------------
# lógica difusa
# ----------------------------------------------------------------------
def _rampa(x, a, b):
    """Función de pertenencia creciente: 0 en a, 1 en b."""
    return np.clip((x - a) / (b - a), 0, 1)


def evidencia_difusa(X: np.ndarray) -> np.ndarray:
    """Evidencia en [-1, 1] de que la mano sostiene un objeto.

    Reglas:
      R1 SI la mano se mueve Y el objeto la acompaña      -> sostiene (fuerte)
      R2 SI la mano se mueve Y el objeto NO la acompaña   -> no sostiene (fuerte)
      R3 SI la mano está cerrada                          -> sostiene (débil)
      R4 SI la mano está abierta                          -> no sostiene (débil)
      (si la mano está quieta, R1/R2 no aplican y manda la inercia temporal)
    """
    c = {n: X[:, i] for i, n in enumerate(NOMBRES_CARACT)}
    se_mueve = _rampa(c["rapidez"], 0.015, 0.05) * c["acompana_def"]
    acompana = c["acompana"]
    alto = _rampa(acompana, 0.25, 0.6)
    bajo = 1 - _rampa(acompana, 0.15, 0.45)
    r1 = np.minimum(se_mueve, alto)
    r2 = np.minimum(se_mueve, bajo)
    cerrada = _rampa(c["cierre"], 0.35, 0.75)
    abierta = 1 - _rampa(c["cierre"], 0.15, 0.5)
    e = 1.0 * r1 - 1.0 * r2 + 0.35 * cerrada - 0.35 * abierta
    return np.clip(e, -1, 1)


# ----------------------------------------------------------------------
# decisión temporal (Viterbi de 2 estados)
# ----------------------------------------------------------------------
def viterbi_2estados(e: np.ndarray, costo_cambio: float = 2.5, sesgo: float = 0.0) -> np.ndarray:
    """Estado 1 = sosteniendo. Costo por cuadro: -e si estado 1, +e si 0;
    cambiar de estado cuesta `costo_cambio`. Regresa la secuencia óptima."""
    n = len(e)
    if n == 0:
        return np.zeros(0, dtype=int)
    costo = np.stack([e + sesgo, -(e + sesgo)], axis=1)  # (n, 2): costo de estar en 0 / 1
    acum = costo[0].copy()
    acum[1] += costo_cambio * 0.5                          # empezar sosteniendo es raro
    atras = np.zeros((n, 2), dtype=int)
    for t in range(1, n):
        nuevo = np.empty(2)
        for s in (0, 1):
            quedarse, cambiar = acum[s], acum[1 - s] + costo_cambio
            atras[t, s] = s if quedarse <= cambiar else 1 - s
            nuevo[s] = min(quedarse, cambiar) + costo[t, s]
        acum = nuevo
    estados = np.zeros(n, dtype=int)
    estados[-1] = int(np.argmin(acum))
    for t in range(n - 1, 0, -1):
        estados[t - 1] = atras[t, estados[t]]
    return estados


def _limpiar(estados, min_dur):
    """Quita segmentos de 'sosteniendo' más cortos que min_dur."""
    est = estados.copy()
    n, t = len(est), 0
    while t < n:
        if est[t] == 1:
            f = t
            while f < n and est[f] == 1:
                f += 1
            if f - t < min_dur:
                est[t:f] = 0
            t = f
        else:
            t += 1
    return est


def eventos_de_estados(estados, X, cfg: Config, ajuste_agarre=1, ajuste_soltar=0):
    """Convierte los segmentos en eventos y ajusta el cuadro exacto:
    * agarrar: el objeto empieza a moverse cuando la mano arranca después de
      detenerse a cerrar -> mínimo de rapidez justo antes del inicio + ajuste.
    * soltar: la mano se detiene y se abre -> máximo de apertura antes del fin."""
    rapidez = X[:, NOMBRES_CARACT.index("rapidez")]
    cierre = X[:, NOMBRES_CARACT.index("cierre")]
    apertura = -np.gradient(_media_movil(cierre, 3)) if len(cierre) > 1 else np.zeros(len(cierre))
    n = len(estados)
    eventos = []
    for t in range(1, n):
        if estados[t] == 1 and estados[t - 1] == 0:
            # fin de la pausa: último cuadro "quieto" antes de que la mano arranque
            lo, hi = max(0, t - 15), min(n, t + 6)
            v = rapidez[lo:hi]
            k_min = int(np.argmin(v))
            umbral = v[k_min] + 0.3 * (v[k_min:].max() - v[k_min]) if k_min < len(v) - 1 else v[k_min]
            k = k_min
            while k + 1 < len(v) and v[k + 1] <= umbral:
                k += 1
            c = lo + k + ajuste_agarre
            eventos.append((int(np.clip(c, 0, n - 1)), "agarrar"))
        elif estados[t] == 0 and estados[t - 1] == 1:
            lo, hi = max(0, t - 15), min(n, t + 5)
            c = lo + int(np.argmax(apertura[lo:hi])) + ajuste_soltar
            eventos.append((int(np.clip(c, 0, n - 1)), "soltar"))
    # quitar eventos demasiado juntos
    filtrados = []
    for ev in sorted(eventos):
        if filtrados and ev[0] - filtrados[-1][0] < cfg.min_separacion_eventos and ev[1] == filtrados[-1][1]:
            continue
        filtrados.append(ev)
    return filtrados


# ----------------------------------------------------------------------
# clasificadores entrenados (SVM / k-NN)
# ----------------------------------------------------------------------
def cargar_clasificador(cfg: Config):
    import joblib
    ruta = ruta_proyecto(cfg.modelo_eventos)
    if not Path(ruta).exists():
        print(f"[eventos] No existe {ruta}; se usa lógica difusa.")
        return None
    datos = joblib.load(ruta)
    return datos.get(cfg.clasificador_eventos)


def evidencia_clasificador(mdl, X):
    """Evidencia en [-1, 1] a partir de un clasificador de sklearn."""
    if hasattr(mdl, "decision_function"):
        return np.tanh(mdl.decision_function(X))
    return 2 * mdl.predict_proba(X)[:, 1] - 1


def detectar_eventos(X: np.ndarray, cfg: Config, clasificador=None, params=None):
    params = params or {}
    if clasificador is not None:
        e = evidencia_clasificador(clasificador, X)
    else:
        e = evidencia_difusa(X)
    estados = viterbi_2estados(e, params.get("costo_cambio", 2.5), params.get("sesgo", 0.0))
    estados = _limpiar(estados, cfg.min_cuadros_agarre)
    eventos = eventos_de_estados(estados, X, cfg, params.get("ajuste_agarre", 1),
                                 params.get("ajuste_soltar", 0))
    return eventos, estados, e


def detector_sencillo(puntos: np.ndarray, umbral=0.02, min_quieto=5):
    """Referencia aproximada al detector del evaluador: marca un evento cuando
    la mano se detiene (alternando agarrar / soltar)."""
    X = caracteristicas(puntos)
    rap = X[:, NOMBRES_CARACT.index("rapidez")]
    quieto = rap < umbral
    eventos, t, tipo = [], 0, "agarrar"
    while t < len(quieto):
        if quieto[t]:
            f = t
            while f < len(quieto) and quieto[f]:
                f += 1
            if f - t >= min_quieto:
                eventos.append((t, tipo))
                tipo = "soltar" if tipo == "agarrar" else "agarrar"
            t = f
        else:
            t += 1
    return eventos
