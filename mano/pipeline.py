"""Sistema completo del objetivo 1: encontrar la mano en más cuadros, con
puntos más precisos y sin temblor.

Por cada cuadro:
  1. MediaPipe (modo VIDEO) sobre el cuadro original.
     - Si encuentra mano y `ensamble` está activo: se refina con el recorte
       ampliado de la mano y su espejo, y se promedian las estimaciones.
  2. Si no encuentra mano, reintentos en cascada sobre la imagen mejorada
     (iluminación + nitidez):
       a) recorte ampliado alrededor de la posición predicha por flujo óptico;
       b) recortes de las regiones de piel más grandes (si no hay pista);
       c) cuadro completo mejorado.
  3. Si sigue sin mano: propagar los puntos con flujo óptico (huecos cortos).
Al final, Kalman + suavizador RTS sobre toda la secuencia.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import preproceso, piel
from .config import Config
from .seguimiento import (DETECCION, FLUJO, NADA, RECORTE, kalman_suavizar,
                          propagar_flujo, tamano_mano)
from .video_io import Fuente


@dataclass
class ResultadoSeguimiento:
    puntos: np.ndarray        # (N, 21, 2) resultado final (NaN = sin mano)
    crudos: np.ndarray        # (N, 21, 2) mediciones antes de Kalman
    fuente: np.ndarray        # (N,) NADA / DETECCION / RECORTE / FLUJO
    fps: float
    ancho: int
    alto: int
    segundos: float


def _elegir(manos, ref: np.ndarray | None):
    """Elige la mano más cercana a la referencia (pista) o la de mayor puntaje."""
    if not manos:
        return None
    if ref is None:
        return max(manos, key=lambda m: (m[1], tamano_mano(m[0])))[0]
    return min(manos, key=lambda m: np.mean(np.linalg.norm(m[0] - ref, axis=1)))[0]


def _cerca(pts, ref, max_dist=1.2):
    """Rechaza reintentos lejos de donde se esperaba la mano (falsos positivos
    por bajar el umbral de confianza)."""
    if ref is None:
        return True
    s = tamano_mano(ref)
    return np.linalg.norm(pts.mean(axis=0) - ref.mean(axis=0)) < max_dist * s


def _detectar_en_caja(det, img, caja, cfg: Config, ref=None, espejo=False):
    """Corre MediaPipe sobre un recorte ampliado y regresa los puntos en
    coordenadas de la imagen original (o None)."""
    recorte, escala, x0, y0 = preproceso.recortar_ampliar(img, caja, cfg.lado_recorte)
    if espejo:
        recorte = cv2.flip(recorte, 1)
    manos = det.imagen(recorte)
    if not manos:
        return None
    convertidas = []
    for pts, score in manos:
        pts = pts.copy()
        if espejo:
            pts[:, 0] = cfg.lado_recorte - pts[:, 0]   # coordenadas continuas de MediaPipe
        pts = pts / escala + np.array([x0, y0])
        convertidas.append((pts, score))
    pts = _elegir(convertidas, ref)
    # la mano tiene que caer dentro de la caja
    cx, cy = pts.mean(axis=0)
    if not (caja[0] <= cx <= caja[2] and caja[1] <= cy <= caja[3]):
        return None
    return pts


def _refinar_ensamble(det, img, pts, cfg: Config):
    """Promedia la detección con las de su recorte ampliado y el recorte espejado."""
    caja = preproceso.caja_de_puntos(pts, cfg.factor_caja, img.shape[1], img.shape[0])
    estimaciones = [pts]
    s = tamano_mano(pts)
    for espejo in (False, True):
        otra = _detectar_en_caja(det, img, caja, cfg, ref=pts, espejo=espejo)
        if otra is not None and np.mean(np.linalg.norm(otra - pts, axis=1)) < 0.35 * s:
            estimaciones.append(otra)
    return np.mean(estimaciones, axis=0)


def seguir_mano(entrada, cfg: Config, det, verbose: bool = True) -> ResultadoSeguimiento:
    fuente_video = Fuente(entrada)
    fps = fuente_video.fps
    cfg.fps = fps
    n_est = fuente_video.n
    crudos, fuente = [], []
    gris_ant = None
    ultimo_pts, ultimo_i = None, -10 ** 9      # última medición (cualquier fuente)
    usa_mejora = cfg.usar_iluminacion or cfg.usar_nitidez
    t0 = time.time()

    for i, frame in enumerate(fuente_video):
        alto, ancho = frame.shape[:2]
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ts = int(round(i * 1000.0 / fps))
        reciente = ultimo_pts is not None and (i - ultimo_i) <= cfg.max_hueco_flujo
        ref = ultimo_pts if reciente else None

        pts, origen = None, NADA
        pred_flujo = None

        # 1) MediaPipe sobre el cuadro original
        manos = det.video(frame, ts)
        cand = _elegir(manos, ref)
        if cand is not None:
            pts, origen = cand, DETECCION
            if cfg.usar_recorte and cfg.usar_ensamble:
                pts = _refinar_ensamble(det, frame, pts, cfg)
        else:
            # predicción de la posición de la mano con flujo óptico
            if reciente and gris_ant is not None and (i - ultimo_i) == 1:
                pred_flujo, _ = propagar_flujo(gris_ant, gris, ultimo_pts)
            mejorada = preproceso.mejorar(frame, cfg) if usa_mejora else frame
            if cfg.usar_recorte:
                cajas = []
                guia = pred_flujo if pred_flujo is not None else ref
                if guia is not None:
                    cajas.append(preproceso.caja_de_puntos(guia, cfg.factor_caja, ancho, alto))
                elif cfg.usar_piel:
                    regiones, _ = piel.regiones_candidatas(mejorada)
                    for (x0, y0, x1, y1) in regiones:
                        lado = max(x1 - x0, y1 - y0) * 1.6
                        cajas.append(preproceso.caja_centrada((x0 + x1) / 2, (y0 + y1) / 2,
                                                              lado, ancho, alto))
                for caja in cajas:
                    pts = _detectar_en_caja(det, mejorada, caja, cfg, ref=guia)
                    if pts is not None and _cerca(pts, guia):
                        origen = RECORTE
                        break
                    pts = None
            if pts is None and usa_mejora:
                cand = _elegir(det.imagen(mejorada), ref)
                if cand is not None and _cerca(cand, pred_flujo if pred_flujo is not None else ref):
                    pts, origen = cand, RECORTE
            if pts is None and cfg.usar_flujo and pred_flujo is not None:
                pts, origen = pred_flujo, FLUJO

        if pts is not None:
            ultimo_pts, ultimo_i = pts, i
        crudos.append(pts if pts is not None else np.full((21, 2), np.nan))
        fuente.append(origen)
        gris_ant = gris
        if verbose and (i + 1) % 100 == 0:
            print(f"  cuadro {i + 1}/{n_est}  ({(i + 1) / (time.time() - t0):.1f} cuadros/s)")

    crudos = np.array(crudos, dtype=np.float64).reshape(-1, 21, 2)
    fuente = np.array(fuente, dtype=np.int64)

    if cfg.usar_kalman and len(crudos):
        validos = fuente != NADA
        s = np.nanmedian([tamano_mano(p) for p in crudos[validos]]) if validos.any() else 50.0
        sigma = np.full(len(crudos), np.inf)
        sigma[fuente == DETECCION] = cfg.kalman_sigma_det * s
        sigma[fuente == RECORTE] = cfg.kalman_sigma_recorte * s
        sigma[fuente == FLUJO] = cfg.kalman_sigma_flujo * s
        puntos = kalman_suavizar(crudos, sigma, cfg.kalman_sigma_acel * s,
                                 cfg.max_hueco_kalman, offline=cfg.kalman_offline)
    else:
        puntos = crudos.copy()

    if cfg.usar_correccion and len(puntos):
        from . import correccion
        from .config import ruta_proyecto
        modelo = correccion.cargar(ruta_proyecto(cfg.modelo_correccion))
        if modelo is not None:
            puntos = correccion.aplicar(puntos, modelo)
        elif verbose:
            print("  [aviso] no existe modelos/correccion.json; se omite la corrección de sesgo")

    return ResultadoSeguimiento(puntos, crudos, fuente, fps, ancho if crudos.size else 0,
                                alto if crudos.size else 0, time.time() - t0)


def seguir_mano_base(entrada, det_base) -> ResultadoSeguimiento:
    """MediaPipe sin cambios: modo VIDEO, 1 mano, umbrales por defecto."""
    fv = Fuente(entrada)
    t0 = time.time()
    salida = []
    ancho = alto = 0
    for i, frame in enumerate(fv):
        alto, ancho = frame.shape[:2]
        manos = det_base.video(frame, int(round(i * 1000.0 / fv.fps)))
        salida.append(manos[0][0] if manos else np.full((21, 2), np.nan))
    pts = np.array(salida, dtype=np.float64).reshape(-1, 21, 2)
    fuente = np.where(np.isfinite(pts[:, 0, 0]), DETECCION, NADA)
    return ResultadoSeguimiento(pts, pts.copy(), fuente, fv.fps, ancho, alto, time.time() - t0)
