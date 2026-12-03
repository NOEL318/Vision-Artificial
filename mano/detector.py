"""Envoltura de MediaPipe Hand Landmarker (API Tasks).

Se usan dos instancias:
* modo VIDEO sobre el cuadro completo (aprovecha el seguimiento interno), y
* modo IMAGE para los reintentos sobre recortes ampliados / mejorados.

Todas las coordenadas se regresan en píxeles de la imagen recibida, como
arreglo (21, 2) en el orden de MediaPipe (0 = muñeca ... 20 = punta del meñique).
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

# menos mensajes de MediaPipe/LiteRT en la terminal
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

from .config import Config, ruta_proyecto

URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/1/hand_landmarker.task")


def asegurar_modelo(ruta: str | Path) -> Path:
    ruta = ruta_proyecto(ruta)
    if ruta.exists() and ruta.stat().st_size > 1_000_000:
        return ruta
    ruta.parent.mkdir(parents=True, exist_ok=True)
    print(f"[modelo] Descargando hand_landmarker.task en {ruta} ...")
    try:
        urllib.request.urlretrieve(URL_MODELO, ruta)
    except Exception as e:  # pragma: no cover - depende de la red
        raise RuntimeError(
            f"No se pudo descargar el modelo ({e}). Descárguenlo a mano desde\n  {URL_MODELO}\n"
            f"y guárdenlo en {ruta}") from e
    return ruta


def _a_pixeles(lista_landmarks, ancho: int, alto: int) -> np.ndarray:
    return np.array([[lm.x * ancho, lm.y * alto] for lm in lista_landmarks], dtype=np.float64)


class DetectorMediaPipe:
    """`base=True` crea MediaPipe *sin cambios* (parámetros por defecto)."""

    def __init__(self, cfg: Config, base: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        modelo = str(asegurar_modelo(cfg.modelo_mediapipe))

        def opciones(modo, n, c_det, c_pres, c_seg):
            return vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=modelo),
                running_mode=modo, num_hands=n,
                min_hand_detection_confidence=c_det,
                min_hand_presence_confidence=c_pres,
                min_tracking_confidence=c_seg)

        if base:
            self._video = vision.HandLandmarker.create_from_options(
                opciones(vision.RunningMode.VIDEO, 1, 0.5, 0.5, 0.5))
            self._imagen = None
        else:
            self._video = vision.HandLandmarker.create_from_options(
                opciones(vision.RunningMode.VIDEO, cfg.num_manos_video,
                         cfg.conf_deteccion, cfg.conf_presencia, cfg.conf_seguimiento))
            self._imagen = vision.HandLandmarker.create_from_options(
                opciones(vision.RunningMode.IMAGE, cfg.num_manos,
                         cfg.conf_reintento, cfg.conf_reintento, cfg.conf_reintento))
        self._ultimo_ts = -1

    def _mp_image(self, bgr):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

    @staticmethod
    def _resultado(res, ancho, alto):
        manos = []
        for i, lms in enumerate(res.hand_landmarks):
            score = res.handedness[i][0].score if res.handedness and res.handedness[i] else 1.0
            manos.append((_a_pixeles(lms, ancho, alto), float(score)))
        return manos

    def video(self, bgr: np.ndarray, ts_ms: int):
        ts_ms = max(int(ts_ms), self._ultimo_ts + 1)
        self._ultimo_ts = ts_ms
        res = self._video.detect_for_video(self._mp_image(bgr), ts_ms)
        return self._resultado(res, bgr.shape[1], bgr.shape[0])

    def imagen(self, bgr: np.ndarray):
        if self._imagen is None:
            return []
        res = self._imagen.detect(self._mp_image(bgr))
        return self._resultado(res, bgr.shape[1], bgr.shape[0])

    def cerrar(self):
        self._video.close()
        if self._imagen is not None:
            self._imagen.close()
