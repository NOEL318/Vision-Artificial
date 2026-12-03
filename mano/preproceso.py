"""Técnicas de mejora de imagen del curso.

* Corrección de iluminación (tema 2.4): gamma adaptativa + CLAHE sobre L*.
* Filtros contra ruido y desenfoque (temas 2.3 y 2.5): filtro bilateral
  (quita ruido sin borrar bordes) y máscara de enfoque (unsharp masking)
  para recuperar bordes perdidos por desenfoque de movimiento.
* Recorte y ampliación de la región de la mano (tema 2.6).
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config


def brillo_medio(bgr: np.ndarray) -> float:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return float(lab[..., 0].mean())


def gamma_adaptativa(bgr: np.ndarray, media: float) -> np.ndarray:
    """Elige gamma para llevar la media de luminancia a ~0.5 (128)."""
    m = np.clip(media / 255.0, 0.02, 0.98)
    gamma = np.clip(np.log(0.5) / np.log(m), 0.35, 2.5)
    tabla = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(bgr, tabla)


def clahe_l(bgr: np.ndarray, clip: float, rejilla: int) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(rejilla, rejilla))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def corregir_iluminacion(bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """Gamma solo si la imagen está oscura o sobreexpuesta; CLAHE siempre."""
    media = brillo_medio(bgr)
    salida = bgr
    if media < cfg.luz_baja or media > cfg.luz_alta:
        salida = gamma_adaptativa(salida, media)
    return clahe_l(salida, cfg.clahe_clip, cfg.clahe_rejilla)


def quitar_ruido_y_realzar(bgr: np.ndarray, cfg: Config, oscura: bool) -> np.ndarray:
    """Bilateral (más fuerte si había poca luz, donde hay más ruido) y
    luego máscara de enfoque: I + a*(I - G*I)."""
    d, sigma = (7, 50) if oscura else (5, 25)
    suave = cv2.bilateralFilter(bgr, d, sigma, sigma)
    borroso = cv2.GaussianBlur(suave, (0, 0), 2.0)
    a = cfg.nitidez_cantidad
    return cv2.addWeighted(suave, 1 + a, borroso, -a, 0)


def mejorar(bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """Aplica las mejoras activas. Se usa en los reintentos (no en el primer
    intento) para no alterar los cuadros en los que MediaPipe ya funciona."""
    oscura = brillo_medio(bgr) < cfg.luz_baja
    salida = bgr
    if cfg.usar_iluminacion:
        salida = corregir_iluminacion(salida, cfg)
    if cfg.usar_nitidez:
        salida = quitar_ruido_y_realzar(salida, cfg, oscura)
    return salida


# ----------------------------------------------------------------------
# Recorte y ampliación (2.6)
# ----------------------------------------------------------------------
def caja_de_puntos(pts: np.ndarray, factor: float, ancho: int, alto: int):
    """Caja cuadrada centrada en los puntos, agrandada por `factor`."""
    x0, y0 = np.nanmin(pts, axis=0)
    x1, y1 = np.nanmax(pts, axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lado = max(x1 - x0, y1 - y0, 24.0) * factor
    return caja_centrada(cx, cy, lado, ancho, alto)


def caja_centrada(cx, cy, lado, ancho, alto):
    lado = float(min(lado, max(ancho, alto)))
    x0 = int(round(cx - lado / 2)); y0 = int(round(cy - lado / 2))
    x1 = int(round(cx + lado / 2)); y1 = int(round(cy + lado / 2))
    return x0, y0, x1, y1


def recortar_ampliar(bgr: np.ndarray, caja, lado_salida: int):
    """Recorta la caja (rellenando con negro si se sale de la imagen) y la
    amplía con interpolación bicúbica. Regresa (recorte, escala, x0, y0)
    para poder regresar las coordenadas a la imagen original."""
    x0, y0, x1, y1 = caja
    alto, ancho = bgr.shape[:2]
    lado = max(x1 - x0, y1 - y0, 1)
    lienzo = np.zeros((lado, lado, 3), dtype=bgr.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + lado, ancho), min(y0 + lado, alto)
    if sx1 > sx0 and sy1 > sy0:
        lienzo[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = bgr[sy0:sy1, sx0:sx1]
    escala = lado_salida / lado
    interp = cv2.INTER_CUBIC if escala > 1 else cv2.INTER_AREA
    recorte = cv2.resize(lienzo, (lado_salida, lado_salida), interpolation=interp)
    return recorte, escala, x0, y0
