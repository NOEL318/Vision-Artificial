"""Une el objetivo 1 (seguimiento) y el objetivo 2 (eventos) y escribe los CSV."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import eventos as ev
from .config import Config
from .pipeline import seguir_mano, seguir_mano_base
from .salida import (asegurar_carpeta, escribir_caracteristicas, escribir_eventos,
                     escribir_puntos)
from .seguimiento import NOMBRE_FUENTE


def crear_detector(cfg: Config, base: bool = False, entrada=None):
    """Detector de MediaPipe. Para pruebas sin MediaPipe se puede definir la
    variable de entorno MANO_DETECTOR_FALSO=auto (usa la verdad sintética que
    está junto a la entrada). Crear uno nuevo por cada video."""
    falso = os.environ.get("MANO_DETECTOR_FALSO")
    if falso:
        from pruebas.detector_falso import DetectorFalso
        e = Path(entrada)
        ruta = e / "verdad_sintetica.npz" if e.is_dir() else e.with_name(e.stem + "_verdad.npz")
        return DetectorFalso(ruta, base=base)
    from .detector import DetectorMediaPipe
    return DetectorMediaPipe(cfg, base=base)


def cargar_parametros_eventos(cfg: Config) -> dict:
    """Parámetros de la decisión temporal ajustados en subject-01 (si existen)."""
    from .config import ruta_proyecto
    ruta = ruta_proyecto("modelos/parametros_eventos.json")
    if ruta.exists():
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        return datos.get(cfg.clasificador_eventos, {})
    return {}


def procesar(entrada, carpeta_salida, cfg: Config, det=None, clasificador="auto",
             verbose=True, guardar_extra=True):
    """Corre el sistema completo sobre un video o carpeta de imágenes."""
    salida = asegurar_carpeta(carpeta_salida)
    propio_det = det is None
    if propio_det:
        det = crear_detector(cfg, entrada=entrada)
    try:
        res = seguir_mano(entrada, cfg, det, verbose=verbose)
    finally:
        if propio_det:
            det.cerrar()

    if cfg.usar_flujo_objeto:
        acompana, mov_obj = ev.flujo_zona_agarre(entrada, res.puntos)
    else:
        acompana = mov_obj = None
    X = ev.caracteristicas(res.puntos, acompana, mov_obj)
    if clasificador == "auto":
        clasificador = ev.cargar_clasificador(cfg) if cfg.clasificador_eventos != "difuso" else None
    eventos, estados, evidencia = ev.detectar_eventos(X, cfg, clasificador,
                                                      cargar_parametros_eventos(cfg))

    escribir_puntos(salida / "puntos.csv", res.puntos)
    escribir_eventos(salida / "eventos.csv", eventos)
    if guardar_extra:
        escribir_caracteristicas(salida / "caracteristicas.csv", X, ev.NOMBRES_CARACT, {
            "fuente": [NOMBRE_FUENTE[int(f)] for f in res.fuente],
            "sosteniendo": estados.tolist(),
            "evidencia": [f"{v:.4f}" for v in evidencia],
        })
        cfg.guardar(salida / "config_usada.json")
        np.savez_compressed(salida / "seguimiento.npz", crudos=res.crudos, fuente=res.fuente,
                            puntos=res.puntos, fps=res.fps)
    if verbose:
        n = len(res.puntos)
        hay = np.isfinite(res.puntos[:, 0, 0]).sum() if n else 0
        conteo = {NOMBRE_FUENTE[k]: int((res.fuente == k).sum()) for k in NOMBRE_FUENTE}
        print(f"[listo] {n} cuadros, mano en {hay} ({100 * hay / max(n, 1):.1f} %), "
              f"fuentes {conteo}, {len(eventos)} eventos, {res.segundos:.1f} s")
    return res, eventos, X


def procesar_base(entrada, carpeta_salida, cfg: Config, det_base=None):
    """MediaPipe sin cambios -> puntos.csv (y eventos con el detector sencillo)."""
    salida = asegurar_carpeta(carpeta_salida)
    propio = det_base is None
    if propio:
        det_base = crear_detector(cfg, base=True, entrada=entrada)
    try:
        res = seguir_mano_base(entrada, det_base)
    finally:
        if propio:
            det_base.cerrar()
    escribir_puntos(salida / "puntos.csv", res.puntos)
    escribir_eventos(salida / "eventos.csv", ev.detector_sencillo(res.puntos))
    return res
