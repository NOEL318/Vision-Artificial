"""Lectura de video o carpeta de imágenes, cuadro por cuadro."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

EXT_IMAGEN = {".jpg", ".jpeg", ".png", ".bmp"}


def listar_imagenes(carpeta: Path) -> list[Path]:
    """Imágenes de la carpeta en orden. En DexYCB solo toma color_*.jpg
    (la carpeta también trae profundidad aligned_depth_to_color_*.png)."""
    todas = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in EXT_IMAGEN)
    color = [p for p in todas if p.name.startswith("color_")]
    return color if color else todas


class Fuente:
    """Itera cuadros BGR de un video o de una carpeta de imágenes."""

    def __init__(self, entrada: str | Path):
        self.entrada = Path(entrada)
        if not self.entrada.exists():
            raise FileNotFoundError(f"No existe la entrada: {self.entrada}")
        self.es_carpeta = self.entrada.is_dir()
        if self.es_carpeta:
            self.imagenes = listar_imagenes(self.entrada)
            if not self.imagenes:
                raise RuntimeError(f"La carpeta {self.entrada} no tiene imágenes")
            self.fps = 30.0
            self.n = len(self.imagenes)
            primera = cv2.imread(str(self.imagenes[0]))
            self.alto, self.ancho = primera.shape[:2]
        else:
            cap = cv2.VideoCapture(str(self.entrada))
            if not cap.isOpened():
                raise RuntimeError(f"No se pudo abrir el video {self.entrada}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.fps = float(fps) if fps and fps > 1 else 30.0
            self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, primera = cap.read()
            cap.release()
            if not ok:
                raise RuntimeError(f"El video {self.entrada} no tiene cuadros legibles")
            self.alto, self.ancho = primera.shape[:2]

    def __iter__(self) -> Iterator[np.ndarray]:
        if self.es_carpeta:
            for p in self.imagenes:
                img = cv2.imread(str(p))
                if img is None:
                    raise RuntimeError(f"No se pudo leer {p}")
                yield img
        else:
            cap = cv2.VideoCapture(str(self.entrada))
            try:
                while True:
                    ok, img = cap.read()
                    if not ok:
                        break
                    yield img
            finally:
                cap.release()
