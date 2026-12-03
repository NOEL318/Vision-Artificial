"""Lectura de DexYCB (subject-01) sin depender del toolkit.

Estructura esperada (la del archivo de subject-01 descomprimido):
  <raiz>/20200709-subject-01/<AAAAMMDD_HHMMSS>/meta.yml
  <raiz>/20200709-subject-01/<AAAAMMDD_HHMMSS>/<serial_camara>/color_000000.jpg
  <raiz>/20200709-subject-01/<AAAAMMDD_HHMMSS>/<serial_camara>/labels_000000.npz
Cada labels_*.npz trae: seg, pose_y (num_obj, 3, 4), pose_m, joint_3d,
joint_2d (1, 21, 2) — con -1 cuando no hay mano anotada.
El orden de los 21 puntos de DexYCB coincide con el de MediaPipe.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass
class VideoDex:
    secuencia: str
    camara: str
    carpeta: Path
    meta: dict

    @property
    def nombre(self):
        return f"{self.secuencia}__{self.camara}"


def buscar_videos(raiz, max_secuencias=None, camaras=None, semilla=0, parte="todas"):
    """Encuentra todas las (secuencia, cámara) bajo `raiz`.

    parte: "desarrollo" (secuencias pares, para ajustar/entrenar),
           "validacion" (secuencias impares, para medir sin trampa) o "todas"."""
    raiz = Path(raiz)
    metas = sorted(raiz.rglob("meta.yml"))
    if not metas:
        raise FileNotFoundError(f"No encontré meta.yml bajo {raiz}. ¿Descomprimieron subject-01?")
    if parte == "desarrollo":
        metas = metas[0::2]
    elif parte == "validacion":
        metas = metas[1::2]
    if max_secuencias:
        rng = np.random.default_rng(semilla)
        metas = sorted(rng.choice(metas, size=min(max_secuencias, len(metas)), replace=False))
    videos = []
    for m in metas:
        meta = yaml.safe_load(m.read_text())
        seq = m.parent
        series = meta.get("serials") or sorted(p.name for p in seq.iterdir() if p.is_dir())
        if camaras:
            series = [s for i, s in enumerate(series) if str(s) in camaras or str(i) in camaras]
        for s in series:
            carpeta = seq / str(s)
            if carpeta.is_dir():
                videos.append(VideoDex(seq.name, str(s), carpeta, meta))
    return videos


def leer_verdad(video: VideoDex, umbral_mov_m=0.005, margen_px=0):
    """Regresa (gt (N,21,2) con NaN, visible (N,), cuadro_agarre o None)."""
    etiquetas = sorted(video.carpeta.glob("labels_*.npz"))
    gt, poses = [], []
    alto, ancho = 480, 640          # todas las cámaras de DexYCB son 640x480
    for e in etiquetas:
        d = np.load(e)
        j = d["joint_2d"].reshape(-1, 21, 2)[0].astype(np.float64)
        if np.all(j == -1) or not np.isfinite(j).all():
            j = np.full((21, 2), np.nan)
        gt.append(j)
        poses.append(d["pose_y"])
    gt = np.array(gt).reshape(-1, 21, 2)
    dentro = (gt[..., 0] >= -margen_px) & (gt[..., 0] < ancho + margen_px) & \
             (gt[..., 1] >= -margen_px) & (gt[..., 1] < alto + margen_px)
    # mano visible: anotada y con al menos la mitad de los puntos dentro de la imagen
    visible = np.all(np.isfinite(gt), axis=(1, 2)) & (dentro.sum(axis=1) >= 11)

    agarre = None
    gi = video.meta.get("ycb_grasp_ind")
    if gi is not None and poses:
        tr = np.array([p[gi][:, 3] for p in poses])          # traslación del objeto agarrado
        desp = np.linalg.norm(tr - tr[0], axis=1)
        mov = np.flatnonzero(desp > umbral_mov_m)
        if mov.size:
            agarre = int(mov[0])
    return gt, visible, agarre
