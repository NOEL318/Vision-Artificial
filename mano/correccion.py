"""Corrección geométrica del sesgo de cada articulación (transformación
geométrica en el marco de la mano, tema 2.6).

MediaPipe y DexYCB no definen exactamente igual algunos puntos (por ejemplo,
los nudillos de DexYCB vienen del modelo MANO y quedan más adentro de la mano).
Eso produce un error sistemático que ningún filtro temporal quita. Aquí se
mide ese sesgo en subject-01 y se resta:

  1. Marco local de la mano: origen en la muñeca, eje u hacia el nudillo medio,
     eje w perpendicular; escala s = |muñeca - nudillo medio|.
  2. La "quiralidad" en la imagen (mano derecha/izquierda vista de palma o de
     dorso) se obtiene del signo de (nudillo índice - nudillo meñique)·w.
  3. Para cada quiralidad y cada articulación, el sesgo es la MEDIANA del
     error (verdad - predicción) expresado en ese marco y dividido entre s.
  4. Corrección: p' = p + s·R·b.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def marco_mano(P: np.ndarray):
    """P: (n, 21, 2). Regresa R (n,2,2) con columnas [u, w], s (n,), signo (n,)."""
    v = P[:, 9] - P[:, 0]
    s = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
    u = v / s[:, None]
    w = np.stack([-u[:, 1], u[:, 0]], axis=1)
    signo = np.sign(np.einsum("nj,nj->n", P[:, 5] - P[:, 17], w))
    signo[signo == 0] = 1
    return np.stack([u, w], axis=2), s, signo


def residuos_locales(G: np.ndarray, P: np.ndarray):
    """Error (G - P) expresado en el marco de P y dividido entre s."""
    R, s, signo = marco_mano(P)
    r = np.einsum("nab,nja->njb", R, G - P) / s[:, None, None]
    return r, signo


def entrenar(pares, min_muestras=30) -> dict:
    """pares: lista de (verdad (n,21,2), prediccion (n,21,2)) solo con cuadros válidos."""
    rs, sg = [], []
    for G, P in pares:
        ok = np.all(np.isfinite(G), axis=(1, 2)) & np.all(np.isfinite(P), axis=(1, 2))
        if ok.any():
            r, s = residuos_locales(G[ok], P[ok])
            rs.append(r); sg.append(s)
    r = np.concatenate(rs); sg = np.concatenate(sg)
    general = np.median(r, axis=0)
    b_pos = np.median(r[sg > 0], axis=0) if (sg > 0).sum() >= min_muestras else general
    b_neg = np.median(r[sg < 0], axis=0) if (sg < 0).sum() >= min_muestras else general
    return {"b_pos": b_pos.tolist(), "b_neg": b_neg.tolist(),
            "n_pos": int((sg > 0).sum()), "n_neg": int((sg < 0).sum())}


def aplicar(puntos: np.ndarray, modelo: dict) -> np.ndarray:
    salida = puntos.copy()
    ok = np.all(np.isfinite(puntos), axis=(1, 2))
    if not ok.any():
        return salida
    P = puntos[ok]
    R, s, signo = marco_mano(P)
    bp, bn = np.array(modelo["b_pos"]), np.array(modelo["b_neg"])
    b = np.where(signo[:, None, None] > 0, bp[None], bn[None])
    salida[ok] = P + np.einsum("nab,njb->nja", R, b) * s[:, None, None]
    return salida


def cargar(ruta) -> dict | None:
    ruta = Path(ruta)
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))


def guardar(modelo: dict, ruta) -> None:
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(modelo, indent=1), encoding="utf-8")
