"""Búsqueda en rejilla de los parámetros del Kalman/RTS en subject-01.

No vuelve a correr MediaPipe: reutiliza las mediciones crudas guardadas en
seguimiento.npz por evaluar_dexycb.py. Elige la combinación que más mejora
las tres métricas del objetivo 1 respecto a MediaPipe sin cambios y la guarda
en modelos/config.json (que correr.py carga automáticamente).

    python herramientas/ajustar_kalman.py --dexycb <raiz> --resultados resultados/completo

Después vuelvan a correr evaluar_dexycb.py con --forzar para regenerar los
puntos con los parámetros nuevos.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mano import metricas as M  # noqa: E402
from mano.config import Config, raiz_proyecto  # noqa: E402
from mano.dexycb import buscar_videos, leer_verdad  # noqa: E402
from mano.salida import leer_puntos  # noqa: E402
from mano.seguimiento import DETECCION, FLUJO, NADA, RECORTE, kalman_suavizar, tamano_mano  # noqa: E402

REJILLA = dict(
    kalman_sigma_acel=[0.01, 0.015, 0.02, 0.03, 0.045, 0.07],
    kalman_sigma_det=[0.015, 0.025, 0.04, 0.06],
    kalman_sigma_flujo=[0.05, 0.08, 0.12],
    max_hueco_kalman=[3, 6, 10],
)


from mano import correccion as COR  # noqa: E402

_MOD_COR = COR.cargar(raiz_proyecto() / "modelos" / "correccion.json")


def suavizar(crudos, fuente, p):
    validos = fuente != NADA
    if not validos.any():
        return crudos
    return _corregir(_suavizar(crudos, fuente, p, validos))


def _corregir(P):
    return COR.aplicar(P, _MOD_COR) if _MOD_COR is not None else P


def _suavizar(crudos, fuente, p, validos):
    s = np.nanmedian([tamano_mano(q) for q in crudos[validos]])
    sigma = np.full(len(crudos), np.inf)
    sigma[fuente == DETECCION] = p["kalman_sigma_det"] * s
    sigma[fuente == RECORTE] = p["kalman_sigma_det"] * s
    sigma[fuente == FLUJO] = p["kalman_sigma_flujo"] * s
    return kalman_suavizar(crudos, sigma, p["kalman_sigma_acel"] * s, p["max_hueco_kalman"])


def medir(preds, gts, viss):
    P, G, V = np.concatenate(preds), np.concatenate(gts), np.concatenate(viss)
    tem = [M.temblor(p) for p in preds]
    t = sum(a * k for a, k in tem if k) / max(sum(k for _, k in tem), 1)
    return M.tasa_deteccion(P, V), M.pck(P, G, V)[0], t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True)
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados" / "desarrollo"))
    ap.add_argument("--base", default=None, help="carpeta de MediaPipe sin cambios (por defecto ../mediapipe_base)")
    ap.add_argument("--eventos", choices=["difuso", "svm", "knn"], default=None)
    ap.add_argument("--umbral-mov", type=float, default=0.005)
    a = ap.parse_args(argv)

    dir_res = Path(a.resultados)
    dir_base = Path(a.base) if a.base else dir_res.parent / "mediapipe_base"
    crudos, fuentes, gts, viss, bases = [], [], [], [], []
    for v in buscar_videos(a.dexycb):
        f = dir_res / v.nombre / "seguimiento.npz"
        if not f.exists():
            continue
        z = np.load(f)
        gt, vis, _ = leer_verdad(v, a.umbral_mov)
        n = min(len(z["crudos"]), len(gt))
        crudos.append(z["crudos"][:n]); fuentes.append(z["fuente"][:n])
        gts.append(gt[:n]); viss.append(vis[:n])
        bases.append(leer_puntos(dir_base / v.nombre / "puntos.csv")[:n])
    if not crudos:
        raise SystemExit(f"No encontré seguimiento.npz en {dir_res}")
    db, pb, tb = medir(bases, gts, viss)
    dc, pc, tc = medir([_corregir(c) for c in crudos], gts, viss)
    print(f"[kalman] {len(crudos)} videos")
    print(f"  MediaPipe sin cambios : det {db:6.2f}  PCK {pb:6.2f}  temblor {tb:6.2f}")
    print(f"  nuestro sin Kalman    : det {dc:6.2f}  PCK {pc:6.2f}  temblor {tc:6.2f}")

    filas = []
    for combo in itertools.product(*REJILLA.values()):
        p = dict(zip(REJILLA, combo))
        d, pk, t = medir([suavizar(c, f, p) for c, f in zip(crudos, fuentes)], gts, viss)
        # mejora relativa promedio en las 3 métricas (temblor: menos es mejor)
        puntaje = ((d - db) / max(db, 1e-6) + (pk - pb) / max(pb, 1e-6) + (tb - t) / max(tb, 1e-6)) / 3
        todas = d > db and pk > pb and t < tb
        filas.append(dict(**p, deteccion=d, pck=pk, temblor=t, puntaje=puntaje, supera_las_3=todas))
    # Criterio: el mayor PCK entre las combinaciones que superan a MediaPipe en las 3
    # métricas y al menos reducen el temblor a la mitad (si no hay, el mejor puntaje).
    tabla = pd.DataFrame(filas)
    tabla["elegible"] = tabla["supera_las_3"] & (tabla["temblor"] <= 0.5 * tb)
    tabla = tabla.sort_values(["elegible", "pck", "puntaje"], ascending=False)
    tabla.to_csv(dir_res / "rejilla_kalman.csv", index=False)
    print("\nMejores 8 combinaciones:")
    print(tabla.head(8).round(3).to_string(index=False))

    mejor = tabla.iloc[0]
    ruta_cfg = raiz_proyecto() / "modelos" / "config.json"
    cfg = Config.cargar(ruta_cfg) if ruta_cfg.exists() else Config()
    for k in REJILLA:
        setattr(cfg, k, type(getattr(cfg, k))(mejor[k]))
    cfg.kalman_sigma_recorte = cfg.kalman_sigma_det
    if a.eventos:
        cfg.clasificador_eventos = a.eventos
    ruta_cfg.parent.mkdir(exist_ok=True)
    cfg.guardar(ruta_cfg)
    print(f"\nGuardado en {ruta_cfg}: " + json.dumps({k: float(mejor[k]) for k in REJILLA}))


if __name__ == "__main__":
    main()
