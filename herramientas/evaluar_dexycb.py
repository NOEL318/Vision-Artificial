"""Evalúa MediaPipe sin cambios contra nuestro sistema en DexYCB (subject-01).

Ejemplos:
    # evaluación rápida: 20 secuencias, 2 cámaras, 4 procesos
    python herramientas/evaluar_dexycb.py --dexycb D:/DexYCB --max-secuencias 20 --camaras 0 4 --procesos 4

    # una variante de la ablación (sin Kalman)
    python herramientas/evaluar_dexycb.py --dexycb D:/DexYCB --max-secuencias 20 --sin kalman --nombre sin_kalman

Guarda en resultados/<nombre>/:
    <secuencia>__<camara>/puntos.csv, eventos.csv, caracteristicas.csv, seguimiento.npz
    por_video.csv  (métricas por video)
    resumen.json   (métricas globales del sistema y de MediaPipe)
MediaPipe sin cambios se guarda una sola vez en resultados/mediapipe_base/ y se reutiliza.

Las métricas replican las del enunciado; la calificación final usa el evaluador
oficial del profesor (córranlo también sobre resultados/<nombre>/).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from mano import metricas as M  # noqa: E402
from mano.config import ETAPAS, Config, raiz_proyecto  # noqa: E402
from mano.dexycb import buscar_videos, leer_verdad  # noqa: E402
from mano.salida import leer_eventos, leer_puntos  # noqa: E402


def _correr_uno(args):
    """Proceso hijo: corre base y/o sistema sobre un video."""
    carpeta, dir_base, dir_sis, cfg_dict, forzar = args
    from mano.sistema import procesar, procesar_base
    cfg = Config(**cfg_dict)
    t0 = time.time()
    if forzar or not (Path(dir_base) / "puntos.csv").exists():
        procesar_base(carpeta, dir_base, cfg)
    if forzar or not (Path(dir_sis) / "puntos.csv").exists():
        procesar(carpeta, dir_sis, cfg, verbose=False)
    return carpeta, time.time() - t0


def metricas_video(dir_pred, gt, visible, agarre, solo_puntos=False):
    pred = leer_puntos(Path(dir_pred) / "puntos.csv")
    n = min(len(pred), len(gt))
    pred, gtn, vis = pred[:n], gt[:n], visible[:n]
    det = M.tasa_deteccion(pred, vis)
    pck_t, pck_d, _ = M.pck(pred, gtn, vis)
    tem, _ = M.temblor(pred)
    fila = dict(deteccion=det, pck=pck_t, pck_detectados=pck_d, temblor=tem,
                error_px=M.error_medio(pred, gtn, vis), n_visibles=int(vis.sum()))
    if not solo_puntos:
        evp = leer_eventos(Path(dir_pred) / "eventos.csv")
        real = [(agarre, "agarrar")] if agarre is not None else []
        vp, fp, fn = M.emparejar_eventos(evp, real, 5, tipos={"agarrar"})
        fila.update(vp=vp, fp=fp, fn=fn)
    return fila, pred, gtn, vis


def agregar(filas, preds):
    """Métricas globales (todos los cuadros juntos)."""
    P = np.concatenate([p for p, _, _ in preds]); G = np.concatenate([g for _, g, _ in preds])
    V = np.concatenate([v for _, _, v in preds])
    tem = [M.temblor(p) for p, _, _ in preds]
    tem_total = sum(t * k for t, k in tem if k) / max(sum(k for _, k in tem), 1)
    r = dict(deteccion=M.tasa_deteccion(P, V), pck=M.pck(P, G, V)[0],
             pck_detectados=M.pck(P, G, V)[1], temblor=tem_total,
             error_px=M.error_medio(P, G, V), cuadros_visibles=int(V.sum()), videos=len(filas))
    if "vp" in filas[0]:
        vp, fp, fn = (sum(f[k] for f in filas) for k in ("vp", "fp", "fn"))
        r.update(f1_eventos=M.f1(vp, fp, fn), vp=vp, fp=fp, fn=fn)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True, help="carpeta donde descomprimieron subject-01")
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados"))
    ap.add_argument("--nombre", default="completo")
    ap.add_argument("--parte", choices=["todas", "desarrollo", "validacion"], default="todas",
                    help="desarrollo = secuencias pares (ajustar/entrenar); validacion = impares (medir)")
    ap.add_argument("--max-secuencias", type=int, default=None)
    ap.add_argument("--camaras", nargs="*", default=None, help="índices (0-7) o seriales de cámara")
    ap.add_argument("--sin", action="append", default=[], choices=list(ETAPAS))
    ap.add_argument("--con", action="append", default=[], choices=list(ETAPAS))
    ap.add_argument("--eventos", choices=["difuso", "svm", "knn"], default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--procesos", type=int, default=1)
    ap.add_argument("--forzar", action="store_true", help="volver a correr aunque ya existan resultados")
    ap.add_argument("--solo-metricas", action="store_true", help="no correr nada, solo medir")
    ap.add_argument("--umbral-mov", type=float, default=0.005,
                    help="m que debe moverse el objeto para marcar el agarre (verificar con el evaluador oficial)")
    a = ap.parse_args(argv)

    ruta_cfg = Path(a.config) if a.config else raiz_proyecto() / "modelos" / "config.json"
    cfg = Config.cargar(ruta_cfg) if ruta_cfg.exists() else Config()
    for e in a.con:
        cfg.activar(e)
    for e in a.sin:
        cfg.desactivar(e)
    if a.eventos:
        cfg.clasificador_eventos = a.eventos

    videos = buscar_videos(a.dexycb, a.max_secuencias, a.camaras, parte=a.parte)
    res = Path(a.resultados)
    dir_base, dir_sis = res / "mediapipe_base", res / a.nombre
    print(f"[evaluar] {len(videos)} videos | variante '{a.nombre}' | {cfg.resumen()}")

    if not a.solo_metricas:
        from dataclasses import asdict
        tareas = [(str(v.carpeta), str(dir_base / v.nombre), str(dir_sis / v.nombre), asdict(cfg), a.forzar)
                  for v in videos]
        t0 = time.time()
        if a.procesos > 1:
            with ProcessPoolExecutor(a.procesos) as ex:
                futuros = [ex.submit(_correr_uno, t) for t in tareas]
                for k, f in enumerate(as_completed(futuros), 1):
                    f.result()
                    print(f"  {k}/{len(tareas)} videos  ({time.time() - t0:.0f} s)", end="\r")
        else:
            for k, t in enumerate(tareas, 1):
                _correr_uno(t)
                print(f"  {k}/{len(tareas)} videos  ({time.time() - t0:.0f} s)", end="\r")
        print()

    import pandas as pd
    filas_b, filas_s, preds_b, preds_s = [], [], [], []
    for v in videos:
        if not (dir_sis / v.nombre / "puntos.csv").exists():
            continue
        gt, vis, agarre = leer_verdad(v, a.umbral_mov)
        fb, pb, g, vv = metricas_video(dir_base / v.nombre, gt, vis, agarre)
        fs, ps, _, _ = metricas_video(dir_sis / v.nombre, gt, vis, agarre)
        filas_b.append(dict(video=v.nombre, sistema="mediapipe", agarre_real=agarre, **fb))
        filas_s.append(dict(video=v.nombre, sistema=a.nombre, agarre_real=agarre, **fs))
        preds_b.append((pb, g, vv)); preds_s.append((ps, g, vv))
    if not filas_s:
        print("No hay resultados para medir."); return
    dir_sis.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas_b + filas_s).to_csv(dir_sis / "por_video.csv", index=False)
    rb, rs = agregar(filas_b, preds_b), agregar(filas_s, preds_s)
    resumen = {"mediapipe": rb, a.nombre: rs, "config": cfg.resumen(), "videos": len(filas_s)}
    (dir_sis / "resumen.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")

    print(f"\n{'métrica':<22}{'MediaPipe':>12}{a.nombre:>16}{'mejora':>10}")
    for k, nombre, mejor_mayor in [("deteccion", "Detección (%)", True), ("pck", "PCK@10 (%)", True),
                                   ("pck_detectados", "PCK@10 detect. (%)", True),
                                   ("temblor", "Temblor (px/c²)", False), ("error_px", "Error medio (px)", False),
                                   ("f1_eventos", "F1 agarre (%)*", True)]:
        b, s = rb.get(k, np.nan), rs.get(k, np.nan)
        d = (s - b) if mejor_mayor else (b - s)
        print(f"{nombre:<22}{b:>12.2f}{s:>16.2f}{d:>+10.2f}")
    print("* F1 de MediaPipe usa nuestra aproximación del detector sencillo (el oficial viene en el evaluador).")
    print(f"\nGuardado en {dir_sis}")
    return resumen


if __name__ == "__main__":
    main()
