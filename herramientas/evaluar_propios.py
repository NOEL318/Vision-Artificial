"""Evalúa sus 3 videos de celular: MediaPipe sin cambios contra el sistema.

Convención de archivos en videos_propios/ (pueden cambiarla con --video/--anotaciones):
    buena_luz.mp4   buena_luz_eventos.csv
    poca_luz.mp4    poca_luz_eventos.csv
    rapido.mp4      rapido_eventos.csv
Cada *_eventos.csv es su verdad de terreno anotada a mano:
    cuadro,evento
    42,agarrar
    97,soltar

    python herramientas/evaluar_propios.py                # los 3 videos de videos_propios/
    python herramientas/evaluar_propios.py --video x.mp4 --anotaciones x_eventos.csv

Como no hay puntos verdaderos en sus videos, la "tasa de detección" se mide
sobre los cuadros en los que la mano está visible según su anotación de
intervalos (opcional, --visible) o, si no la dan, sobre todos los cuadros.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mano import metricas as M  # noqa: E402
from mano.config import Config, raiz_proyecto  # noqa: E402
from mano.salida import leer_eventos, leer_puntos  # noqa: E402
from mano.sistema import procesar, procesar_base  # noqa: E402


def evaluar_video(video: Path, anot: Path, dir_res: Path, cfg: Config, forzar=False, visible=None):
    nombre = video.stem
    d_base, d_sis = dir_res / nombre / "mediapipe", dir_res / nombre / "sistema"
    if forzar or not (d_base / "puntos.csv").exists():
        print(f"[{nombre}] MediaPipe sin cambios ...")
        procesar_base(video, d_base, cfg)
    if forzar or not (d_sis / "puntos.csv").exists():
        print(f"[{nombre}] nuestro sistema ...")
        procesar(video, d_sis, cfg)
    real = leer_eventos(anot) if anot and Path(anot).exists() else []
    filas = []
    for etiqueta, d in (("MediaPipe sin cambios", d_base), ("Nuestro sistema", d_sis)):
        P = leer_puntos(d / "puntos.csv")
        vis = leer_visible(visible, len(P)) if visible is not None else np.ones(len(P), bool)
        tem, _ = M.temblor(P)
        evp = leer_eventos(d / "eventos.csv")
        vp, fp, fn = M.emparejar_eventos(evp, real, 5)
        va, fa, na = M.emparejar_eventos(evp, real, 5, tipos={"agarrar"})
        vs, fs, ns = M.emparejar_eventos(evp, real, 5, tipos={"soltar"})
        filas.append(dict(video=nombre, sistema=etiqueta,
                          deteccion=M.tasa_deteccion(P, vis), temblor=tem,
                          f1_eventos=M.f1(vp, fp, fn), f1_agarrar=M.f1(va, fa, na),
                          f1_soltar=M.f1(vs, fs, ns), vp=vp, fp=fp, fn=fn,
                          eventos_reales=len(real), eventos_predichos=len(evp)))
    return filas


def leer_visible(ruta, n):
    """CSV opcional con intervalos 'inicio,fin' de cuadros donde SÍ se ve la mano."""
    if not ruta:
        return None
    v = np.zeros(n, bool)
    for _, f in pd.read_csv(ruta).iterrows():
        v[int(f.iloc[0]):int(f.iloc[1]) + 1] = True
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", default=str(raiz_proyecto() / "videos_propios"))
    ap.add_argument("--video", action="append", default=[])
    ap.add_argument("--anotaciones", action="append", default=[])
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados" / "videos_propios"))
    ap.add_argument("--forzar", action="store_true")
    a = ap.parse_args(argv)

    ruta_cfg = raiz_proyecto() / "modelos" / "config.json"
    cfg = Config.cargar(ruta_cfg) if ruta_cfg.exists() else Config()
    if a.video:
        pares = [(Path(v), Path(a.anotaciones[i]) if i < len(a.anotaciones) else None)
                 for i, v in enumerate(a.video)]
    else:
        carpeta = Path(a.carpeta)
        vids = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
        pares = [(v, v.with_name(v.stem + "_eventos.csv")) for v in vids]
    if not pares:
        raise SystemExit("No encontré videos. Pónganlos en videos_propios/ o usen --video.")

    dir_res = Path(a.resultados)
    filas = []
    for video, anot in pares:
        vis_csv = video.with_name(video.stem + "_visible.csv")
        filas += evaluar_video(video, anot, dir_res, cfg, a.forzar,
                               vis_csv if vis_csv.exists() else None)
    t = pd.DataFrame(filas)
    dir_res.mkdir(parents=True, exist_ok=True)
    t.to_csv(dir_res / "metricas_videos_propios.csv", index=False)
    print("\n" + t[["video", "sistema", "deteccion", "temblor", "f1_eventos", "f1_agarrar", "f1_soltar",
                    "eventos_reales", "eventos_predichos"]].round(2).to_string(index=False))
    print(f"\nGuardado en {dir_res / 'metricas_videos_propios.csv'}")
    print("Nota: el F1 de 'MediaPipe sin cambios' usa nuestra aproximación del detector sencillo.")


if __name__ == "__main__":
    main()
