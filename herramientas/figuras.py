"""Figuras para el reporte y la presentación (se guardan en reporte/figuras/).

    python herramientas/figuras.py --dexycb <raiz>

Genera:
  diagrama_bloques.png    diagrama del sistema
  metricas.png            MediaPipe vs sistema (las 3 métricas del objetivo 1)
  trayectoria.png         coordenada x de la punta del índice: verdad, MediaPipe y sistema
  fallas.png              los cuadros con mayor error del sistema (análisis de fallas)
  eventos_<video>.png     evidencia de agarre y eventos vs verdad (videos propios)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings  # noqa: E402

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mano.config import raiz_proyecto  # noqa: E402
from mano.dexycb import buscar_videos, leer_verdad  # noqa: E402
from mano.salida import leer_eventos, leer_puntos  # noqa: E402
from mano.video_io import listar_imagenes  # noqa: E402

AZUL, NARANJA, VERDE, GRIS = "#2a6fdb", "#e8772e", "#2e9d55", "#777777"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def diagrama(destino):
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.set_xlim(0, 112); ax.set_ylim(0, 50); ax.axis("off")

    def caja(x, y, w, h, txt, color):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                                                       fc=color, ec="#333333", lw=0.7))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.3, linespacing=1.15)

    def flecha(x0, y0, x1, y1, txt=None, dx=1.0, dy=1.0):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"))
        if txt:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, txt, fontsize=5.8, color="#444444")

    gris, az, nar, ver = "#eeeeee", "#dbe8fb", "#fde3cf", "#d6f0de"
    # fila superior: objetivo 1, camino normal
    caja(0.5, 37, 13, 9, "Video de celular\no carpeta DexYCB", gris)
    caja(18, 37, 15, 9, "MediaPipe Hands\n(modo video,\nmismos ajustes)", az)
    caja(38, 37, 17, 9, "Refinar: recorte\nampliado + espejo\ny promediar (2.6)", az)
    caja(60, 37, 16, 9, "Kalman + RTS (6.1)\n+ corrección\ngeométrica (2.6)", ver)
    caja(81, 37, 13, 9, "puntos.csv", gris)
    # fila media: cuadros sin mano
    caja(18, 20, 15, 10, "Mejora de imagen:\ngamma + CLAHE (2.4)\nbilateral + enfoque\n(2.3, 2.5)", nar)
    caja(38, 20, 17, 10, "Reintento en recorte\nampliado (2.6) guiado\npor la pista o por\npiel YCrCb (1.5, 4.3)", nar)
    caja(60, 20, 16, 10, "Flujo óptico\nLucas-Kanade (6.5)\nrellena huecos\ncortos", nar)
    # objetivo 2
    caja(81, 20, 13, 10, "Descriptores:\ncierre, rapidez,\n¿el objeto acompaña\na la mano? (LK)", ver)
    caja(81, 3, 13, 10, "Lógica difusa /\nSVM / k-NN\n+ Viterbi 2 estados", ver)
    caja(98, 3, 13, 10, "eventos.csv\n(agarrar /\nsoltar)", gris)
    flecha(13.5, 41.5, 18, 41.5); flecha(33, 41.5, 38, 41.5, "mano", -1.8, 1.0)
    flecha(55, 41.5, 60, 41.5); flecha(76, 41.5, 81, 41.5)
    flecha(25.5, 37, 25.5, 30, "sin mano", 0.8, 0)
    flecha(33, 25, 38, 25); flecha(55, 25, 60, 25, "sin\nmano", -1.6, 1.0)
    flecha(50, 30, 63, 37, "encontrada", 1.5, -1.5); flecha(68, 30, 68, 37)
    flecha(87.5, 37, 87.5, 30); flecha(87.5, 20, 87.5, 13); flecha(94, 8, 98, 8)
    ax.text(0.5, 48.5, "Objetivo 1: seguimiento", fontsize=7, weight="bold", color="#2a4f8a")
    ax.text(96, 26, "Objetivo 2", fontsize=7, weight="bold", color="#2e7d4f")
    fig.savefig(destino, dpi=240, bbox_inches="tight"); plt.close(fig)


def grafica_metricas(resumen, destino, nombre="completo"):
    r = json.loads(Path(resumen).read_text(encoding="utf-8"))
    b, s = r["mediapipe"], r[nombre]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for ax, (k, t) in zip(axs, [("deteccion", "Detección (%) ↑"), ("pck", "PCK@10 px (%) ↑"),
                                ("temblor", "Temblor (px/cuadro²) ↓")]):
        vals = [b[k], s[k]]
        barras = ax.bar(["MediaPipe", "Sistema"], vals, color=[GRIS, AZUL], width=0.6)
        ax.bar_label(barras, fmt="%.1f", fontsize=8)
        ax.set_title(t, fontsize=9); ax.set_ylim(0, max(vals) * 1.2)
    fig.tight_layout(); fig.savefig(destino, dpi=220); plt.close(fig)


def _datos_video(v, res, base):
    gt, vis, ag = leer_verdad(v)
    Pb = leer_puntos(base / v.nombre / "puntos.csv")
    Ps = leer_puntos(res / v.nombre / "puntos.csv")
    n = min(len(gt), len(Pb), len(Ps))
    return gt[:n], vis[:n], ag, Pb[:n], Ps[:n]


def trayectoria(videos, res, base, destino):
    # el video donde MediaPipe pierde más cuadros pero sí hay mano
    mejor, peor_det = None, 101
    for v in videos:
        if not (res / v.nombre / "puntos.csv").exists():
            continue
        gt, vis, ag, Pb, Ps = _datos_video(v, res, base)
        if vis.sum() < 20:
            continue
        det = np.isfinite(Pb[vis, 8, 0]).mean() * 100
        if det < peor_det:
            mejor, peor_det = v, det
    if mejor is None:
        return
    gt, vis, ag, Pb, Ps = _datos_video(mejor, res, base)
    t = np.arange(len(gt))
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.plot(t, np.where(vis, gt[:, 8, 0], np.nan), color="black", lw=1.6, label="verdad (DexYCB)")
    ax.plot(t, Pb[:, 8, 0], "o-", color=GRIS, ms=2.5, lw=0.8, label="MediaPipe sin cambios")
    ax.plot(t, Ps[:, 8, 0], color=AZUL, lw=1.3, label="nuestro sistema")
    if ag is not None:
        ax.axvline(ag, color=VERDE, ls="--", lw=1); ax.text(ag + 0.5, ax.get_ylim()[1], "agarre", color=VERDE, va="top")
    ax.set_xlabel("cuadro"); ax.set_ylabel("x punta del índice (px)")
    ax.set_title(f"{mejor.nombre}", fontsize=8); ax.legend(fontsize=7, ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(destino, dpi=220); plt.close(fig)


def fallas(videos, res, base, destino, k=6):
    casos = []
    for v in videos:
        if not (res / v.nombre / "puntos.csv").exists():
            continue
        gt, vis, ag, Pb, Ps = _datos_video(v, res, base)
        with np.errstate(all="ignore"):
            err = np.nanmean(np.linalg.norm(Ps - gt, axis=2), axis=1)
        err = np.where(vis & np.isfinite(err), err, -1)
        perdido = vis & ~np.isfinite(Ps[:, 0, 0])
        for t in np.argsort(-err)[:2]:
            if err[t] > 0:
                casos.append((err[t], v, int(t), "error alto"))
        for t in np.flatnonzero(perdido)[:1]:
            casos.append((1e6, v, int(t), "sin detección"))
    casos.sort(key=lambda c: -c[0])
    elegidos, vistos = [], set()
    for c in casos:
        if c[1].nombre not in vistos:
            elegidos.append(c); vistos.add(c[1].nombre)
        if len(elegidos) == k:
            break
    if not elegidos:
        return
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.0))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (e, v, t, tipo) in zip(axs.ravel(), elegidos):
        img = cv2.imread(str(listar_imagenes(v.carpeta)[t]))[:, :, ::-1].copy()
        gt, vis, ag, Pb, Ps = _datos_video(v, res, base)
        for P, col in ((gt, (0, 0, 0)), (Pb, (150, 150, 150)), (Ps, (42, 111, 219))):
            if np.isfinite(P[t]).all():
                for q in P[t]:
                    cv2.circle(img, tuple(np.round(q).astype(int)), 3, col, -1)
        pts = gt[t][np.isfinite(gt[t][:, 0])]
        if len(pts):
            x0, y0 = np.maximum(pts.min(0) - 70, 0).astype(int)
            x1, y1 = (pts.max(0) + 70).astype(int)
            img = img[y0:y1, x0:x1]
        ax.imshow(img)
        ax.set_title(f"{tipo}" + (f" ({e:.0f} px)" if e < 1e6 else "") + f"\ncuadro {t}", fontsize=7)
    fig.suptitle("negro: verdad · gris: MediaPipe · azul: sistema", fontsize=8)
    fig.tight_layout(); fig.savefig(destino, dpi=220); plt.close(fig)


def eventos_propios(dir_vp, destino_dir):
    dir_vp = Path(dir_vp)
    if not dir_vp.exists():
        return
    for d in sorted(p for p in dir_vp.iterdir() if (p / "sistema" / "caracteristicas.csv").exists()):
        df = pd.read_csv(d / "sistema" / "caracteristicas.csv")
        pred = leer_eventos(d / "sistema" / "eventos.csv")
        anot = sorted(raiz_proyecto().joinpath("videos_propios").glob(f"{d.name}_eventos.csv"))
        real = leer_eventos(anot[0]) if anot else []
        fig, ax = plt.subplots(figsize=(7.2, 2.2))
        ax.plot(df["cuadro"], df["evidencia"], color=GRIS, lw=0.8, label="evidencia de agarre")
        ax.fill_between(df["cuadro"], 0, df["sosteniendo"], color=AZUL, alpha=0.15, label="sosteniendo (sistema)")
        for c, e in real:
            ax.axvline(c, color=VERDE if e == "agarrar" else NARANJA, lw=1.4)
        for c, e in pred:
            ax.plot(c, 1.08, "v", color=VERDE if e == "agarrar" else NARANJA, ms=6)
        ax.set_ylim(-1.1, 1.2); ax.set_xlabel("cuadro")
        ax.set_title(f"{d.name}: líneas = anotación (verde agarrar, naranja soltar); ▼ = sistema", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(Path(destino_dir) / f"eventos_{d.name}.png", dpi=220); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dexycb", default=None)
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados"))
    ap.add_argument("--nombre", default="validacion")
    ap.add_argument("--destino", default=str(raiz_proyecto() / "reporte" / "figuras"))
    a = ap.parse_args(argv)
    dest = Path(a.destino); dest.mkdir(parents=True, exist_ok=True)
    res = Path(a.resultados)
    diagrama(dest / "diagrama_bloques.png")
    if (res / a.nombre / "resumen.json").exists():
        grafica_metricas(res / a.nombre / "resumen.json", dest / "metricas.png", a.nombre)
    if a.dexycb:
        videos = buscar_videos(a.dexycb)
        trayectoria(videos, res / a.nombre, res / "mediapipe_base", dest / "trayectoria.png")
        fallas(videos, res / a.nombre, res / "mediapipe_base", dest / "fallas.png")
    eventos_propios(res / "videos_propios", dest)
    print(f"Figuras en {dest}: " + ", ".join(p.name for p in sorted(dest.glob("*.png"))))


if __name__ == "__main__":
    main()
