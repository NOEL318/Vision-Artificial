"""Video lado a lado: MediaPipe solo (izquierda) contra nuestro sistema (derecha).

    python herramientas/lado_a_lado.py --entrada videos_propios/rapido.mp4 --salida entregables/lado_a_lado_rapido.mp4

Si no se dan --base/--sistema, corre ambos (y guarda sus CSV junto al video
de salida). En la demo en vivo: correr.py sobre el video del profesor y luego
este script para mostrar la comparación.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from mano.config import Config, raiz_proyecto  # noqa: E402
from mano.salida import leer_eventos, leer_puntos  # noqa: E402
from mano.video_io import Fuente  # noqa: E402

HUESOS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
          (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def dibujar_mano(img, p, color, grosor):
    if p is None or not np.all(np.isfinite(p)):
        return False
    for a, b in HUESOS:
        cv2.line(img, tuple(np.round(p[a]).astype(int)), tuple(np.round(p[b]).astype(int)), color, grosor, cv2.LINE_AA)
    for q in p:
        cv2.circle(img, tuple(np.round(q).astype(int)), grosor + 1, (255, 255, 255), -1, cv2.LINE_AA)
    return True


def texto(img, t, org, escala, color=(255, 255, 255), fondo=(0, 0, 0)):
    (w, h), b = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + b + 2), fondo, -1)
    cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2, cv2.LINE_AA)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True, help="archivo .mp4")
    ap.add_argument("--base", default=None, help="carpeta con puntos.csv de MediaPipe sin cambios")
    ap.add_argument("--sistema", default=None, help="carpeta con puntos.csv y eventos.csv del sistema")
    ap.add_argument("--ancho", type=int, default=960, help="ancho de cada mitad")
    a = ap.parse_args(argv)

    salida = Path(a.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_cfg = raiz_proyecto() / "modelos" / "config.json"
    cfg = Config.cargar(ruta_cfg) if ruta_cfg.exists() else Config()
    from mano.sistema import procesar, procesar_base
    d_base = Path(a.base) if a.base else salida.with_suffix("") / "mediapipe"
    d_sis = Path(a.sistema) if a.sistema else salida.with_suffix("") / "sistema"
    if not (d_base / "puntos.csv").exists():
        procesar_base(a.entrada, d_base, cfg)
    if not (d_sis / "puntos.csv").exists():
        procesar(a.entrada, d_sis, cfg)
    Pb, Ps = leer_puntos(d_base / "puntos.csv"), leer_puntos(d_sis / "puntos.csv")
    eventos = leer_eventos(d_sis / "eventos.csv")
    estado = np.zeros(len(Ps) + 1, int)
    for c, e in eventos:
        estado[c:] = 1 if e == "agarrar" else 0

    fv = Fuente(a.entrada)
    esc = a.ancho / fv.ancho
    tam = (a.ancho, int(round(fv.alto * esc)))
    vw = cv2.VideoWriter(str(salida), cv2.VideoWriter_fourcc(*"mp4v"), fv.fps, (2 * tam[0], tam[1]))
    det_b = det_s = 0
    rastro = {}
    for t, frame in enumerate(fv):
        izq = cv2.resize(frame, tam); der = izq.copy()
        g = max(1, int(round(2 * a.ancho / 960)))
        pb = Pb[t] * esc if t < len(Pb) else None
        ps = Ps[t] * esc if t < len(Ps) else None
        det_b += dibujar_mano(izq, pb, (60, 60, 230), g)
        det_s += dibujar_mano(der, ps, (60, 200, 60), g)
        e = 1.0 * tam[0] / 960
        texto(izq, "MediaPipe solo", (12, int(34 * e)), 0.9 * e)
        texto(der, "Nuestro sistema", (12, int(34 * e)), 0.9 * e)
        texto(izq, f"cuadro {t}  mano en {100 * det_b / (t + 1):.0f}%", (12, tam[1] - 14), 0.6 * e)
        texto(der, f"cuadro {t}  mano en {100 * det_s / (t + 1):.0f}%", (12, tam[1] - 14), 0.6 * e)
        sost = t < len(estado) and estado[t] == 1
        texto(der, "PINZA CERRADA" if sost else "PINZA ABIERTA", (tam[0] - int(260 * e), int(34 * e)), 0.8 * e,
              fondo=(0, 120, 0) if sost else (90, 90, 90))
        for c, ev in eventos:
            if 0 <= t - c < int(fv.fps * 0.7):
                rastro[c] = ev
                texto(der, ("AGARRA" if ev == "agarrar" else "SUELTA") + f" (cuadro {c})",
                      (tam[0] // 2 - int(150 * e), tam[1] // 2), 1.2 * e, fondo=(0, 0, 180))
        vw.write(np.hstack([izq, der]))
    vw.release()
    print(f"Video lado a lado: {salida}")


if __name__ == "__main__":
    main()
