"""Llena las tablas y números del reporte (reporte/tablas.tex) con sus resultados.

    python herramientas/generar_tablas.py

Lee (si existen):
  resultados/completo/resumen.json                  métricas globales en subject-01
  resultados/ablacion.csv                           tabla de ablación
  resultados/completo/eventos_cv.csv                comparación de clasificadores de agarre
  resultados/videos_propios/metricas_videos_propios.csv
Lo que falte queda como "--" en el PDF.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from mano.config import raiz_proyecto  # noqa: E402


def f(x, d=1):
    try:
        if x is None or pd.isna(x):
            return "--"
        return f"{float(x):.{d}f}"
    except (TypeError, ValueError):
        return "--"


def esc(t):
    return str(t).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados"))
    ap.add_argument("--nombre", default="validacion", help="carpeta de resultados con las métricas finales")
    ap.add_argument("--destino", default=str(raiz_proyecto() / "reporte" / "tablas.tex"))
    a = ap.parse_args(argv)
    res = Path(a.resultados)
    lineas = ["% Generado por herramientas/generar_tablas.py -- no editar a mano"]

    def macro(nombre, valor):
        lineas.append(rf"\newcommand{{\{nombre}}}{{{valor}}}")

    r = res / a.nombre / "resumen.json"
    if r.exists():
        d = json.loads(r.read_text(encoding="utf-8"))
        b, s = d["mediapipe"], d[a.nombre]
        macro("detMP", f(b["deteccion"])); macro("detSis", f(s["deteccion"]))
        macro("pckMP", f(b["pck"])); macro("pckSis", f(s["pck"]))
        macro("pckdetMP", f(b["pck_detectados"])); macro("pckdetSis", f(s["pck_detectados"]))
        macro("temMP", f(b["temblor"], 2)); macro("temSis", f(s["temblor"], 2))
        macro("errMP", f(b["error_px"])); macro("errSis", f(s["error_px"]))
        macro("fMP", f(b.get("f1_eventos"))); macro("fSis", f(s.get("f1_eventos")))
        macro("nVideos", str(s["videos"])); macro("nCuadros", str(s["cuadros_visibles"]))
    else:
        for m in ("detMP", "detSis", "pckMP", "pckSis", "pckdetMP", "pckdetSis", "temMP", "temSis",
                  "errMP", "errSis", "fMP", "fSis", "nVideos", "nCuadros"):
            macro(m, "--")

    ab = res / "ablacion.csv"
    filas = []
    if ab.exists():
        t = pd.read_csv(ab)
        for _, x in t.iterrows():
            filas.append(f"{esc(x.variante)} & {f(x.deteccion)} & {f(x.pck)} & {f(x.temblor, 2)} & "
                         f"{f(x.f1_agarre)} \\\\")
    macro("tablaAblacion", "\n".join(filas) if filas else r"\multicolumn{5}{c}{(correr herramientas/ablacion.py)} \\")

    e = res / "desarrollo" / "eventos_cv.csv"
    filas = []
    if e.exists():
        t = pd.read_csv(e)
        for _, x in t.iterrows():
            filas.append(f"{esc(x.metodo)} & {f(x.f1_param_defecto)} & {f(x.f1_ajustado)} & "
                         f"{int(x.vp)}/{int(x.fp)}/{int(x.fn)} & {f(x.error_mediano_cuadros)} \\\\")
    macro("tablaEventos", "\n".join(filas) if filas else r"\multicolumn{5}{c}{(correr herramientas/entrenar\_eventos.py)} \\")

    v = res / "videos_propios" / "metricas_videos_propios.csv"
    filas = []
    if v.exists():
        t = pd.read_csv(v)
        for _, x in t.iterrows():
            sis = "MP" if x.sistema.startswith("MediaPipe") else "Sist."
            filas.append(f"{esc(x.video)} & {sis} & {f(x.deteccion)} & {f(x.temblor, 2)} & {f(x.f1_eventos)} & "
                         f"{f(x.f1_agarrar)} & {f(x.f1_soltar)} \\\\")
    macro("tablaPropios", "\n".join(filas) if filas else r"\multicolumn{7}{c}{(correr herramientas/evaluar\_propios.py)} \\")

    destino = Path(a.destino)
    destino.parent.mkdir(exist_ok=True)
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"Tablas del reporte en {destino}")


if __name__ == "__main__":
    main()
