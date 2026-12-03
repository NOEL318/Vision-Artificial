"""Tabla de ablación: el sistema completo y el sistema sin cada etapa.

    python herramientas/ablacion.py --dexycb <raiz> --max-secuencias 20 --camaras 0 4 --procesos 4

Usa las mismas secuencias para todas las variantes. Escribe
resultados/ablacion.csv y resultados/ablacion.md (lista para el reporte).
La ablación de los clasificadores de eventos y del flujo del objeto sale de
herramientas/entrenar_eventos.py (eventos_cv.csv), porque no necesita volver
a correr MediaPipe.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from herramientas import evaluar_dexycb  # noqa: E402
from mano.config import raiz_proyecto  # noqa: E402

VARIANTES = [
    ("completo", []),
    ("sin_iluminacion", ["iluminacion"]),
    ("sin_nitidez", ["nitidez"]),
    ("sin_piel", ["piel"]),
    ("sin_recorte", ["recorte"]),
    ("con_ensamble", ["+ensamble"]),
    ("sin_flujo", ["flujo"]),
    ("sin_kalman", ["kalman"]),
    ("sin_correccion", ["correccion"]),
    ("ninguna_etapa", ["iluminacion", "nitidez", "piel", "recorte", "flujo", "kalman", "correccion"]),
]
TECNICA = {
    "sin_iluminacion": "Corrección de iluminación: gamma adaptativa + CLAHE (2.4)",
    "sin_nitidez": "Filtro bilateral + máscara de enfoque (2.3, 2.5)",
    "sin_piel": "Segmentación de piel YCrCb + Otsu + morfología (1.5, 3.5, 4.3)",
    "sin_recorte": "Recortar y ampliar la región de la mano (2.6)",
    "con_ensamble": "(se AGREGA) promedio con recorte y espejo (2.6), ~4x más lento",
    "sin_flujo": "Flujo óptico Lucas-Kanade para rellenar cuadros (6.5)",
    "sin_kalman": "Kalman + suavizador RTS (6.1)",
    "sin_correccion": "Corrección geométrica del sesgo por articulación (2.6)",
    "ninguna_etapa": "Todas las etapas apagadas (comprobación: debe igualar a MediaPipe)",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True)
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados"))
    ap.add_argument("--parte", choices=["todas", "desarrollo", "validacion"], default="validacion")
    ap.add_argument("--max-secuencias", type=int, default=20)
    ap.add_argument("--camaras", nargs="*", default=None)
    ap.add_argument("--procesos", type=int, default=1)
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--solo", nargs="*", default=None, help="correr solo estas variantes")
    a = ap.parse_args(argv)

    filas, base = [], None
    for nombre, sin in VARIANTES:
        if a.solo and nombre not in a.solo:
            continue
        args = ["--dexycb", a.dexycb, "--resultados", a.resultados, "--nombre", f"abl_{nombre}",
                "--max-secuencias", str(a.max_secuencias), "--procesos", str(a.procesos), "--parte", a.parte]
        if a.camaras:
            args += ["--camaras", *a.camaras]
        for e in sin:
            args += ["--con", e[1:]] if e.startswith("+") else ["--sin", e]
        if a.forzar:
            args.append("--forzar")
        print(f"\n===== {nombre} =====")
        r = evaluar_dexycb.main(args)
        if r is None:
            continue
        base = r["mediapipe"]
        s = r[f"abl_{nombre}"]
        filas.append(dict(variante=nombre, tecnica_quitada=TECNICA.get(nombre, "—"),
                          deteccion=s["deteccion"], pck=s["pck"], temblor=s["temblor"],
                          f1_agarre=s.get("f1_eventos")))
    if base is None:
        return
    filas.insert(0, dict(variante="mediapipe_sin_cambios", tecnica_quitada="(punto de partida)",
                         deteccion=base["deteccion"], pck=base["pck"], temblor=base["temblor"],
                         f1_agarre=base.get("f1_eventos")))
    t = pd.DataFrame(filas)
    comp = t[t.variante == "completo"]
    if len(comp):
        c = comp.iloc[0]
        for k in ("deteccion", "pck", "f1_agarre"):
            t[f"Δ{k}"] = t[k] - c[k]
        t["Δtemblor"] = t["temblor"] - c["temblor"]
    res = Path(a.resultados)
    t.to_csv(res / "ablacion.csv", index=False)
    md = ["| Variante | Técnica quitada | Detección (%) | PCK@10 (%) | Temblor (px/c²) | F1 agarre (%) |",
          "|---|---|---|---|---|---|"]
    for _, f in t.iterrows():
        md.append(f"| {f.variante} | {f.tecnica_quitada} | {f.deteccion:.1f} | {f.pck:.1f} | "
                  f"{f.temblor:.2f} | {f.f1_agarre:.1f} |")
    (res / "ablacion.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + t.round(2).to_string(index=False))
    print(f"\nGuardado en {res / 'ablacion.csv'} y ablacion.md")


if __name__ == "__main__":
    main()
