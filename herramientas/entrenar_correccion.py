"""Aprende la corrección geométrica del sesgo por articulación en subject-01.

    python herramientas/entrenar_correccion.py --dexycb C:/DexYCB --resultados resultados/desarrollo

Usa las mediciones de MediaPipe guardadas en seguimiento.npz (no vuelve a
correr nada). Reporta el PCK antes/después con validación cruzada por
secuencia y guarda modelos/correccion.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from mano import correccion as COR  # noqa: E402
from mano.config import raiz_proyecto  # noqa: E402
from mano.dexycb import buscar_videos, leer_verdad  # noqa: E402
from mano.seguimiento import DETECCION, RECORTE  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True)
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados" / "desarrollo"))
    ap.add_argument("--pliegues", type=int, default=5)
    a = ap.parse_args(argv)

    dir_res = Path(a.resultados)
    datos = []
    for v in buscar_videos(a.dexycb):
        f = dir_res / v.nombre / "seguimiento.npz"
        if not f.exists():
            continue
        z = np.load(f)
        gt, vis, _ = leer_verdad(v)
        n = min(len(gt), len(z["crudos"]))
        ok = vis[:n] & np.isin(z["fuente"][:n], [DETECCION, RECORTE])
        if ok.sum():
            datos.append((v.secuencia, gt[:n][ok], z["crudos"][:n][ok], v.meta["mano_sides"][0]))
    if len(datos) < 3:
        raise SystemExit(f"Muy pocos videos en {dir_res}")
    print(f"[correccion] {len(datos)} videos, {sum(len(d[1]) for d in datos)} cuadros")

    secuencias = sorted({d[0] for d in datos})
    pliegos = np.array_split(np.random.default_rng(0).permutation(secuencias), min(a.pliegues, len(secuencias)))
    e0, e1, lados = [], [], []
    for prueba in pliegos:
        prueba = set(prueba)
        modelo = COR.entrenar([(G, P) for s, G, P, _ in datos if s not in prueba])
        for s, G, P, lado in datos:
            if s in prueba:
                e0.append(np.linalg.norm(P - G, axis=2))
                e1.append(np.linalg.norm(COR.aplicar(P, modelo) - G, axis=2))
                lados.extend([lado] * len(G))
    e0, e1 = np.concatenate(e0), np.concatenate(e1)
    lados = np.array(lados)
    for lado in ("right", "left"):
        m = lados == lado
        if m.any():
            print(f"  mano {lado:5s}: PCK@10 {100 * (e0[m] <= 10).mean():.2f} -> {100 * (e1[m] <= 10).mean():.2f}"
                  f"  ({m.sum()} cuadros)")
    print(f"  validación cruzada por secuencia:  PCK@10 {100 * (e0 <= 10).mean():.2f} -> {100 * (e1 <= 10).mean():.2f}"
          f"   error medio {e0.mean():.2f} -> {e1.mean():.2f} px")
    print("  error por articulación antes :", np.round(e0.mean(0), 1).tolist())
    print("  error por articulación después:", np.round(e1.mean(0), 1).tolist())

    modelo = COR.entrenar([(G, P) for _, G, P, _ in datos])
    destino = raiz_proyecto() / "modelos" / "correccion.json"
    COR.guardar(modelo, destino)
    print(f"Guardado {destino} (cuadros: {modelo['n_pos']} quiralidad +, {modelo['n_neg']} quiralidad -)")


if __name__ == "__main__":
    main()
