"""Sistema de seguimiento de mano y detección de agarre/suelta.

Uso (formato obligatorio):
    python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>

Escribe en la carpeta de salida:
    puntos.csv   cuadro,x0,y0,...,x20,y20  (vacío si no hay mano)
    eventos.csv  cuadro,evento             (agarrar / soltar)
y, como apoyo, caracteristicas.csv y config_usada.json.

Opciones extra (para la ablación y pruebas):
    --sin iluminacion --sin kalman ...   desactiva etapas
    --con ensamble                       activa el ensamble (más preciso, ~4x más lento)
    --eventos difuso|svm|knn             clasificador de eventos
    --config archivo.json                carga una configuración guardada
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mano.config import ETAPAS, Config  # noqa: E402
from mano.sistema import procesar  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", required=True, help="video (.mp4/.mov/...) o carpeta de imágenes")
    ap.add_argument("--salida", required=True, help="carpeta donde se escriben los CSV")
    ap.add_argument("--sin", action="append", default=[], choices=list(ETAPAS),
                    help="desactiva una etapa (se puede repetir)")
    ap.add_argument("--con", action="append", default=[], choices=list(ETAPAS),
                    help="activa una etapa apagada por defecto (p. ej. --con ensamble)")
    ap.add_argument("--eventos", choices=["difuso", "svm", "knn"], default=None)
    ap.add_argument("--config", default=None, help="config .json (por defecto: modelos/config.json si existe)")
    ap.add_argument("--silencio", action="store_true")
    args = ap.parse_args(argv)

    ruta_cfg = Path(args.config) if args.config else Path(__file__).resolve().parent / "modelos" / "config.json"
    cfg = Config.cargar(ruta_cfg) if ruta_cfg.exists() else Config()
    for etapa in args.con:
        cfg.activar(etapa)
    for etapa in args.sin:
        cfg.desactivar(etapa)
    if args.eventos:
        cfg.clasificador_eventos = args.eventos
    if not args.silencio:
        print(f"[correr] {args.entrada} -> {args.salida}\n         {cfg.resumen()}")
    procesar(args.entrada, args.salida, cfg, verbose=not args.silencio)


if __name__ == "__main__":
    main()
