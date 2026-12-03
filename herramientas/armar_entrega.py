"""Arma el .zip de la entrega final (un solo archivo para Blackboard).

    python herramientas/armar_entrega.py

Incluye: código (correr.py, requirements.txt, LEEME.md, mano/, herramientas/,
pruebas/), modelos/, reporte (PDF + fuentes), videos propios con sus
anotaciones, los CSV de salida, el video lado a lado, las métricas y la
presentación (cualquier .pdf o .pptx que pongan en entregables/).
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
NOMBRE = "Entrega_final_Saucedo_Rincon.zip"


def agregar(z, ruta: Path, arc: str):
    if ruta.is_file():
        z.write(ruta, arc)
        return 1
    return 0


def main():
    destino = RAIZ / NOMBRE
    n = 0
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["correr.py", "requirements.txt", "LEEME.md", ".gitignore"]:
            n += agregar(z, RAIZ / f, f)
        for carpeta in ["mano", "herramientas", "pruebas", ".vscode"]:
            for p in sorted((RAIZ / carpeta).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and "datos" not in p.relative_to(RAIZ).parts[1:2]:
                    n += agregar(z, p, p.relative_to(RAIZ).as_posix())
        for p in sorted((RAIZ / "modelos").glob("*")):
            n += agregar(z, p, f"modelos/{p.name}")
        for p in [RAIZ / "reporte" / "reporte.pdf", RAIZ / "reporte" / "reporte.tex", RAIZ / "reporte" / "tablas.tex"]:
            n += agregar(z, p, f"reporte/{p.name}")
        for p in sorted((RAIZ / "reporte" / "figuras").glob("*.png")):
            n += agregar(z, p, f"reporte/figuras/{p.name}")
        vp = RAIZ / "videos_propios"
        for p in sorted(vp.glob("*")):
            if p.suffix.lower() in {".mp4", ".mov", ".csv"}:
                n += agregar(z, p, f"videos_propios/{p.name}")
        rv = RAIZ / "resultados" / "videos_propios"
        for p in sorted(rv.glob("*/*/*.csv")):
            if p.name in ("puntos.csv", "eventos.csv"):
                n += agregar(z, p, f"salidas_videos_propios/{p.parent.parent.name}/{p.parent.name}/{p.name}")
        n += agregar(z, rv / "metricas_videos_propios.csv", "resultados/metricas_videos_propios.csv")
        res = RAIZ / "resultados"
        for f in ["ablacion.csv", "ablacion.md", "validacion/resumen.json", "validacion/por_video.csv",
                  "desarrollo/resumen.json", "desarrollo/eventos_cv.csv", "desarrollo/rejilla_kalman.csv"]:
            n += agregar(z, res / f, f"resultados/{f}")
        for p in sorted((RAIZ / "entregables").glob("*")):
            if p.suffix.lower() in {".mp4", ".pdf", ".pptx"}:
                n += agregar(z, p, f"entregables/{p.name}")
    mb = destino.stat().st_size / 1e6
    print(f"Listo: {destino} ({n} archivos, {mb:.1f} MB)")
    if not any((RAIZ / "entregables").glob("*.pdf")) and not any((RAIZ / "entregables").glob("*.pptx")):
        print("AVISO: no encontré la presentación en entregables/ (.pdf o .pptx). Descárguenla y vuelvan a correr esto.")


if __name__ == "__main__":
    sys.exit(main())
