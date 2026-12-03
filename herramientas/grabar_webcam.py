"""Graba un video corto con la cámara de la laptop (para pruebas rápidas).

    python herramientas/grabar_webcam.py --salida videos_propios/prueba.mp4 --segundos 10

Muestra la cámara en una ventana; presiona q para terminar antes.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="videos_propios/prueba.mp4")
    ap.add_argument("--segundos", type=float, default=10)
    ap.add_argument("--camara", type=int, default=0)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.camara, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(a.camara)
    if not cap.isOpened():
        cap = cv2.VideoCapture(a.camara)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, f = cap.read()
    if not ok:
        raise SystemExit("La cámara no entrega imágenes.")
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    h, w = f.shape[:2]
    vw = cv2.VideoWriter(a.salida, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    print("Grabando... (en 3 s empieza)")
    t_ini = time.time() + 3
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ahora = time.time()
        vista = f.copy()
        if ahora < t_ini:
            cv2.putText(vista, f"empieza en {t_ini - ahora:.0f}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        else:
            vw.write(f); n += 1
            cv2.putText(vista, f"GRABANDO {ahora - t_ini:.1f}/{a.segundos:.0f} s", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            if ahora - t_ini >= a.segundos:
                break
        cv2.imshow("grabar (q para terminar)", vista)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); vw.release(); cv2.destroyAllWindows()
    print(f"Listo: {a.salida} ({n} cuadros)")


if __name__ == "__main__":
    main()
