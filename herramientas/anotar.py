"""Anotador de eventos para sus videos propios (verdad de terreno).

    python herramientas/anotar.py --video videos_propios/buena_luz.mp4

Teclas:
    espacio  reproducir / pausar
    d / a    avanzar / retroceder 1 cuadro      (D / A: 10 cuadros)
    g        marcar AGARRAR en el cuadro actual  (el objeto empieza a moverse)
    s        marcar SOLTAR en el cuadro actual   (los dedos lo sueltan)
    u        deshacer la última marca
    q        guardar y salir  ->  <video>_eventos.csv

Criterio sugerido (igual que DexYCB): "agarrar" = primer cuadro en que el
objeto se mueve con la mano; "soltar" = primer cuadro en que la mano se
separa / se abre y el objeto queda apoyado.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--salida", default=None)
    a = ap.parse_args()
    video = Path(a.video)
    salida = Path(a.salida) if a.salida else video.with_name(video.stem + "_eventos.csv")
    cap = cv2.VideoCapture(str(video))
    cuadros = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        e = min(1.0, 900 / max(h, w))
        f = cv2.resize(f, None, fx=e, fy=e) if e < 1 else f
        cuadros.append(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1])  # comprimido en memoria
    cap.release()
    marcas = []
    if salida.exists():
        for linea in salida.read_text(encoding="utf-8").splitlines()[1:]:
            c, ev = linea.split(",")
            marcas.append((int(c), ev.strip()))
    t, play = 0, False
    while True:
        img = cv2.imdecode(cuadros[t], cv2.IMREAD_COLOR)
        cv2.putText(img, f"cuadro {t}/{len(cuadros) - 1}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        for c, ev in marcas:
            if c == t:
                cv2.putText(img, ev.upper(), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        n_g = sum(e == "agarrar" for _, e in marcas); n_s = len(marcas) - n_g
        cv2.putText(img, f"agarrar: {n_g}  soltar: {n_s}   (g / s marcar, u deshacer, q guardar)",
                    (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("anotar", img)
        k = cv2.waitKey(33 if play else 0) & 0xFF
        if play and k == 255:
            t = min(t + 1, len(cuadros) - 1)
            continue
        if k == ord(" "):
            play = not play
        elif k == ord("d"):
            t = min(t + 1, len(cuadros) - 1)
        elif k == ord("a"):
            t = max(t - 1, 0)
        elif k == ord("D"):
            t = min(t + 10, len(cuadros) - 1)
        elif k == ord("A"):
            t = max(t - 10, 0)
        elif k in (ord("g"), ord("s")):
            ev = "agarrar" if k == ord("g") else "soltar"
            # si se deja apretada la tecla o se marca dos veces cerca, se reemplaza
            marcas = [(c, e) for c, e in marcas if not (e == ev and abs(c - t) <= 10)]
            marcas.append((t, ev)); marcas.sort(); play = False
        elif k == ord("u") and marcas:
            marcas.pop()
        elif k == ord("q") or k == 27:
            break
    cv2.destroyAllWindows()
    with open(salida, "w", encoding="utf-8") as f:
        f.write("cuadro,evento\n")
        for c, ev in sorted(marcas):
            f.write(f"{c},{ev}\n")
    print(f"{len(marcas)} eventos guardados en {salida}")


if __name__ == "__main__":
    main()
