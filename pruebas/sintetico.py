"""Genera datos sintéticos para probar el código sin MediaPipe ni DexYCB.

    python pruebas/sintetico.py --salida pruebas/datos

Crea:
  * video_propio.mp4 + video_propio_verdad.npz + video_propio_anotaciones.csv
    (2 agarres y 2 sueltas, un tramo oscuro y un tramo rápido)
  * dexycb_falso/20200709-subject-01/<secuencia>/<camara>/color_*.jpg + labels_*.npz
    con la misma estructura de DexYCB (1 agarre por secuencia)
Solo sirve para verificar que el código corre de punta a punta; los números
que salen NO son resultados del proyecto.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

ABIERTA = np.array([
    [0, 0],
    [-0.35, -0.25], [-0.6, -0.45], [-0.8, -0.65], [-0.95, -0.85],
    [-0.3, -1.0], [-0.35, -1.4], [-0.38, -1.65], [-0.4, -1.85],
    [0.0, -1.0], [0.0, -1.45], [0.0, -1.72], [0.0, -1.95],
    [0.25, -0.95], [0.3, -1.35], [0.33, -1.6], [0.35, -1.8],
    [0.45, -0.85], [0.55, -1.15], [0.6, -1.35], [0.65, -1.5],
])
CERRADA = ABIERTA.copy()
for base, dedos in [(5, (6, 7, 8)), (9, (10, 11, 12)), (13, (14, 15, 16)), (17, (18, 19, 20))]:
    mcp = ABIERTA[base]
    CERRADA[dedos[0]] = mcp + [0.05, -0.3]
    CERRADA[dedos[1]] = mcp + [0.1, -0.15]
    CERRADA[dedos[2]] = mcp + [0.1, 0.05]
CERRADA[3] = [-0.55, -0.75]
CERRADA[4] = [-0.3, -0.85]
HUESOS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
          (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
          (5, 9), (9, 13), (13, 17)]
PIEL = (130, 160, 220)


def forma(muneca, cierre, s):
    return np.asarray(muneca) + ((1 - cierre) * ABIERTA + cierre * CERRADA) * s


def punto_agarre(p):
    return p[[4, 8, 12]].mean(axis=0)


def fondo(ancho, alto, semilla):
    rng = np.random.default_rng(semilla)
    img = np.full((alto, ancho, 3), 150, np.uint8)
    img = cv2.add(img, rng.integers(0, 25, (alto, ancho, 3), dtype=np.uint8))
    for _ in range(12):
        x, y = rng.integers(0, ancho), rng.integers(0, alto)
        c = tuple(int(v) for v in rng.integers(60, 200, 3))
        cv2.rectangle(img, (x, y), (x + rng.integers(20, 80), y + rng.integers(20, 80)), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def dibujar(img, p, s, obj, oscuro):
    out = img.copy()
    g = int(max(3, 0.22 * s))
    for a, b in HUESOS:
        cv2.line(out, tuple(p[a].astype(int)), tuple(p[b].astype(int)), PIEL, g, cv2.LINE_AA)
    palma = p[[0, 5, 9, 13, 17]].mean(axis=0).astype(int)
    cv2.circle(out, tuple(palma), int(0.5 * s), PIEL, -1, cv2.LINE_AA)
    cv2.circle(out, tuple(palma), int(0.15 * s), (255, 0, 0), -1, cv2.LINE_AA)  # marca del detector falso
    if obj is not None:   # objeto con textura (cuadros), queda frente a los dedos
        c = obj.astype(int) + [0, int(0.35 * s)]; h = int(0.4 * s); paso = max(4, h // 3)
        for yy in range(c[1] - h, c[1] + h, paso):
            for xx in range(c[0] - h, c[0] + h, paso):
                col = (40, 160, 40) if ((xx - c[0] + h) // paso + (yy - c[1] + h) // paso) % 2 else (20, 70, 120)
                cv2.rectangle(out, (xx, yy), (min(xx + paso, c[0] + h), min(yy + paso, c[1] + h)), col, -1)
    if oscuro:
        out = (out.astype(np.float32) * 0.3).astype(np.uint8)
        ruido = np.random.default_rng(int(palma[0] * 7 + palma[1])).normal(0, 4, out.shape)
        out = np.clip(out + ruido, 0, 255).astype(np.uint8)
    return out


def trayectoria(ciclos, s):
    """ciclos: lista de dict(inicio, objeto, destino, salida, rapido).
    Regresa listas por cuadro de (muñeca, cierre, pos_objeto, id_objeto) y eventos."""
    cuadros, eventos = [], []

    def interp(a, b, n):
        return [a + (b - a) * (k + 1) / n for k in range(n)]

    for c in ciclos:
        k_ap, k_lleva, k_sal = (12, 18, 12) if c["rapido"] else (28, 38, 26)
        off = punto_agarre(forma([0, 0], 1.0, s))  # agarre respecto a la muñeca, mano cerrada
        m_obj = np.array(c["objeto"]) - off
        m_dest = np.array(c["destino"]) - off
        obj = np.array(c["objeto"], float)
        for m in interp(np.array(c["inicio"], float), m_obj, k_ap):
            cuadros.append((m, 0.0, obj.copy()))
        for k in range(12):                                   # se detiene y cierra
            cuadros.append((m_obj, min(1.0, k / 8), obj.copy()))
        eventos.append((len(cuadros), "agarrar"))
        for k, m in enumerate(interp(m_obj, m_dest, k_lleva)):  # lleva en arco
            m = m + [0, -60 * np.sin(np.pi * (k + 1) / k_lleva)]
            cuadros.append((m, 1.0, m + off))
        obj = m_dest + off
        for k in range(12):                                   # se detiene y abre
            cierre = 1.0 if k < 3 else max(0.0, 1 - (k - 2) / 6)
            if k == 4:
                eventos.append((len(cuadros), "soltar"))
            cuadros.append((m_dest, cierre, obj.copy()))
        for m in interp(m_dest, np.array(c["salida"], float), k_sal):
            cuadros.append((m, 0.0, obj.copy()))
    return cuadros, eventos


def renderizar(cuadros, s, ancho, alto, oscuros=(), semilla=0):
    base = fondo(ancho, alto, semilla)
    imgs, puntos, objs = [], [], []
    for t, (m, cierre, obj) in enumerate(cuadros):
        p = forma(m, cierre, s)
        imgs.append(dibujar(base, p, s, obj, any(a <= t < b for a, b in oscuros)))
        puntos.append(p)
        objs.append(obj)
    return imgs, np.array(puntos), np.array(objs)


def video_propio(carpeta: Path):
    s = 55
    ciclos = [
        dict(inicio=(90, 420), objeto=(230, 300), destino=(470, 300), salida=(330, 430), rapido=False),
        dict(inicio=(330, 430), objeto=(200, 330), destino=(500, 330), salida=(320, 440), rapido=True),
        dict(inicio=(320, 440), objeto=(260, 310), destino=(480, 310), salida=(300, 430), rapido=False),
    ]
    cuadros, eventos = trayectoria(ciclos, s)
    n = len(cuadros)
    oscuros = [(int(0.68 * n), int(0.95 * n))]
    imgs, puntos, objs = renderizar(cuadros, s, 640, 480, oscuros)
    ruta = carpeta / "video_propio.mp4"
    vw = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for im in imgs:
        vw.write(im)
    vw.release()
    np.savez(carpeta / "video_propio_verdad.npz", puntos=puntos, fps=30.0,
             oscuro=np.array([any(a <= t < b for a, b in oscuros) for t in range(n)]))
    with open(carpeta / "video_propio_anotaciones.csv", "w", encoding="utf-8") as f:
        f.write("cuadro,evento\n")
        for c, e in eventos:
            f.write(f"{c},{e}\n")
    print(f"video sintético: {ruta} ({n} cuadros, {len(eventos)} eventos)")


def dexycb_falso(carpeta: Path, n_seq=4, n_cam=2):
    raiz = carpeta / "dexycb_falso" / "20200709-subject-01"
    rng = np.random.default_rng(1)
    for q in range(n_seq):
        seq = raiz / f"20200709_1415{q:02d}"
        series = [f"84{q}{c}22070{c}" for c in range(n_cam)]
        meta = dict(serials=series, num_frames=72, ycb_ids=[3, 7], ycb_grasp_ind=0,
                    mano_sides=["right"], mano_calib=["mano_20200709_140042_subject-01_right"],
                    pcd_scale=1.0)
        seq.mkdir(parents=True, exist_ok=True)
        (seq / "meta.yml").write_text(yaml.safe_dump(meta))
        for ci, serie in enumerate(series):
            s = 45 + 10 * ci
            obj = np.array([260 + rng.integers(-40, 40), 300 + rng.integers(-20, 20)], float)
            c = dict(inicio=(120, 440), objeto=tuple(obj), destino=(obj[0] + 40, obj[1] - 120),
                     salida=(400, 300), rapido=bool(q % 2))
            cuadros, eventos = trayectoria([c], s)
            cuadros = (cuadros + [cuadros[-1]] * 72)[:72]
            oscuros = [(0, 72)] if q == 3 else []
            imgs, puntos, objs = renderizar(cuadros, s, 640, 480, oscuros, semilla=q * 10 + ci)
            cam = seq / serie
            cam.mkdir(exist_ok=True)
            for t, im in enumerate(imgs):
                cv2.imwrite(str(cam / f"color_{t:06d}.jpg"), im)
                j = puntos[t][None].astype(np.float32)
                pose = np.zeros((2, 3, 4), np.float32)
                pose[:, :, :3] = np.eye(3)
                pose[0, :2, 3] = objs[t] / 1000.0
                pose[1, :2, 3] = [0.1, 0.1]
                np.savez_compressed(cam / f"labels_{t:06d}.npz", joint_2d=j, pose_y=pose,
                                    seg=np.zeros((480, 640), np.uint8),
                                    joint_3d=np.zeros((1, 21, 3), np.float32),
                                    pose_m=np.zeros((1, 51), np.float32))
            np.savez(cam / "verdad_sintetica.npz", puntos=puntos, fps=30.0,
                     oscuro=np.full(72, q == 3))
    print(f"DexYCB falso: {raiz}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="pruebas/datos")
    a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    video_propio(out)
    dexycb_falso(out)
