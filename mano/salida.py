"""Lectura y escritura de los CSV en el formato obligatorio."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ENCABEZADO = ["cuadro"] + [f"{e}{i}" for i in range(21) for e in ("x", "y")]


def escribir_puntos(ruta, puntos: np.ndarray) -> None:
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ENCABEZADO)
        for t, p in enumerate(puntos):
            if np.all(np.isfinite(p)):
                w.writerow([t] + [f"{v:.2f}" for v in p.reshape(-1)])
            else:
                w.writerow([t] + [""] * 42)


def leer_puntos(ruta) -> np.ndarray:
    filas = []
    with open(ruta, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for fila in r:
            vals = fila[1:43]
            if len(vals) < 42 or any(v.strip() == "" for v in vals):
                filas.append(np.full(42, np.nan))
            else:
                filas.append(np.array([float(v) for v in vals]))
    return np.array(filas).reshape(-1, 21, 2) if filas else np.zeros((0, 21, 2))


def escribir_eventos(ruta, eventos) -> None:
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cuadro", "evento"])
        for cuadro, evento in sorted(eventos):
            w.writerow([int(cuadro), evento])


def leer_eventos(ruta):
    eventos = []
    with open(ruta, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        for fila in r:
            if len(fila) < 2 or not fila[0].strip().lstrip("-").isdigit():
                continue  # encabezado o líneas vacías
            eventos.append((int(fila[0]), fila[1].strip().lower()))
    return sorted(eventos)


def escribir_caracteristicas(ruta, X, nombres, extra: dict | None = None) -> None:
    extra = extra or {}
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cuadro"] + list(nombres) + list(extra))
        for t in range(len(X)):
            w.writerow([t] + [f"{v:.5f}" for v in X[t]] + [extra[k][t] for k in extra])


def leer_caracteristicas(ruta, nombres):
    import pandas as pd
    df = pd.read_csv(ruta)
    return df[list(nombres)].to_numpy(dtype=float), df


def asegurar_carpeta(ruta) -> Path:
    p = Path(ruta)
    p.mkdir(parents=True, exist_ok=True)
    return p
