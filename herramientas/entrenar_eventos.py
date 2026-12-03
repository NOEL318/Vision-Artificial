"""Entrena y compara los detectores de agarre en subject-01 (validación cruzada
agrupada por secuencia, para no mezclar cámaras de la misma toma).

Requiere haber corrido antes:
    python herramientas/evaluar_dexycb.py --dexycb <raiz> --nombre completo ...

Uso:
    python herramientas/entrenar_eventos.py --dexycb <raiz> --resultados resultados/completo

Produce:
    modelos/agarre.joblib            SVM y k-NN entrenados con todo subject-01
    modelos/parametros_eventos.json  parámetros de la decisión temporal por método
    <resultados>/eventos_cv.csv      tabla comparativa (va en el reporte)

Esto NO usa datos de prueba: solo subject-01, que es el conjunto de desarrollo.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mano import eventos as ev  # noqa: E402
from mano import metricas as M  # noqa: E402
from mano.config import Config, raiz_proyecto  # noqa: E402
from mano.dexycb import buscar_videos, leer_verdad  # noqa: E402

REJILLA = dict(costo_cambio=[1.0, 2.0, 3.0, 5.0, 8.0], sesgo=[-0.2, 0.0, 0.2],
               ajuste_agarre=[-3, -2, -1, 0, 1, 2, 3, 4])


def cargar(dir_res: Path, raiz_dex, umbral_mov):
    datos = []
    for v in buscar_videos(raiz_dex):
        f = dir_res / v.nombre / "caracteristicas.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        _, _, agarre = leer_verdad(v, umbral_mov)
        if agarre is None:
            continue
        X = df[ev.NOMBRES_CARACT].to_numpy(float)
        y = (np.arange(len(X)) >= agarre).astype(int)
        datos.append(dict(nombre=v.nombre, grupo=v.secuencia, X=X, y=y, agarre=agarre))
    return datos


def f1_con(datos, evidencias, cfg, params):
    vp = fp = fn = 0
    errores = []
    for d, e in zip(datos, evidencias):
        est = ev._limpiar(ev.viterbi_2estados(e, params["costo_cambio"], params["sesgo"]), cfg.min_cuadros_agarre)
        evs = ev.eventos_de_estados(est, d["X"], cfg, params["ajuste_agarre"], 0)
        a, b, c = M.emparejar_eventos(evs, [(d["agarre"], "agarrar")], 5, tipos={"agarrar"})
        vp += a; fp += b; fn += c
        ag = [t for t, n in evs if n == "agarrar"]
        if ag:
            errores.append(min(abs(t - d["agarre"]) for t in ag))
    return M.f1(vp, fp, fn), vp, fp, fn, (np.median(errores) if errores else np.nan)


def mejor_rejilla(datos, evidencias, cfg):
    mejor = None
    for cc, sg, aj in itertools.product(*REJILLA.values()):
        p = dict(costo_cambio=cc, sesgo=sg, ajuste_agarre=aj)
        r = f1_con(datos, evidencias, cfg, p)
        if mejor is None or r[0] > mejor[1][0]:
            mejor = (p, r)
    return mejor


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dexycb", required=True)
    ap.add_argument("--resultados", default=str(raiz_proyecto() / "resultados" / "desarrollo"))
    ap.add_argument("--pliegues", type=int, default=5)
    ap.add_argument("--max-muestras", type=int, default=20000)
    ap.add_argument("--umbral-mov", type=float, default=0.005)
    a = ap.parse_args(argv)

    from sklearn.model_selection import GroupKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import joblib

    cfg = Config()
    dir_res = Path(a.resultados)
    datos = cargar(dir_res, a.dexycb, a.umbral_mov)
    if len(datos) < 4:
        raise SystemExit(f"Muy pocos videos con características en {dir_res} ({len(datos)}).")
    print(f"[entrenar] {len(datos)} videos, {sum(len(d['y']) for d in datos)} cuadros")

    def modelos():
        return {
            "svm": make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale", class_weight="balanced")),
            "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance")),
        }

    def submuestrear(X, y, rng):
        if len(y) <= a.max_muestras:
            return X, y
        idx = rng.choice(len(y), a.max_muestras, replace=False)
        return X[idx], y[idx]

    # probabilidades fuera de pliegue
    grupos = np.array([d["grupo"] for d in datos])
    oof = {k: [None] * len(datos) for k in ("svm", "knn")}
    n_pl = min(a.pliegues, len(set(grupos)))
    rng = np.random.default_rng(0)
    for k_pl, (tr, te) in enumerate(GroupKFold(n_pl).split(np.zeros(len(datos)), groups=grupos), 1):
        Xtr = np.vstack([datos[i]["X"] for i in tr]); ytr = np.concatenate([datos[i]["y"] for i in tr])
        Xtr, ytr = submuestrear(Xtr, ytr, rng)
        for nombre, mdl in modelos().items():
            mdl.fit(Xtr, ytr)
            for i in te:
                oof[nombre][i] = ev.evidencia_clasificador(mdl, datos[i]["X"])
        print(f"  pliegue {k_pl}/{n_pl} listo")

    evidencias = {"difuso": [ev.evidencia_difusa(d["X"]) for d in datos], **oof}
    filas, params = [], {}
    for metodo, evs in evidencias.items():
        defecto = dict(costo_cambio=2.5, sesgo=0.0, ajuste_agarre=1)
        r0 = f1_con(datos, evs, cfg, defecto)
        p, r = mejor_rejilla(datos, evs, cfg)
        params[metodo] = p
        filas.append(dict(metodo=metodo, f1_param_defecto=r0[0], f1_ajustado=r[0], vp=r[1], fp=r[2], fn=r[3],
                          error_mediano_cuadros=r[4], **p))
        print(f"  {metodo:7s} F1 por defecto {r0[0]:5.1f} | ajustado {r[0]:5.1f}  {p}")

    # ablación del descriptor de flujo del objeto (sin las columnas de flujo)
    cols_flujo = [ev.NOMBRES_CARACT.index(c) for c in
                  ("acompana", "acompana_def", "acompana_pasada", "acompana_futura", "mov_objeto")]
    datos_sf = [dict(d, X=d["X"].copy()) for d in datos]
    for d in datos_sf:
        d["X"][:, cols_flujo] = [0.5, 0.0, 0.5, 0.5, 0.0]
    p, r = mejor_rejilla(datos_sf, [ev.evidencia_difusa(d["X"]) for d in datos_sf], cfg)
    filas.append(dict(metodo="difuso_sin_flujo_objeto", f1_param_defecto=np.nan, f1_ajustado=r[0],
                      vp=r[1], fp=r[2], fn=r[3], error_mediano_cuadros=r[4], **p))
    print(f"  difuso sin flujo del objeto: F1 {r[0]:5.1f}")

    tabla = pd.DataFrame(filas)
    tabla.to_csv(dir_res / "eventos_cv.csv", index=False)
    print("\n" + tabla.round(2).to_string(index=False))

    # modelos finales con todo subject-01
    Xall = np.vstack([d["X"] for d in datos]); yall = np.concatenate([d["y"] for d in datos])
    Xall, yall = submuestrear(Xall, yall, rng)
    finales = modelos()
    for mdl in finales.values():
        mdl.fit(Xall, yall)
    dir_mod = raiz_proyecto() / "modelos"
    dir_mod.mkdir(exist_ok=True)
    joblib.dump(finales, dir_mod / "agarre.joblib")
    (dir_mod / "parametros_eventos.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    mejor = max(filas[:3], key=lambda f: f["f1_ajustado"])["metodo"]
    ruta_cfg = dir_mod / "config.json"
    cfg_final = Config.cargar(ruta_cfg) if ruta_cfg.exists() else Config()
    cfg_final.clasificador_eventos = mejor
    cfg_final.guardar(ruta_cfg)
    print(f"\nGuardado modelos/agarre.joblib y modelos/parametros_eventos.json.")
    print(f"Mejor método en validación cruzada: {mejor} -> quedó como predeterminado en modelos/config.json")


if __name__ == "__main__":
    main()
