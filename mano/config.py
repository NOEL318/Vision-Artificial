"""Configuración del sistema.

Cada etapa del curso tiene un interruptor para poder medir su aporte en la
tabla de ablación (resultado con y sin la etapa).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
import json
from pathlib import Path

# Nombre corto de cada etapa -> atributo de Config. Se usa en --sin <etapa>.
ETAPAS = {
    "iluminacion": "usar_iluminacion",   # 2.4 gamma adaptativa + CLAHE
    "nitidez": "usar_nitidez",           # 2.3/2.5 filtro bilateral + máscara de enfoque
    "piel": "usar_piel",                 # 1.5/3.5 + 4.3-4.5 piel por color + morfología
    "recorte": "usar_recorte",           # 2.6 recortar y ampliar la región de la mano
    "ensamble": "usar_ensamble",         # recorte espejado promediado (variante de 2.6)
    "flujo": "usar_flujo",               # 6.5 flujo óptico Lucas-Kanade para rellenar
    "kalman": "usar_kalman",             # 6.1 Kalman + suavizador RTS
    "flujo_objeto": "usar_flujo_objeto", # 6.5 flujo en la zona de agarre (objetivo 2)
    "correccion": "usar_correccion",     # 2.6 corrección geométrica del sesgo por articulación
}


@dataclass
class Config:
    # ---------------- etapas (ablación) ----------------
    usar_iluminacion: bool = True
    usar_nitidez: bool = True
    usar_piel: bool = True
    usar_recorte: bool = True
    usar_ensamble: bool = False       # ~4x más lento; se activa con --con ensamble
    usar_flujo: bool = True
    usar_kalman: bool = True
    usar_flujo_objeto: bool = True
    usar_correccion: bool = True       # requiere modelos/correccion.json (entrenar_correccion.py)
    modelo_correccion: str = "modelos/correccion.json"
    # "difuso" (no requiere entrenamiento), "svm" o "knn" (requieren modelo entrenado)
    clasificador_eventos: str = "difuso"
    modelo_eventos: str = "modelos/agarre.joblib"

    # ---------------- MediaPipe ----------------
    modelo_mediapipe: str = "modelos/hand_landmarker.task"
    # El modo VIDEO usa los mismos parámetros que MediaPipe sin cambios: así, en los
    # cuadros donde MediaPipe ya funciona, partimos de su misma respuesta.
    num_manos_video: int = 1
    conf_deteccion: float = 0.5
    conf_presencia: float = 0.5
    conf_seguimiento: float = 0.5
    # Los reintentos (solo en cuadros sin mano) usan umbral bajo y 2 manos
    num_manos: int = 2
    conf_reintento: float = 0.25

    # ---------------- preproceso ----------------
    luz_baja: float = 85.0             # media de L* (0-255) por debajo -> "poca luz"
    luz_alta: float = 185.0            # por encima -> sobreexpuesto
    clahe_clip: float = 2.0
    clahe_rejilla: int = 8
    nitidez_cantidad: float = 0.8      # peso de la máscara de enfoque
    lado_recorte: int = 384            # lado (px) al que se amplía el recorte
    factor_caja: float = 2.0           # cuánto se agranda la caja de la mano al recortar

    # ---------------- seguimiento ----------------
    max_hueco_flujo: int = 8           # cuadros que se pueden rellenar con flujo óptico
    max_hueco_kalman: int = 6          # cuadros sin medición que Kalman puede interpolar
    # Ruido de proceso y de medición, en fracción del tamaño de la mano
    kalman_sigma_acel: float = 0.025
    kalman_sigma_det: float = 0.030
    kalman_sigma_flujo: float = 0.070
    kalman_sigma_recorte: float = 0.030
    kalman_offline: bool = True        # True: suavizador RTS (hacia adelante y atrás)

    # ---------------- eventos ----------------
    fps: float = 30.0
    min_cuadros_agarre: int = 8        # duración mínima de un agarre
    min_separacion_eventos: int = 6

    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def desactivar(self, etapa: str) -> None:
        if etapa not in ETAPAS:
            raise ValueError(f"Etapa desconocida '{etapa}'. Opciones: {', '.join(ETAPAS)}")
        setattr(self, ETAPAS[etapa], False)

    def activar(self, etapa: str) -> None:
        if etapa not in ETAPAS:
            raise ValueError(f"Etapa desconocida '{etapa}'. Opciones: {', '.join(ETAPAS)}")
        setattr(self, ETAPAS[etapa], True)

    def guardar(self, ruta: str | Path) -> None:
        Path(ruta).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta: str | Path) -> "Config":
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        nombres = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in datos.items() if k in nombres})

    def resumen(self) -> str:
        activas = [e for e, a in ETAPAS.items() if getattr(self, a)]
        return f"etapas activas: {', '.join(activas) or 'ninguna'}; eventos: {self.clasificador_eventos}"


def raiz_proyecto() -> Path:
    return Path(__file__).resolve().parent.parent


def ruta_proyecto(ruta: str | Path) -> Path:
    """Resuelve rutas relativas respecto a la carpeta del proyecto."""
    p = Path(ruta)
    return p if p.is_absolute() else raiz_proyecto() / p
