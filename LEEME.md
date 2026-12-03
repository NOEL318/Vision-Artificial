# Proyecto final – Del video de celular a la demostración para robot

Sistema que recibe el video de una persona manipulando objetos y entrega, por cuadro, los 21 puntos de la mano y los cuadros en que **agarra** y **suelta** un objeto. Corre sin GPU.

## Instalación

Python 3.10, 3.11 o 3.12 (son las versiones con mejor soporte de MediaPipe en Windows).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

El modelo `modelos/hand_landmarker.task` ya viene en el .zip. Si faltara, `correr.py` lo descarga solo.

## Uso (formato obligatorio)

```bash
python correr.py --entrada <video o carpeta de imágenes> --salida <carpeta>
```

En la carpeta de salida se escriben estos archivos:

| Archivo | Contenido |
|---|---|
| `puntos.csv` | `cuadro,x0,y0,...,x20,y20`, en píxeles y en el orden de MediaPipe (vacío si no hay mano) |
| `eventos.csv` | `cuadro,evento`, con `agarrar` / `soltar` |
| `caracteristicas.csv`, `seguimiento.npz`, `config_usada.json` | apoyo para análisis (no los pide el evaluador) |

La entrada puede ser un video (`.mp4`, `.mov`, …) o una carpeta de imágenes. En una carpeta de DexYCB solo se leen los `color_*.jpg`.

Opciones extra:

- `--sin <etapa>` desactiva una etapa y se puede repetir. Las etapas son `iluminacion`, `nitidez`, `piel`, `recorte`, `flujo`, `kalman` y `flujo_objeto`.
- `--con ensamble` activa el ensamble (recorte + espejo promediados). Viene apagado porque hace el sistema ~4× más lento (4 vs 17 cuadros/s en una laptop).
- `--eventos difuso|svm|knn` elige el clasificador de eventos.
- `--config archivo.json` carga otra configuración. Por defecto se usa `modelos/config.json`.


## Técnicas del curso (cada una con interruptor para la ablación)

| Etapa | Tema | Dónde |
|---|---|---|
| Gamma adaptativa + CLAHE | 2.4 | `mano/preproceso.py` |
| Filtro bilateral + máscara de enfoque | 2.3, 2.5 | `mano/preproceso.py` |
| Piel YCrCb + Otsu + morfología | 1.5, 3.5, 4.3–4.5 | `mano/piel.py` |
| Recortar y ampliar la mano (+ espejo y promedio) | 2.6 | `mano/pipeline.py` |
| Flujo óptico Lucas-Kanade (rellenar cuadros) | 6.5 | `mano/seguimiento.py` |
| Kalman + suavizador RTS | 6.1 | `mano/seguimiento.py` |
| Corrección geométrica del sesgo por articulación (marco de la mano) | 2.6 | `mano/correccion.py` |
| Esquinas de Harris para seguir el objeto con flujo óptico | 3.1 | `mano/eventos.py` |
| Componentes conexas (8-conectividad) para las regiones de piel | 3.2 | `mano/piel.py` |
| Descriptores de forma/movimiento + flujo del objeto; lógica difusa, SVM, k-NN | 5.1, 5.5, 5.7, 6.5 | `mano/eventos.py` |

## Reproducir los resultados

subject-01 se divide en dos mitades para no hacer trampa: **desarrollo** (secuencias pares), que se usa para ajustar y entrenar, y **validación** (secuencias impares), donde se miden los números del reporte.

```bash
# 1. Correr MediaPipe y el sistema en la mitad de desarrollo
python herramientas/evaluar_dexycb.py --dexycb C:/DexYCB --parte desarrollo --max-secuencias 25 --procesos 4 --nombre desarrollo

# 2. Aprender la corrección de sesgo por articulación -> modelos/correccion.json
python herramientas/entrenar_correccion.py --dexycb C:/DexYCB --resultados resultados/desarrollo

# 3. Ajustar Kalman/RTS (rejilla, sin volver a correr MediaPipe) -> modelos/config.json
python herramientas/ajustar_kalman.py --dexycb C:/DexYCB --resultados resultados/desarrollo

# 4. Regenerar desarrollo con lo ajustado y entrenar el detector de agarre -> modelos/agarre.joblib
python herramientas/evaluar_dexycb.py --dexycb C:/DexYCB --parte desarrollo --max-secuencias 25 --procesos 4 --nombre desarrollo --forzar
python herramientas/entrenar_eventos.py --dexycb C:/DexYCB --resultados resultados/desarrollo

# 5. Números finales en la mitad de validación (no se usó para ajustar nada)
python herramientas/evaluar_dexycb.py --dexycb C:/DexYCB --parte validacion --max-secuencias 25 --procesos 4 --nombre validacion

# 6. Ablación en validación
python herramientas/ablacion.py --dexycb C:/DexYCB --parte validacion --max-secuencias 10 --procesos 4

# 7. Videos propios y video lado a lado
python herramientas/evaluar_propios.py
python herramientas/lado_a_lado.py --entrada videos_propios/rapido.mp4 --salida entregables/lado_a_lado_rapido.mp4

# 8. Figuras y tablas del reporte
python herramientas/figuras.py --dexycb C:/DexYCB --nombre validacion
python herramientas/generar_tablas.py --nombre validacion
```

Para grabar un video de prueba con la cámara de la laptop: `python herramientas/grabar_webcam.py --salida videos_propios/prueba.mp4 --segundos 10`.

Para armar el .zip de la entrega (pongan antes la presentación en `entregables/`): `python herramientas/armar_entrega.py`.

Nuestros videos propios se grabaron a 60 fps y se convirtieron a 30 fps tomando uno de cada dos cuadros; los originales no van en la entrega.

Para anotar los eventos de un video propio: `python herramientas/anotar.py --video videos_propios/buena_luz.mp4`. Las teclas son `g` agarrar, `s` soltar, `d`/`a` cuadro siguiente/anterior y `q` guardar.

## Notas

- Las métricas de `herramientas/` replican las definiciones del enunciado. La calificación usa el **evaluador oficial**; córranlo también sobre `resultados/completo/`.
- El "F1 de MediaPipe" que reportan nuestros scripts usa una aproximación del detector sencillo. El oficial viene con el evaluador.
- Solo se entrena y se ajusta con subject-01. Nunca se corrigen resultados a mano.
- `pruebas/` trae un generador de datos sintéticos y un detector falso para probar el código sin MediaPipe: `MANO_DETECTOR_FALSO=auto python correr.py --entrada pruebas/datos/video_propio.mp4 --salida /tmp/x`. Esos números no son resultados del proyecto.
