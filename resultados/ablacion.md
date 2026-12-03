| Variante | Técnica quitada | Detección (%) | PCK@10 (%) | Temblor (px/c²) | F1 agarre (%) |
|---|---|---|---|---|---|
| mediapipe_sin_cambios | (punto de partida) | 87.7 | 59.6 | 3.07 | 2.9 |
| completo | — | 99.2 | 64.5 | 1.18 | 79.2 |
| sin_iluminacion | Corrección de iluminación: gamma adaptativa + CLAHE (2.4) | 98.9 | 64.3 | 1.30 | 80.8 |
| sin_nitidez | Filtro bilateral + máscara de enfoque (2.3, 2.5) | 97.7 | 64.8 | 1.02 | 73.9 |
| sin_piel | Segmentación de piel YCrCb + Otsu + morfología (1.5, 3.5, 4.3) | 98.8 | 64.7 | 1.05 | 78.0 |
| sin_recorte | Recortar y ampliar la región de la mano (2.6) | 98.1 | 64.7 | 1.03 | 76.2 |
| con_ensamble | (se AGREGA) promedio con recorte y espejo (2.6), ~4x más lento | 98.9 | 64.2 | 1.17 | 75.5 |
| sin_flujo | Flujo óptico Lucas-Kanade para rellenar cuadros (6.5) | 94.7 | 64.3 | 1.27 | 74.7 |
| sin_kalman | Kalman + suavizador RTS (6.1) | 98.8 | 64.3 | 4.88 | 68.4 |
| sin_correccion | Corrección geométrica del sesgo por articulación (2.6) | 99.2 | 61.1 | 1.14 | 75.2 |
| ninguna_etapa | Todas las etapas apagadas (comprobación: debe igualar a MediaPipe) | 87.7 | 59.6 | 3.07 | 72.7 |