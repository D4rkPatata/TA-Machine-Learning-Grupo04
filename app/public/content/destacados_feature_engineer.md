# Destacados de feature engineering

> Catálogo de variables y de la tabla de muestras. Código: `codigo/features.py` (función `build`), `codigo/04_construir_features.py`. Salida: `codigo/datos/samples.parquet`. Chequeos: `codigo/05_split_y_chequeos.py`, resultado en `codigo/resultados/chequeos_antifuga.json`.

## 1. La tabla de muestras
- **Unidad:** (vuelta i, punto actual k, horizonte h); se predice el retraso en el punto j = k + h con la información disponible en el instante `t_now` = hora real de paso de la vuelta por k.
- **Requisitos:** el punto k debe estar observado y sin atípicos; el punto j debe tener un retraso observado (sin contar los 120 pasos con hora errónea).
- **Tamaño:** **624,298 muestras** (S1 157,865; S2 158,763; S3 159,556; S4 148,114), 166 de ellas con target atípico (|retraso| > 60 min). Un enfoque básico (que elimina los atípicos y no corrige el horario desordenado) tendría 624,132.
- **Etiquetas:** `y` = retraso real en el punto objetivo (s); `y_outlier` marca el target atípico, que se usa solo para el **test completo**.

## 2. Regla anti-fuga
Una variable de la muestra (i, k, h) solo puede usar: (a) el horario programado, (b) los pasos ya observados de la propia vuelta (puntos ≤ k), (c) los pasos de **otros buses** ocurridos **antes** de `t_now`, (d) los pings GPS del propio bus con hora ≤ `t_now`, y (e) la historia de **días anteriores** (acumulados "solo pasado", que excluyen el día de la muestra).
**Verificación automática** (`05_split_y_chequeos.py`): se oculta todo lo posterior a (día D, hora T) —pasos, pings y vueltas— y se reconstruyen las variables; deben ser idénticas. Se probó con 3 días × 3 horas de corte (9, 13 y 17 h) y 213 mil–544 mil filas comparadas por corte: **cero diferencias**. Además la correlación de rango más alta con el objetivo es 0.70 (`hist_d_j`), sin señales de fuga.
*Alcance del chequeo:* detecta cualquier variable que dependa de datos posteriores al corte; no puede detectar una fuga que solo use datos entre `t_now` y el corte.

## 3. Variables por grupo (56 en total)
| Grupo | Variables | Definición |
|---|---|---|
| **base** (variables de partida) | `k`, `h`, `target_pt`, `d_k`, `d_prev`, `d_mean`, `d_std`, `seg_dev`, `sched_gap_min`, `dep_hour`, `dow`, `sunday`, `lap`, `vid` | Las 14 variables más básicas. `d_prev` = retraso en el último punto observado antes de k; `seg_dev` = `d_k − d_prev`; `d_mean`, `d_std` = media y desviación de lo observado hasta k |
| **calendario** | `is_sat`, `sched_elapsed_min`, `sched_time_j`, `tpl_dur`, `route_dist_km`, `gap_to_prev_dep_min` | Sábado, minutos programados ya recorridos, hora programada del punto objetivo, duración programada de la plantilla (147, 161, 168, 170 min), distancia a recorrer hasta j (km) y separación con la salida anterior |
| **lap_hist** | `d_first`, `d_max`, `d_min`, `n_obs`, `n_missing_before`, `gap_prev`, `trend_per_cp`, `d_k_missing_prev` | Retraso al primer punto observado, extremos, cuántos pasos observados/faltantes hay hasta k, cuántos puntos atrás está el último observado, pendiente del retraso por punto y un **indicador de faltante** (en vez de rellenar con 0) |
| **hist_pasado** | `hist_d_j`, `hist_d_k`, `hist_std_j`, `hist_delta`, `dk_minus_histk`, `hist_n_j` | Retraso medio histórico del punto j y del punto k por celda (punto × franja de 2 h de salida × tipo de día lab/sáb/dom), **solo con días anteriores**, con mínimo 20 observaciones. `hist_delta` = `hist_d_j − hist_d_k`; `dk_minus_histk` = cuánto se aparta el bus de lo habitual |
| **bus_anterior** (nuevo) | `lead_d_k`, `lead_gap_k`, `lead2_d_k`, `mean5_d_k`, `last_d_target`, `age_target`, `mean3_d_target`, `n_last_target` | Retraso del bus (de cualquier vehículo) que pasó inmediatamente antes por el punto k, separación en segundos, retraso del segundo anterior y media de los 5 últimos; **último retraso conocido en el punto objetivo j** (de un bus que ya pasó por j antes de `t_now`), cuán antigua es esa observación y media de los 3 últimos |
| **gps** (nuevo) | `gps_n5`, `gps_v5`, `gps_slow5`, `gps_stop5`, `gps_v15`, `gps_slow15`, `gps_stale`, `v_rel_last_seg`, `v_rel_lap`, `gps_n_lap` | Velocidad media, fracción < 10 km/h y fracción < 3 km/h en los últimos 5 min; velocidad media y fracción lenta en 15 min; segundos desde el último ping; velocidad relativa al tramo (velocidad / mediana del tramo en S1) en el último tramo y en toda la vuelta hasta ahora; número de pings de la vuelta |
| **exp_velocidad** (nuevo) | `exp_speed_rem`, `exp_slow_rem`, `exp_speed_min_rem`, `exp_speed_next` | Velocidad esperada (media y mínima) y fracción lenta esperada en los tramos que faltan hasta j, por tramo × hora programada × tipo de día, **solo con días anteriores**, mínimo 100 pings |

## 4. Decisiones y motivos
- **Faltantes en las variables:** se dejan como NaN. Los árboles los manejan de forma nativa; para Ridge, regresión logística y MLP se imputa con la mediana de train **dentro del pipeline** y se agregan los indicadores de faltante (`n_missing_before`, `d_k_missing_prev`).
- **Historia "solo pasado" en vez de "leave-one-day-out" sobre todo el conjunto:** con acumulados exclusivos por día la variable se calcula igual en train, validación y prueba, y refleja lo que sabría el sistema en producción. Costo: los primeros días (6–10 de enero) no tienen historia suficiente y quedan en NaN (≈ 15 % de las muestras).
- **Bus anterior:** se justifica con el EDA (correlación 0.78–0.87 entre buses consecutivos en los puntos 8–16) y con la literatura (variable más importante en un estudio con CNN-LSTM; ver `papers_citados.md`). En operación real el sistema de seguimiento conoce estos pasos.
- **Vehículo:** explica menos del 1 % del retraso. Se incluye como categórica en el escenario completo y se evalúa su aporte en la ablación; los modelos lineales lo reciben en one-hot.
- **Velocidad relativa al tramo:** usa la mediana por tramo calculada **solo con S1** (train en todos los folds), para no filtrar información de validación ni prueba.
- **No se usó** la hora real de ninguna muestra futura, ni la duración total de la vuelta, ni el `lap` de Monitoring (se une por tiempo).

## 5. Resultado de la selección y de los regímenes
- **Regresión (25 variables):** base + calendario (sábado, hora programada del punto objetivo, plantilla, distancia) + velocidad esperada de los tramos restantes + `gps_v5`, `v_rel_lap`, `gps_n_lap`. Se descartan `lap_hist`, `hist_pasado` y `bus_anterior` (no mejoran el MAE de validación). Detalle: `resultados_regresion.md` §2.
- **Clasificación (42 variables):** igual pero conserva `bus_anterior` (mejora el F1 y la calibración) y descarta `lap_hist` y `hist_pasado`. Detalle: `resultados_clasificacion.md` §1.
- **Regímenes de congestión (6 variables, `11_features_regimen.py`):** mejora marginal, dentro del ruido (MAE −0.25 s; F1 +0.0015). Ver ablación en ambos documentos.
- Honestidad: con solo ≈ 1 % de mejora de MAE por las variables nuevas, el aporte principal de esta fase es la **validez** (variables sin fuga, verificadas con recortes por día y hora), más que la precisión.
