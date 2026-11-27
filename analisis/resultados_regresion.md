# Resultados de regresión (Tarea A)

> Código: `codigo/06_regresion_fase1.py` (variables y pérdida), `06b_regresion_objetivo.py` (transformación del objetivo), `07_regresion_fase2.py` (ajuste de hiperparámetros + evaluación final), `12_ablacion_regimen.py`. Registros: `codigo/resultados/regresion_fase1.log`, `regresion_fase2.log`, `regresion_final.json`.
> **Protocolo:** todo (variables, pérdida, hiperparámetros) se decide con los folds de validación **F1 (S1→S2)** y **F2 (S1+S2→S3)**, sobre el conjunto **limpio** (sin atípicos de target). La semana **S4 (prueba) se abre una sola vez**, al final, y se reporta en dos versiones: **test limpio** y **test completo** (con los atípicos |retraso| > 60 min).
> Métrica principal: MAE en segundos. Unidad: (vuelta, k, h) con k el punto actual y h el horizonte.

## 1. Baselines (MAE s en validación; F1 / F2 / media)
| Baseline | F1 | F2 | Media |
|---|---|---|---|
| Media histórica (E2): punto objetivo × franja de salida × domingo | 182.6 | 197.0 | 189.8 |
| Persistencia (retraso actual) | 209.6 | 225.2 | 217.4 |
| Historia "solo pasado" (`hist_d_j`) | 160.7 | 157.4 | 159.1 |
| 50 % persistencia + 50 % historia | 164.6 | 170.0 | 167.3 |
| Último retraso conocido en el punto destino | 220.8 | 227.2 | 224.0 |
| **Persistencia + delta histórico** (`d_k + hist_delta`) | **151.2** | **138.8** | **145.0** |

La mejor regla simple es **persistencia + delta histórico** (145 s): el retraso actual más lo que suele ocurrir entre el punto actual y el objetivo. Es un baseline mucho más exigente que los del E2 (190 y 217 s).

## 2. Selección de variables (LightGBM por defecto, MAE medio de validación)
**Selección progresiva por grupos** (se agrega el grupo que más mejora; se para si no mejora al menos 0.3 s):

| Paso | Grupos | MAE | Cambio |
|---|---|---|---|
| 0 | base_E2 (réplica del E2, 14 variables) | 123.21 | — |
| 1 | + gps | 121.93 | −1.28 |
| 2 | + exp_velocidad | 120.86 | −1.07 |
| 3 | + calendario | **119.78** | −1.08 |
| 4 | + bus_anterior (mejor candidato restante) | 119.83 | +0.05 → **se detiene** |

**Quitar un grupo desde todas las variables** (referencia: todas = 123.16):

| Grupo quitado | MAE | Cambio | Lectura |
|---|---|---|---|
| base_E2 | 131.36 | +8.21 | imprescindible |
| bus_anterior | 123.81 | +0.65 | ayuda algo, pero queda redundante en el conjunto final |
| calendario | 123.77 | +0.61 | ayuda |
| gps | 123.46 | +0.31 | ayuda poco |
| exp_velocidad | 122.35 | −0.80 | estorba al agregar todo |
| lap_hist | 121.39 | −1.77 | **empeora el modelo** (ruido) |
| hist_pasado | 120.68 | −2.48 | **empeora el modelo** |

- **Conjunto de 4 grupos (34 variables): 119.78 frente a 123.16 con todas.** Más variables no es mejor: `lap_hist` y `hist_pasado` degradan la validación.
- **¿Por qué `hist_pasado` no ayuda?** *(hipótesis, no verificada con un experimento aparte)* Es la historia acumulada de días anteriores; en el fold F1 (entrenamiento solo S1) los primeros días tienen poca historia y la variable es NaN en ~15 % de las muestras; el modelo aprende con una variable que cambia de calidad entre entrenamiento y validación.
- **¿Por qué el bus anterior no ayuda a LightGBM, si la correlación entre buses consecutivos es 0.78–0.87?** *(hipótesis, no verificada)* Esa correlación se debe sobre todo a que ambos comparten hora y día; `dep_hour`, `target_pt` y `dow` ya capturan ese patrón. Lo que añadiría sería el estado puntual de la red, pero el bus anterior está solo ~5 min por delante y todavía no pasó por los puntos lejanos.
- **Vehículo:** con `vid` 119.78, sin él 120.34 → se conserva (+0.56 s).
- **Poda por variable** (importancia por permutación en F2): se eliminan 9 variables con efecto < 0.15 s (`seg_dev`, `v_rel_last_seg`, `exp_speed_next`, `gps_n5`, `gps_slow5`, `gps_stop5`, `gps_stale`, `gps_v15`, `gps_slow15`): 34 → **25 variables, MAE 119.19**.
- **Variables más importantes (permutación, aumento de MAE al desordenar):** hora de salida **87.6 s**, punto objetivo **59.1 s**, sábado **33.2 s**, retraso actual `d_k` **31.8 s**, hora programada del punto objetivo 27.7 s, día de la semana 16.8 s. Las variables GPS aportan muy poco individualmente (`gps_v5` 0.19 s, `v_rel_lap` 0.48 s) pero el grupo mejora ~1.3 s.

**Variables finales (25):** `k, h, target_pt, d_k, d_prev, d_mean, d_std, sched_gap_min, dep_hour, dow, sunday, lap, vid, gps_v5, v_rel_lap, gps_n_lap, exp_speed_rem, exp_slow_rem, exp_speed_min_rem, is_sat, sched_elapsed_min, sched_time_j, tpl_dur, route_dist_km, gap_to_prev_dep_min`.

## 3. Función de pérdida (LightGBM, 25 variables)
| Pérdida | MAE medio | F1 | F2 |
|---|---|---|---|
| L2 (MSE) | 119.19 | 116.9 | 121.5 |
| **L1 (MAE)** | **117.97** | 115.4 | 120.5 |
| Huber α=150 | 118.61 | 116.9 | 120.3 |
| Huber α=60 | 120.86 | 117.4 | 124.4 |
| Fair | 121.87 | 119.9 | 123.8 |

Optimizar directamente el MAE (L1) es lo mejor (−1.2 s frente a L2), coherente con que la métrica es el MAE y con la cola pesada del retraso.

## 4. Familias de modelos con parámetros por defecto (25 variables, F2)
| Modelo | MAE F2 | Entrenamiento (316 mil filas) | Inferencia |
|---|---|---|---|
| **LightGBM (L1)** | **120.5** | **5.7 s** | 5.4 µs/muestra |
| XGBoost | 123.4 | 13.9 s | 5.3 µs |
| Random Forest | 124.2 | 62.9 s | 3.9 µs |
| Extra Trees | 124.2 | 37.3 s | 4.2 µs |
| HistGB | 124.6 | 12.0 s | 7.9 µs |
| CatBoost | 125.5 | 38.5 s | 0.5 µs |
| MLP | 144.9 | 715 s | 3.1 µs |
| Ridge | 180.0 | 1.6 s | 1.4 µs |

- LightGBM es el más rápido y el mejor desde el inicio. El **MLP es 6 veces peor y 125 veces más lento**; para el ajuste se reduce a 15 épocas y una submuestra del 20 % (queda con pocas configuraciones, se declara).
- **Tiempo de inferencia:** de 0.5 a 8 microsegundos por muestra: despreciable para el negocio (un bus pasa por un punto cada pocos minutos).

## 5. Fase 1b: transformación del objetivo
Se probó predecir el **residuo** `y − base` (con la base conocida en el instante de la predicción) en lugar de `y` directamente (LightGBM, L1, 25 variables):

| Objetivo | MAE F1 | MAE F2 | Media |
|---|---|---|---|
| **`y` directo** | **115.4** | **120.5** | **117.97** |
| `y − (d_k + hist_delta)` (persistencia + delta histórico) | 131.1 | 129.6 | 130.38 |
| `y − hist_d_j` (historia del punto) | 141.1 | 139.3 | 140.18 |
| `y − OLS por horizonte(d_k, hist_d_j)` | 123.3 | 128.3 | 125.82 |

**Ninguna base mejora; predecir `y` directo es lo mejor** (las bases empeoran entre 8 y 22 s). Probable causa: las bases usan la historia solo-pasado, que es NaN o ruidosa en los primeros días y trasladan ese ruido al objetivo. Decisión: el ajuste de hiperparámetros usa el objetivo directo.

## 6. Ajuste de hiperparámetros y evaluación final (S4, una sola vez)
### 6.1 Ajuste (Optuna TPE, presupuesto de 9 min por modelo, objetivo = MAE medio de F1 y F2)
| Modelo | MAE validación | Configuraciones probadas | Entrenamiento usado en el ajuste | Parámetros elegidos |
|---|---|---|---|---|
| LightGBM | **117.34** | 33 | 100 % | objetivo L1, lr 0.036, 283 árboles, 113 hojas, min_child 80, subsample 0.57, colsample 0.99 |
| XGBoost | 117.93 | 23 | 100 % | L1 (`absoluteerror`), lr 0.062, 406 árboles, profundidad 9, min_child_weight 78 |
| HistGB | 118.51 | 11 | 100 % | L1, lr 0.038, 655 iteraciones, 94 hojas, min_samples_leaf 163 |
| Extra Trees | 124.01 | 37 | 50 % de las vueltas | 199 árboles, profundidad 20, hoja 5, max_features 0.54 |
| Random Forest | 125.70 | 11 | 50 % | 171 árboles, profundidad 18, hoja 54, max_features 0.30 |
| CatBoost | 121.77 | 14 | 60 % | pérdida MAE, lr 0.058, 858 iteraciones, profundidad 7, l2 2.95 |
| MLP | 161.94 | 12 | 20 % | (256, 128, 64), alpha 1e-4, lr 4e-4, lote 1024, 15 épocas |
| Ridge | 177.56 | 60 | 100 % | alpha 3153 |

*Limitación declarada:* el plan era 50 configuraciones por modelo; con el tope de 9 min se lograron entre 11 y 60 (los modelos lentos quedaron con pocas). RF, Extra Trees, CatBoost y MLP se ajustaron con una submuestra de vueltas para poder probar más configuraciones; el entrenamiento final usó todos los datos. **Todos los modelos de árboles eligieron pérdida L1**, coherente con la métrica.

### 6.2 Resultado en la semana de prueba S4 (entrenamiento S1–S3, 476,055 muestras)
**Test limpio** (148,077 muestras, sin atípicos de target):

| Modelo | MAE (s) | RMSE (s) | R² | MedAE (s) | Sesgo (s) | ≤ 60 s | ≤ 120 s | IC 95 % MAE (bootstrap de días) | Entren. (s) | Inferencia (µs) |
|---|---|---|---|---|---|---|---|---|---|---|
| **CatBoost** | **109.8** | 167.8 | 0.80 | 73.7 | +9.8 | 42.7 % | 68.9 % | [90.5, 144.1] | 76 | 0.4 |
| LightGBM | 110.5 | 170.5 | 0.79 | 73.4 | +11.1 | 42.6 % | 69.1 % | [90.1, 145.4] | 8.7 | 8.1 |
| HistGB | 111.1 | 171.5 | 0.79 | 73.7 | +13.9 | 42.6 % | 69.0 % | [90.8, 145.5] | 51 | 14.3 |
| XGBoost | 113.6 | 173.8 | 0.78 | 75.3 | +25.6 | 41.9 % | 67.9 % | [93.3, 148.0] | 25 | 5.1 |
| Random Forest | 114.5 | 174.5 | 0.78 | 77.3 | +20.3 | 41.1 % | 67.3 % | [93.8, 152.1] | 65 | 3.6 |
| Extra Trees | 114.8 | 174.7 | 0.78 | 76.6 | +24.5 | 41.4 % | 67.1 % | [94.1, 151.3] | 59 | 6.1 |
| MLP | 128.0 | 188.8 | 0.74 | 89.5 | +23.3 | 35.8 % | 61.8 % | [105.6, 166.8] | 355 | 4.8 |
| *Persistencia + delta histórico* | 132.0 | 191.4 | 0.73 | 92.2 | +8.8 | 35.9 % | 60.0 % | [117.9, 158.7] | — | — |
| Ridge | 164.6 | 230.1 | 0.62 | 122.1 | +12.8 | 26.3 % | 49.3 % | [142.0, 209.8] | 2.4 | 1.3 |
| *Media histórica (E2)* | 191.1 | 282.2 | 0.42 | 121.8 | +18.6 | 26.9 % | 49.5 % | [151.0, 271.0] | — | — |
| *Persistencia* | 201.3 | 306.3 | 0.32 | 127.0 | −93.6 | 26.8 % | 48.2 % | [160.8, 281.6] | — | — |
| *Último retraso conocido en destino* | 210.9 | 313.0 | 0.29 | 134.0 | −78.8 | 25.5 % | 46.2 % | [187.8, 249.8] | — | — |

**Test completo** (148,114 muestras, incluye los 37 targets con |retraso| > 60 min): el orden es idéntico y el MAE sube solo 1.4 s (CatBoost 111.2, LightGBM 111.9, HistGB 112.5; persistencia + delta 133.4; media histórica 192.5; persistencia 202.6). El RMSE sube más (CatBoost 167.8 → 191.4) porque los atípicos pesan al cuadrado. **Quitar los atípicos del test favorece poco al MAE pero sí al RMSE y al R²** (0.80 → 0.75).

### 6.3 Lectura estadística (bootstrap por días + corrección de Holm)
El IC 95 % de cada MAE es ancho porque el bootstrap remuestrea **6 días** y el sábado es mucho peor que el resto (ver 6.5). Para comparar modelos se usa la diferencia pareada por días frente al mejor (CatBoost):

| Modelo | Diferencia de MAE (s) | IC 95 % | p ajustado (Holm) |
|---|---|---|---|
| LightGBM | +0.7 | [−0.5, +1.8] | 0.28 (no significativa) |
| HistGB | +1.3 | [−0.2, +2.5] | 0.17 (no significativa) |
| XGBoost | +3.8 | [+1.6, +5.8] | 0.002 |
| Random Forest | +4.7 | [+3.0, +8.0] | 0.002 |
| Extra Trees | +5.1 | [+3.2, +7.6] | 0.002 |
| MLP | +18.3 | [+15.1, +23.2] | 0.002 |
| Persistencia + delta histórico | +22.2 | [+14.2, +27.5] | 0.002 |
| Ridge | +54.9 | [+47.4, +66.0] | 0.002 |
| Media histórica (E2) | +81.7 | [+56.2, +128.7] | 0.002 |
| Persistencia | +91.9 | [+69.7, +137.8] | 0.002 |

- **CatBoost, LightGBM e HistGB empatan estadísticamente** (diferencias < 1.5 s, no significativas). LightGBM es 9 veces más rápido de entrenar (9 s frente a 76 s). El resto de modelos de árboles sí es peor de forma significativa, y los modelos lineales y las reglas simples mucho peor.
- *Con solo 6 días de prueba el p mínimo alcanzable por bootstrap es ≈ 0.0002; las diferencias grandes son robustas, las menores de 2 s no se pueden distinguir.*

> **Limitación de la elección del modelo:** en validación el mejor fue LightGBM (117.3 s), luego XGBoost (117.9) y CatBoost (121.8). Se presenta CatBoost como «mejor» por tener el menor MAE en S4. Como los tres empatan estadísticamente, la elección hecha con S4 puede sobreestimar su ventaja en ≲ 1 s; no cambia la conclusión.

### 6.4 Comparación con el Entregable 2
| | E2 (LightGBM) | Este trabajo (CatBoost / LightGBM) |
|---|---|---|
| MAE test limpio | 111.2 s | **109.8 / 110.5 s** |
| R² | 0.805 | 0.80 / 0.79 |
| Persistencia | 201.3 s | 201.3 s |
| Media histórica | 191.1 s | 191.1 s |
| Mejor regla simple | — | persistencia + delta histórico, 132.0 s |

La mejora sobre el E2 es **pequeña (≈ 1–1.5 s, ≈ 1 %)**. Los baselines coinciden exactamente (mismo test), así que la comparación es directa. Lo que sí cambia es la **validez**: partición con validación en dos folds, selección de variables sin tocar la prueba, test limpio y completo, intervalos calibrados, y un baseline mucho más exigente (132 s) que muestra que los modelos ahora ganan **17 %** a la mejor regla simple, no 45 % como parecía frente a la persistencia.

### 6.5 Dónde falla (CatBoost, test limpio)
- **Horizonte:** MAE de 63 s (h=1) a 163 s (h=17); crece casi linealmente.
- **Punto objetivo:** de 24 s (punto 1) a 151 s (punto 17).
- **Día de la semana:** lunes 99, martes 97, miércoles 88, jueves 86, viernes 103 y **sábado 202 s (el doble)**. La semana de prueba tiene un solo sábado (1-feb) y el modelo solo vio 3 sábados en entrenamiento (11, 18 y 25 de enero), con retrasos mayores y más variables (el sábado tiene el retraso medio más alto, +261 s). **Es el hallazgo más importante de la prueba** y explica el ancho de los IC por días.
- **Franja de salida:** entre 93 y 112 s para salidas de 4 a 15 h, 124 s para 16–17 h, **146 s para 18–19 h** y 122 s para las de 20 h (pocas vueltas).
- **Vehículo:** de 81 a 149 s (mediana 108): hay diferencias moderadas entre buses.
- **Número de vuelta:** crece de 104 s (vuelta 1) a 154 s (vuelta 6); las últimas vueltas del día son más difíciles.

### 6.6 Intervalos de predicción (cuantiles 5 % y 95 %, nominal 90 %)
| Método | Cobertura real en S4 | Ancho medio |
|---|---|---|
| Cuantiles crudos (LightGBM, S1–S3) | **83.0 %** (insuficiente) | 381 s |
| **CQR**: cuantiles entrenados con S1–S2, calibrados con S3, aplicados a S4 | **91.1 %** | 487 s (± 4 min) |

- La calibración por conformalización lleva la cobertura de 83 % a **91.1 %** (nominal 90 %), a costa de intervalos un 28 % más anchos.
- Por horizonte: 96.4 % (h=1), 91.7 % (h=4), 89.1 % (h=8), 88.2 % (h=12), 88.5 % (h=17): **ligeramente por debajo del nominal en los horizontes largos**. Por punto objetivo: 99 % en el punto 2 y 88–89 % en los puntos 14 y 17.
- Un intervalo de ±4 min en promedio es honesto sobre la incertidumbre y es lo que se muestra en el simulador.

### 6.7 Tiempos de entrenamiento y de inferencia
- Entrenamiento con 476 mil filas: LightGBM 8.7 s, XGBoost 24.5 s, HistGB 51 s, Extra Trees 59 s, Random Forest 65 s, CatBoost 76 s, MLP 355 s, Ridge 2.4 s.
- **Inferencia: 0.4 a 14 µs por muestra** (para predecir los 17 puntos futuros de un bus: menos de 0.3 ms). Es despreciable frente a la frecuencia con la que un bus pasa por un punto de control.
- Costo del ajuste de hiperparámetros: 9 min por modelo × 8 modelos ≈ 75 min en un Ryzen 7 5800H de 16 hilos.

## 7. Ablación con regímenes de congestión (OE5)
> Código `codigo/12_ablacion_regimen.py`. CatBoost (objetivo directo) para A y LightGBM para B; MAE de validación = media de F1 y F2. **S4 se muestra solo como referencia posterior y no se usó para decidir.**

| Escenario | Variables | MAE val. (s) | F1 | F2 | MAE S4 (informativo) |
|---|---|---|---|---|---|
| 1 Solo horario y estado de la vuelta | 20 | 120.18 | 117.5 | 122.9 | 108.3 |
| 2 + GPS reciente | 30 | 119.87 | 116.7 | 123.0 | 108.2 |
| 3 + GPS + regímenes | 36 | 118.60 | 115.2 | 122.0 | 108.0 |
| 4 + bus anterior | 28 | 118.43 | 115.0 | 121.9 | 106.7 |
| 5 Variables finales (25) | 25 | 118.78 | 116.4 | 121.2 | 109.8 |
| 6 Finales + regímenes | 31 | 118.53 | 115.7 | 121.4 | 109.4 |
| 7 Todas las variables | 56 | 122.85 | 124.8 | 120.9 | 111.4 |
| 8 Todas + regímenes | 62 | 122.20 | 124.1 | 120.3 | 110.3 |

- Pasar de solo horario a horario + GPS + velocidad esperada baja el MAE de validación ~1.4 s (**≈ 1 %**). Agregar los **regímenes** a las variables finales lo baja 0.25 s: **mejora marginal, dentro del ruido**.
- El escenario 4 (28 variables, con bus anterior) tiene un MAE de validación algo menor (118.43 frente a 118.78) y un MAE en S4 menor (106.7). La diferencia no es distinguible del ruido y la selección de variables se fijó antes de esta ablación; **se reporta como hallazgo posterior y queda como trabajo futuro**, sin cambiar el modelo final para no decidir con S4.
- Usar todas las variables (56) empeora (122.85): más columnas con poca información agregan ruido.

## 8. Lectura
- Con la misma partición y un modelo por defecto, **réplica del E2 = 123 s en validación**; las variables nuevas y la pérdida L1 llevan a **118 s** (−4 %). La mejora por información nueva es modesta: el retraso futuro depende sobre todo de **cuándo** sale el bus y **qué punto** se predice, y de la información del bus (`d_k`).
- El **GPS y los regímenes** aportan señal pequeña al predecir el retraso en puntos futuros; su principal valor está en explicar y en la interpretabilidad.
