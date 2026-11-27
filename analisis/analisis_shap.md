# Análisis SHAP

> Código: `codigo/09_shap.py reg|clf`; resultados en `codigo/resultados/shap_reg.json` y `shap_clf.json`; figuras `analisis/figuras/shap_*.png`.
> SHAP se usa **solo para interpretar** los modelos finales (se calcula sobre 4,000 muestras aleatorias de S4, test limpio); **no se usó para seleccionar variables** (eso se hizo con la ablación en validación). Como comprobación cruzada se calcula también la **importancia por permutación** (cuánto empeora el error al desordenar una variable).
> Advertencias: variables correlacionadas se reparten el crédito; SHAP explica **qué usa el modelo**, no la causa real del retraso.

## 1. Regresión (Tarea A) — CatBoost, 25 variables, objetivo directo (sin base)
Figuras: `shap_reg_beeswarm.png`, `shap_reg_barras.png`, `shap_reg_dependencia.png`.

### 1.1 Importancia global
| Variable | |SHAP| medio (s) | Aumento de MAE al desordenar (s) |
|---|---|---|
| `target_pt` (punto objetivo) | **69.5** | 48.5 |
| `dep_hour` (hora de salida) | 64.8 | **61.7** |
| `sched_time_j` (hora programada del punto objetivo) | 59.2 | 58.3 |
| `d_k` (retraso actual) | 46.1 | 31.8 |
| `dow` (día de la semana) | 43.7 | 15.7 |
| `is_sat` (sábado) | 40.1 | 18.9 |
| `tpl_dur` (duración programada de la plantilla) | 25.4 | 10.1 |
| `exp_slow_rem` (fracción lenta esperada en los tramos que faltan) | 23.0 | — |
| `route_dist_km` | — | 3.2 |

Ambas medidas coinciden en las 6 primeras variables (el orden entre ellas cambia un poco por la correlación entre hora de salida y hora del punto objetivo).

### 1.2 Importancia por grupo (% del |SHAP| total)
| Grupo | % |
|---|---|
| Base del E2 (punto, retraso actual, hora de salida, día, vuelta, vehículo…) | **58.0 %** |
| Calendario (sábado, hora programada del punto, plantilla, distancia) | **31.8 %** |
| Velocidad esperada por tramo (histórico GPS) | 8.4 % |
| GPS reciente (velocidad de los últimos minutos) | **1.7 %** |

**El GPS en vivo casi no aporta al predecir el retraso futuro; la velocidad esperada por tramo (histórica) aporta algo más (8 %), y el 90 % de la información está en el horario y el estado de la vuelta.**

### 1.3 Dirección del efecto (beeswarm)
- **`target_pt`:** los puntos más lejanos suman retraso (hasta +250 s) y los primeros lo restan.
- **`dep_hour`:** las salidas muy tempranas **restan hasta −800 s** (los buses de madrugada van adelantados); el efecto de las salidas tardías es positivo y moderado.
- **`sched_time_j`:** puntos programados más tarde en el día suman retraso (hasta +300 s).
- **`d_k`:** relación positiva y casi lineal: un retraso actual alto suma hasta +700 s a la predicción; uno negativo la baja.
- **Sábado (`is_sat`, `dow`):** ser sábado **suma entre +100 y +280 s**, el efecto de calendario más claro. Esto es coherente con el EDA (retraso medio del sábado +261 s) y con el error de 202 s del sábado en la prueba (ver `resultados_regresion.md` §6.5).
- **`tpl_dur`:** las plantillas cortas (147 min, domingos y madrugadas) restan hasta −150 s.
- **`exp_slow_rem`:** si se espera mucha parte lenta en los tramos que faltan, suma hasta +230 s; con `exp_speed_min_rem` (velocidad mínima esperada) el sentido es el mismo (velocidad mínima baja → más retraso). Es la señal GPS que más usa el modelo.
- **`gps_v5`, `v_rel_lap`, `gps_n_lap`:** contribución casi nula, de acuerdo con la ablación.

### 1.4 Casos locales (`shap_reg.json`)
| Caso | Real | Predicho | Qué explica la predicción |
|---|---|---|---|
| Acierto (error mínimo) | +40 s | +40 s | punto objetivo bajo (−60 s), hora de salida (+37 s), día (−32 s) |
| Error mediano | −1,161 s | −1,235 s | salida muy temprana: `dep_hour` −618 s, hora programada −141 s, retraso actual −140 s |
| **Peor error** | **+2,349 s** | **+1 s** | el modelo ve una vuelta normal; ninguna variable anticipa un retraso de 39 min |

El peor error es un **retraso extremo no predecible con estas variables** (probablemente una avería o un incidente): ninguna variable de horario o de estado lo anticipa. Es un límite del enfoque.

### 1.5 Conclusiones operativas (regresión)
1. El retraso de un bus se explica sobre todo por **cuándo sale y en qué punto se mide**; el operador puede planificar con la hora de salida y el sábado como factores de riesgo.
2. Conviene vigilar los **sábados** y las **salidas de la tarde** (18–19 h), donde el error es mayor.
3. El **retraso actual** es una pista útil pero secundaria: hay que combinarla con el horario.
4. Medir el GPS en vivo mejora poco la predicción; su valor es explicar y mostrar el estado de la red.

## 2. Clasificación (Tarea B) — LightGBM, 42 variables
> Código `codigo/09_shap.py clf`; resultados en `shap_clf.json`; figuras `shap_clf_atrasado_beeswarm.png`, `shap_clf_adelantado_beeswarm.png`, `shap_clf_barras_clases.png`, `shap_clf_dependencia_atrasado.png`. 4,000 muestras de S4 (test limpio). SHAP en la escala log-odds de cada clase.

### 2.1 Importancia global
| Variable | |SHAP| clase atrasado | |SHAP| clase adelantado | Caída de F1 macro al desordenar |
|---|---|---|---|
| `target_pt` (punto objetivo) | **0.569** | 0.296 | 0.049 |
| `mean3_d_target` (retraso medio de los últimos 3 buses en ese punto) | 0.464 | **0.421** | 0.017 |
| `dep_hour` (hora de salida) | 0.428 | 0.288 | **0.049** |
| `dow` (día de la semana) | 0.362 | 0.157 | 0.019 |
| `sched_time_j` (hora programada del punto objetivo) | 0.315 | 0.229 | 0.032 |
| `is_sat` (sábado) | 0.225 | 0.063 | 0.019 |
| `d_k` (retraso actual) | 0.191 | 0.271 | 0.047 |
| `last_d_target` (retraso del último bus en el punto objetivo) | 0.118 | 0.096 | 0.004 |
| `exp_speed_min_rem` (velocidad mínima esperada en tramos restantes) | 0.093 | 0.108 | 0.011 |

### 2.2 Importancia por grupo (clase atrasado, % del |SHAP|)
Base del E2 **53.8 %**, calendario 19.8 %, **bus anterior 19.5 %**, velocidad esperada 5.1 %, **GPS reciente 1.9 %**.

### 2.3 Lectura
- Las variables principales son las mismas que en regresión (punto objetivo, hora de salida, día, retraso actual), pero el clasificador **usa más la información del bus anterior** (19.5 % del SHAP; el regresor final no lo incluye porque no mejoró el MAE en validación): saber cómo llegaron los últimos buses al punto objetivo ayuda a decidir **si el retraso cruzará el umbral de 300 s**, aunque no reduzca el error medio en segundos.
- **El GPS en vivo vuelve a ser casi irrelevante** (1.9 %); la velocidad histórica esperada de los tramos que faltan (5 %) es la señal de tráfico que sí se usa.
- Para la clase **adelantado**, el retraso de los últimos buses en el punto (`mean3_d_target`) y el retraso actual pesan más que el calendario (el sábado casi no influye: 0.06).
- La permutación coincide en el orden de las primeras variables (hora de salida, punto objetivo, retraso actual, hora programada); varias variables tienen caída ≈ 0 o ligeramente negativa, es decir, **no aportan** (p. ej. `tpl_dur`, `gap_to_prev_dep_min`, `gps_*`).

### 2.4 Casos locales (clase atrasado)
| Caso | Real | P(atrasado) | Qué explica la predicción |
|---|---|---|---|
| Atraso detectado con alta confianza (k=12, h=1) | Atrasado | 0.999 | retraso actual (+1.57), atrasos recientes en el punto (+1.01), punto (+0.64), día y sábado |
| **Atraso no detectado** (k=6, h=8) | Atrasado | 0.005 | salida temprana y hora programada (−0.61 c/u), buses anteriores a tiempo (−0.52): nada anticipaba el atraso |
| **Falsa alarma** (k=1, h=12) | A tiempo | 0.98 | ser sábado (+1.65) y punto lejano (+1.17): el modelo aplica el patrón general del sábado |

Los dos errores son instructivos: el atraso no detectado es el mismo tipo de evento imprevisible que el peor error de regresión, y la falsa alarma muestra que **el modelo se apoya mucho en el sábado**, el día con menos datos de entrenamiento.

### 2.5 Conclusiones operativas (clasificación)
1. Para alertar atrasos, mirar **a qué hora salió el bus, qué punto se evalúa, el día y cómo llegaron los buses anteriores al punto**; el GPS en vivo no es necesario para el modelo.
2. Un buen indicador barato para el operador es el retraso de los últimos buses en ese punto.
3. Las alertas en sábado deben tomarse con cautela (más falsas alarmas y errores).
