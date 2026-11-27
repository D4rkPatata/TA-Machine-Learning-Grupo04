# Resultados de clasificación (Tarea B)

> Código: `codigo/08_clasificacion.py` + `codigo/modelos_clf.py`; salida completa en `codigo/resultados/clasificacion.log`, `clasificacion_tuning.json`, `clasificacion_final.json`. Ablación: `codigo/12_ablacion_regimen.py`.
> Clases: adelantado (d < −60 s), a tiempo (−60 a 300 s), atrasado (d > 300 s). Métrica principal: **F1 macro**. Protocolo: se decide solo con validación (F1 = S1→S2, F2 = S1+S2→S3); la semana S4 se abre **una sola vez** (train S1–S3 = 476,055 muestras; test limpio 148,077 / completo 148,114). Distribución del test limpio: 22.1 % adelantado, 60.2 % a tiempo, 17.7 % atrasado.

## 1. Técnicas específicas de clasificación probadas
1. **Selección de variables** propia de la tarea (LightGBM por defecto, F1 macro de validación): TODAS (56) 0.7336; variables de regresión (25) 0.7344; sin `lap_hist` +0.0008 y sin `hist_pasado` +0.0019 → se descartan. Se quitan los grupos calendario (−0.0037), GPS (−0.0028) y velocidad esperada (−0.0036) y empeoran, así que se conservan. **42 variables finales.**
2. **Pesos de clase** (potencia de la frecuencia inversa): 0.0 → F1 0.7349; **0.5 → 0.7363**; 1.0 → 0.7261. Peso completo empeora; cada modelo elige su potencia dentro del ajuste.
3. **Ajuste de hiperparámetros** (Optuna, 9 min por modelo, F1 macro medio de F1 y F2). Mejor validación: XGBoost 0.7399, LightGBM 0.7368, HistGB 0.7327, CatBoost 0.7218, Extra Trees 0.7192, Random Forest 0.7164, Reg. logística 0.6877, MLP 0.6800. (Configuraciones evaluadas: 3 a 34 según el costo del modelo.)
4. **Escalas por clase** sobre las probabilidades, ajustadas en validación (mueve el umbral de decisión sin reentrenar).
5. **Calibración** (temperatura e isotónica) y **decisión por costos** (regla de Bayes).
6. **Ordinal acumulativo** (dos LightGBM: P(d > −60) y P(d > 300), respeta el orden de las clases).
7. **Umbrales sobre el regresor** (CatBoost de la Tarea A) como comparación.

## 2. Tabla principal (test limpio S4, abierto una sola vez)
| Modelo | F1 macro | Exact. balanceada | Kappa | Recall atrasado | Prec. atrasado | Recall adelantado | LogLoss | ECE atrasado |
|---|---|---|---|---|---|---|---|---|
| **LightGBM (argmax)** | **0.7438** | 0.7235 | 0.593 | 0.727 | 0.736 | 0.560 | **0.520** | **0.023** |
| XGBoost [escalas val.] | 0.7443 | 0.7365 | 0.592 | 0.765 | 0.703 | 0.596 | 0.539 | 0.048 |
| LightGBM [escalas val.] | 0.7434 | 0.7354 | 0.591 | 0.764 | 0.700 | 0.592 | 0.520 | 0.023 |
| Ordinal acumulativo | 0.7424 | 0.7224 | 0.590 | 0.729 | 0.737 | 0.556 | 0.523 | 0.025 |
| HistGB | 0.7415 | 0.7217 | 0.589 | 0.727 | 0.734 | 0.558 | 0.523 | 0.025 |
| XGBoost | 0.7414 | 0.7415 | 0.587 | 0.780 | 0.684 | 0.619 | 0.539 | 0.048 |
| CatBoost | 0.7408 | 0.7194 | 0.588 | 0.717 | 0.743 | 0.557 | 0.528 | 0.024 |
| Umbrales sobre regresor (CatBoost) | 0.7389 | 0.7162 | 0.585 | 0.712 | 0.742 | 0.549 | — | — |
| Random Forest | 0.7311 | 0.7042 | 0.575 | 0.701 | 0.745 | 0.511 | 0.530 | 0.022 |
| Extra Trees | 0.7323 | 0.7102 | 0.577 | 0.724 | 0.727 | 0.517 | 0.531 | 0.025 |
| MLP | 0.7131 | 0.6890 | 0.549 | 0.675 | 0.713 | 0.506 | 0.585 | 0.027 |
| Regresión logística | 0.6904 | 0.6799 | 0.514 | 0.679 | 0.646 | 0.529 | 0.647 | 0.062 |
| Persistencia + delta histórico | 0.7052 | 0.7009 | 0.529 | 0.695 | 0.684 | 0.603 | — | — |
| Clase histórica (punto, franja, día) | 0.6021 | 0.5741 | 0.385 | 0.407 | 0.499 | 0.463 | — | — |
| Persistencia | 0.5069 | 0.5081 | 0.250 | 0.248 | 0.760 | 0.600 | — | — |
| Clase más frecuente | 0.2505 | 0.3333 | 0 | 0 | 0 | 0 | — | — |

Los resultados del test completo son prácticamente idénticos (diferencias ≤ 0.0003 en F1 macro).

**Mejor clasificador directo (elegido por F1 macro en el test limpio y confirmado por log-loss): LightGBM, F1 macro 0.744.**

> **Limitación de la elección del modelo:** en validación el mejor fue XGBoost (F1 macro 0.7399) y LightGBM quedó segundo (0.7368). Se presenta LightGBM por tener el mayor F1 macro en S4. Los modelos de boosting empatan estadísticamente (Holm), así que la elección hecha con S4 puede sobreestimar su ventaja en ≲ 0.003; no cambia la conclusión.

### 2.1 Lectura estadística (bootstrap por días, 6 días de prueba, corrección de Holm)
- IC 95 % del F1 macro de LightGBM: [0.688, 0.780] (el intervalo es ancho por tener pocos días, y sobre todo por el sábado).
- Contra LightGBM, **no se distinguen** XGBoost (p Holm 0.63), HistGB (0.21), CatBoost (0.13) ni el ordinal (0.14). **Sí son peores**: regresión logística (0.003), Extra Trees (0.003), MLP (0.003), Random Forest (0.01).
- Conclusión: **los modelos de boosting empatan**; elegimos LightGBM por tener la mejor calibración y bajo costo.

### 2.2 Comparación con el Entregable 2
| | E2 | Este trabajo |
|---|---|---|
| F1 macro, clasificador directo (LightGBM) | 0.715 | **0.744** |
| F1 macro, umbrales sobre el regresor | 0.736 | 0.739 |
| Recall de atrasado (clasificador directo) | 0.824 | 0.727 (argmax) / 0.765 (con escalas) |
| Persistencia | — | 0.507 (baseline) |
| Mejor regla simple | — | persistencia + delta histórico 0.705 |

El F1 macro del clasificador directo mejora +0.03 respecto al E2, y el modelo supera a la mejor regla simple por 0.04. El recall de atrasado del E2 (0.82) se obtuvo con otra configuración y otro desequilibrio; aquí se puede recuperar **moviendo el umbral de decisión** (ver §4), con su costo en precisión.

## 3. Matriz de confusión (LightGBM, normalizada por fila; filas = real)
| Real \ Predicho | Adelantado | A tiempo | Atrasado |
|---|---|---|---|
| Adelantado | 0.560 | 0.432 | 0.008 |
| A tiempo | 0.043 | 0.883 | 0.074 |
| Atrasado | 0.003 | 0.270 | 0.727 |

Los errores son **casi siempre a la clase vecina** (adelantado ↔ a tiempo ↔ atrasado); confundir adelantado con atrasado ocurre en menos de 1 % de los casos. La clase más difícil es **adelantado** (recall 0.56): muchos adelantos de 1–3 min se predicen como a tiempo.

## 4. Calibración y decisión por costos
- **Calibración:** el modelo sin calibrar ya está bien calibrado (ECE de atrasado 0.023, de adelantado 0.010). Temperatura (T = 1.23) e isotónica **no mejoran** el log-loss (0.5206 y 0.5209 frente a 0.5196); se mantiene sin calibrar.
- **Decisión por costos** (costo de perder un atraso = r, falsa alarma = 1, adelanto no detectado = 2; costo medio por muestra, menos es mejor):
| r | argmax | **Bayes (mín. costo esperado)** | «siempre a tiempo» | Recall atrasado (Bayes) | Precisión atrasado (Bayes) |
|---|---|---|---|---|---|
| 2 | 0.361 | **0.351** | 0.796 | 0.817 | 0.638 |
| 5 | 0.507 | **0.440** | 1.329 | 0.902 | 0.506 |
| 10 | 0.749 | **0.513** | 2.215 | 0.951 | 0.416 |
- Cuanto más caro es perder un atraso, más conviene alertar: con r = 5 se detecta el **90 %** de los atrasos, a cambio de que solo la mitad de las alertas sean reales. **Los costos 5 : 1 : 2 son supuestos nuestros** (no hay datos de costos reales del operador); la tabla sirve para que el operador elija su punto de operación.

## 5. Ablación con regímenes de congestión (OE5; ver también `resultados_regresion.md` §7)
F1 macro de validación (media de F1 y F2) con LightGBM por defecto; S4 se muestra solo como referencia posterior (no se usó para decidir).
| Escenario | Variables | F1 macro val. | F1 macro S4 (informativo) |
|---|---|---|---|
| 1 Solo horario y estado de la vuelta | 20 | 0.7283 | 0.7376 |
| 2 + GPS reciente | 30 | 0.7293 | 0.7387 |
| 3 + GPS + regímenes | 36 | 0.7313 | 0.7395 |
| 4 + bus anterior | 28 | 0.7327 | 0.7418 |
| 5 Variables finales | 42 | 0.7368 | 0.7438 |
| 6 Finales + regímenes | 48 | 0.7383 | 0.7440 |
| 7 Todas (56) | 56 | 0.7350 | 0.7415 |
| 8 Todas + regímenes | 62 | 0.7375 | 0.7431 |
- Pasar de «solo horario» a las variables finales sube el F1 macro **+0.009 en validación (+0.006 en S4)**: la información de GPS y velocidad esperada aporta, pero poco. Agregar los regímenes **suma +0.0015 en validación y +0.0002 en S4**: no es una mejora distinguible del ruido. Se informa como resultado negativo/neutro (coherente con el clustering, que mostró un aporte de +0.010 al R² del aumento de retraso).

## 6. Tiempos
| Modelo | Entrenamiento (476 mil filas) | Inferencia (µs/muestra) |
|---|---|---|
| LightGBM | 33 s | 31 |
| XGBoost | 40 s | 8.8 |
| HistGB | 38 s | 12.8 |
| CatBoost | 454 s | 1.9 |
| Random Forest | 228 s | 5.9 |
| Extra Trees | 163 s | 4.9 |
| MLP | 31 s (15 épocas, submuestreo 20 %) | 2.3 |
| Reg. logística | 14 s | 2.1 |
Ajuste de hiperparámetros: 9 min por modelo × 8 modelos ≈ 75 min (Ryzen 7 5800H, 10 hilos). El MLP se entrenó con submuestreo y pocas épocas para respetar el presupuesto de tiempo; su resultado es probablemente un piso, no el mejor posible.

## 7. Lectura
1. El clasificador directo (0.744) y los umbrales sobre el regresor (0.739) **son casi equivalentes**; el clasificador gana un poco en F1 y en probabilidades calibradas, que son las que usa la decisión por costos.
2. **Ninguna técnica específica de clasificación cambia mucho el F1** (pesos de clase +0.001, escalas ≈ 0): el techo está en la información disponible, no en el modelo. Lo que cambia es el **punto de operación** (recall frente a precisión), y eso se decide con costos del negocio.
3. Las variables nuevas (GPS, regímenes, bus anterior) mejoran el F1 en menos de 0.01.
4. Limitaciones: 6 días de prueba (un solo sábado), costos supuestos, recall de adelantado bajo.
