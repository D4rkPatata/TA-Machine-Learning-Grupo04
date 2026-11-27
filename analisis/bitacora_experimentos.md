# Bitácora de experimentos

> Registro cronológico de **cada experimento**, incluso los que no mejoran. Los resultados definitivos están en los archivos `resultados_*.md`. Entorno de todos los experimentos: Windows 11, Ryzen 7 5800H (8 núcleos, 16 hilos, 16 GB), Python 3.12.13, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, CatBoost, Optuna, semilla 42; hilos de entrenamiento = 10 (más hilos fueron más lentos en la prueba).
> **Protocolo común:** partición temporal por semanas, F1 = S1→S2, F2 = S1+S2→S3 para decidir; S4 solo para la evaluación final.

## Plantilla
```
### EXP-XXX · fecha · [Tarea] · título
- Objetivo / hipótesis:
- Datos y partición / Variables / Modelo:
- Código:
- Resultado:
- Decisión:
```

## Índice
| ID | Tarea | Resumen | Resultado clave | Decisión |
|---|---|---|---|---|
| EXP-000 | A/B | Reproducción del `entregable2.py` en el entorno actual | 6/6 modelos de A idénticos; RF en B 0.707 vs 0.711 | Se rehace todo el pipeline con protocolo nuevo |
| EXP-001 | datos | EDA de datos crudos | Faltantes MNAR; horario corrupto en 148 vueltas; bus anterior con correlación 0.78–0.87 | Ver `destacados_EDA.md` |
| EXP-002 | datos | Limpieza | 120 pasos con hora errónea (~16 h); 36 atípicos reales | Ver `destacados_limpieza.md` |
| EXP-003 | datos | Integración Times + GPS | 18 puntos ubicados (dispersión 25–49 m); 80.4 % de pings asignados a tramo | Ver `destacados_EDA.md` §2 |
| EXP-004 | A/B | Construcción de 56 variables y prueba anti-fuga | 624,298 muestras; 9 recortes sin diferencias | Ver `destacados_feature_engineer.md` |
| EXP-005 | A | Baselines y selección de variables | Réplica E2 123.2 → 119.2 s (25 variables) | Se eligen 25 variables |
| EXP-006 | A | Función de pérdida | L1 117.97 vs L2 119.19 | Pérdida L1 |
| EXP-007 | A | Objetivo como residuo | Peor en las 3 bases (+8 a +22 s) | Se usa `y` directo |
| EXP-008 | F | Clustering de congestión | K-means k=4 (vista relativa); estructura continua | Ver `resultados_clustering.md` |
| EXP-009 | A | Ajuste de hiperparámetros y evaluación final en S4 | CatBoost 109.8 s; boosting empata; sábado 202 s; CQR cobertura 91.1 % | Modelo final CatBoost (LightGBM alternativa 9× más rápida) |
| EXP-010 | B | Clasificación | LightGBM F1 macro 0.744 (E2: 0.715 directo); costo r=5 → recall 0.90 | Ver `resultados_clasificacion.md` |
| EXP-011 | A/B | Ablación con regímenes | Regímenes: −0.25 s MAE, +0.0015 F1 (ruido) | Resultado neutro; se reporta |
| EXP-012 | A/B | SHAP | Horario/estado de vuelta ≈ 90 %; GPS en vivo 2 %; clasificador usa bus anterior (19.5 %) | Ver `analisis_shap.md` |

## Entradas

### EXP-000 · 2026-11-26 · A/B · Reproducción del Entregable 2
- Se ejecutó `ta-ml/entregable2.py` en el entorno actual (copia en carpeta temporal, sin tocar `resultados/`).
- Resultado: los 6 modelos de A coinciden en MAE hasta el 3.er decimal (LightGBM 111.238 s); 6 de 7 modelos de B coinciden en F1 macro; Random Forest en B da 0.707 (paper 0.711), diferencia atribuible a versiones de librerías.
- Observaciones sobre el código del E2: elimina los atípicos también del test; rellena faltantes con 0; usa `vehicle` como número entero; 8 configuraciones de hiperparámetros por modelo (planificadas 50); no usa `Monitoring.csv`; no corrige el horario desordenado.

### EXP-001 a EXP-004 · 2026-11-27 · datos · EDA, limpieza, integración y variables
- Hallazgos principales (detalle en los `destacados_*.md`): 148 vueltas con horario programado desordenado (corregido ordenando; 100 % coincide con una plantilla válida); 120 pasos con hora real errónea (desfase ≈ 16 h) que el E2 trataba como atípicos; faltantes que crecen con la hora de salida (50 % a las 20 h) y con el retraso (MNAR); el tramo explica el 12.5 % de la velocidad y la hora solo el 1.1 %.
- Tabla de muestras: 624,298 (vuelta, k, h) con 56 variables + 6 de régimen. Las variables usan solo información hasta `t_now` (verificado con recortes por día y hora).

### EXP-005 · 2026-11-27 · A · Baselines y selección de variables
- LightGBM por defecto (300 árboles, lr 0.07), MAE medio de F1 y F2.
- Selección por grupos: base_E2 123.21 → +gps 121.93 → +exp_velocidad 120.86 → +calendario 119.78; `bus_anterior` no aporta (+0.05). Quitando grupos desde todas las variables: `lap_hist` (−1.77) y `hist_pasado` (−2.48) empeoran el modelo. Poda por permutación: 34 → 25 variables (119.19).
- Mejor baseline simple: persistencia + delta histórico, 145.0 s.
- Código: `codigo/06_regresion_fase1.py`. Decisión: 25 variables finales.

### EXP-006 · 2026-11-27 · A · Función de pérdida
- L2 119.19; **L1 117.97**; Huber α=150 118.61; Huber α=60 120.86; Fair 121.87. Decisión: L1 (como mínimo en el espacio de búsqueda del ajuste, que también prueba L2 y Huber).

### EXP-007 · 2026-11-27 · A · Objetivo como residuo
- Predecir `y − base`: persistencia + delta 130.4 s; historia 140.2 s; OLS por horizonte 125.8 s; directo **117.97**. Decisión: objetivo directo; el ajuste de hiperparámetros se restringe a él para dedicar más configuraciones a cada modelo.
- Nota técnica: LightGBM entrena más rápido con 8–12 hilos que con 16 (300 árboles: 9.2 s a 12 hilos vs 12.2 s a 16).

### EXP-008 · 2026-11-27 · F · Clustering de congestión
- Ver `resultados_clustering.md`. 4,813 celdas; vistas A (absoluta) y B (relativa); K-means, GMM, HDBSCAN, Ward, PCA; k=4 en vista B por puntaje compuesto; estabilidad ARI bootstrap 0.91; validación externa: aporte del régimen al R² del aumento de retraso +0.010.

### EXP-009 · 2026-11-27 · A · Ajuste e informe final
- Optuna TPE, 9 min por modelo, objetivo MAE medio de F1 y F2, pérdida L1, objetivo directo. S4 abierto una vez. Resultados en `resultados_regresion.md` §6 (MAE 109.8 s CatBoost, 110.5 s LightGBM; −17 % frente a la mejor regla simple; −1 % frente al E2).

### EXP-010 · 2026-11-27 · B · Clasificación
- 8 modelos + ordinal acumulativo + umbrales sobre regresor; pesos de clase, escalas por clase, calibración y decisión por costos. LightGBM F1 macro 0.744 en test limpio; boosting empatado (Holm). Ver `resultados_clasificacion.md`.

### EXP-011 · 2026-11-27 · A/B · Ablación con regímenes
- 8 escenarios de variables. Regímenes de congestión: mejora marginal dentro del ruido (§7 de regresión; §5 de clasificación). Hallazgo posterior: con `bus_anterior` el MAE de validación es 0.35 s menor y el de S4 3 s menor; queda como trabajo futuro.

### EXP-012 · 2026-11-27 · A/B · SHAP
- Ver `analisis_shap.md`. El GPS en vivo aporta 1.7–1.9 %; la información de horario y estado de la vuelta, ≈ 90 %.

## Backlog / ideas
- GPU para XGBoost y CatBoost (ganancia modesta; no se usó).
- Validar la hipótesis de por qué `hist_pasado` y `bus_anterior` no aportan (experimento aparte con entrenamiento desde S2).
- Variables por horizonte (un modelo por h) y modelos secuenciales.
