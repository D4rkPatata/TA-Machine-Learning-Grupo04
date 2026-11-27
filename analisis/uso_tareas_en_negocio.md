# Uso de las tareas en el negocio

> Caso: operador de una línea de buses urbanos de Cusco con 18 puntos de control por vuelta y entre ~185 y ~195 vueltas por día (semana de prueba). Cada paso por un punto de control registra la hora real frente a la programada. **Este documento explica cómo se usaría cada tarea; no es una medición de impacto real.** Las cifras de modelos salen de `resultados_*.md`; los supuestos están marcados como **[supuesto]** y deben validarse con el operador.

## 1. Qué decisiones apoya cada tarea
| Tarea | Pregunta que responde | Quién la usa | Cuándo |
|---|---|---|---|
| **A. Regresión** | ¿Cuántos segundos de retraso tendrá este bus en el punto j? | Despacho / control de tráfico | Cada vez que un bus pasa por un punto de control, para los puntos que le faltan |
| **B. Clasificación** | ¿Llegará adelantado, a tiempo o atrasado (> 5 min)? ¿Hay que actuar? | Despacho; semáforo para el supervisor | Igual que A, como alerta o semáforo |
| **F. Clustering** | ¿En qué estado de congestión está cada tramo y franja? | Planificación; despacho | Análisis semanal y capa de contexto en el mapa |
| **SHAP** | ¿Por qué el modelo predice un atraso? | Analista del operador | Auditoría y confianza en el modelo |

## 2. Escenarios de uso
1. **Alerta temprana de atraso (B + A).** Cuando un bus pasa por un punto, el modelo estima cómo llegará a los puntos siguientes. Si la probabilidad de atraso (> 5 min) supera un umbral, el despacho ve una alerta y puede, por ejemplo, ajustar el intervalo de salida del bus siguiente o avisar al conductor. El umbral se elige con la **matriz de costos** (§4); con perder-un-atraso = 5 veces una falsa alarma se detecta el 90 % de los atrasos con 51 % de precisión.
2. **Tablero de información al pasajero (A + intervalos).** La hora estimada de llegada a un punto, con un intervalo del 90 % (en promedio ± 4 min, cobertura real 91 %). Muestra incertidumbre en vez de un número exacto.
3. **Planificación de horarios (F + EDA).** Los tramos y franjas con régimen «congestionado» (velocidad mediana 14 km/h; 60 % de la velocidad libre) y las franjas de salida con mayor error (18–19 h) sugieren dónde el horario programado no se cumple. Los datos sugieren revisar el **sábado**, que tiene el retraso medio más alto (+261 s).
4. **Auditoría del modelo (SHAP).** Permite explicar al despachador por qué hay una alerta («salió tarde, es sábado, los últimos buses llegaron atrasados al punto»), lo que facilita la adopción.
5. **Simulador (app).** Reproduce un día de la semana de prueba con las predicciones precalculadas, para que el equipo y el operador vean la alerta, el error real y los regímenes sin instalar nada.

## 3. Valor agregado frente al enfoque anterior (Entregable 2) y a las reglas simples
- **Frente a la regla más simple (persistencia: «llegará con el mismo retraso que ahora»)**: el error baja de 201 s a 110 s (−45 %); frente a la **mejor regla simple** (persistencia + delta histórico, 132 s) baja −17 %. Este segundo número es el que importa para el operador: una regla de una línea ya captura buena parte del valor.
- **Frente al Entregable 2:** el MAE mejora ~1 % (111.2 → 109.8 s) y el F1 macro del clasificador directo pasa de 0.715 a 0.744. Es una mejora pequeña. El valor agregado del trabajo está sobre todo en que **la evaluación es honesta** (sin fuga de información, partición por semanas, test abierto una vez, intervalos calibrados) y en que **se midió qué información aporta**: el horario y el estado de la vuelta lo explican casi todo; el GPS en vivo aporta menos del 2 %.
- **Incertidumbre calibrada:** intervalos con 91 % de cobertura real, probabilidades bien calibradas (ECE 0.023) y una decisión por costos, que permiten fijar el punto de operación según lo que cueste cada error.
- **Costo de operación bajo:** entrenar tarda 8 s a 76 s (LightGBM a CatBoost) y predecir menos de 0.3 ms por bus; una laptop alcanza.

## 4. Matriz de costos (supuestos)
Costos usados en `08_clasificacion.py`: perder un atraso = r, falsa alarma = 1, adelanto no detectado = 2, con r = 2, 5 y 10. **[supuesto]** No hay datos de costos reales. Con el costo real (por ejemplo, minutos de espera de pasajeros frente al costo de una intervención) el operador elige r y el umbral cambia sin reentrenar.
| r | Recall de atrasos | Precisión de alertas |
|---|---|---|
| 2 | 0.82 | 0.64 |
| 5 | 0.90 | 0.51 |
| 10 | 0.95 | 0.42 |

## 5. Cómo se medirá el impacto real (propuesta)
No se puede afirmar un ahorro sin una prueba en operación. Propuesta de **piloto**:
1. **Sombra (4 semanas):** el modelo predice en tiempo real sin intervenir; se mide el MAE y el F1 reales frente a la regla simple.
2. **Piloto A/B por días o por turnos [supuesto]:** con alertas activas en la mitad de los días, comparar el % de pasos atrasados > 5 min, el tiempo de espera estimado y el número de intervenciones.
3. **Indicadores:** % de pasos atrasados, MAE por horizonte, tasa de falsas alarmas por supervisor y hora, cobertura del intervalo.
4. **Criterio de éxito [supuesto]:** reducir de forma sostenida el % de atrasos > 5 min sin elevar las falsas alarmas sobre lo que el despacho pueda atender.

## 6. Limitaciones que el negocio debe conocer
- **Faltantes no aleatorios:** crecen con la hora de salida (50 % a las 20 h) y con el retraso; los puntos futuros se predicen con información incompleta de los más tardíos.
- **El sábado es peor:** MAE 202 s frente a ~100 s entre semana, con solo 3 sábados de entrenamiento; las alertas del sábado deben usarse con cautela, o añadir más sábados al entrenamiento.
- **Retrasos extremos** (avería, incidente) no son predecibles con estos datos.
- **Pocos días de evaluación:** una semana de prueba (6 días); los intervalos de confianza son anchos (F1 macro 0.69–0.78).
- **Adelantos:** el recall de «adelantado» es 0.56; el modelo detecta mejor los atrasos que los adelantos.
- **Datos de un solo mes** (enero–febrero 2025): cambios de ruta, temporada de lluvias o feriados no están representados.
- **Costos supuestos**, no medidos.

## 7. Mejoras futuras
1. Más semanas de datos (en especial sábados y feriados) y reentrenamiento periódico, con monitoreo de la deriva.
2. Probar `bus_anterior` en el regresor (ablación posterior: −0.35 s en validación).
3. Variables externas: clima, eventos, fechas especiales.
4. Un modelo por horizonte y modelos secuenciales; GPU para XGBoost/CatBoost.
5. Medir los costos reales y calibrar el umbral con el operador.
6. Integrar el servicio con el sistema de despacho (API) y mostrar la incertidumbre al pasajero.
