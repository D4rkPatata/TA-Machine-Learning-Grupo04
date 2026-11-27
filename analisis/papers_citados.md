# Papers citados y qué podemos aprender de ellos

> **Qué va aquí:** literatura relevante para el proyecto (predicción de ETA/retraso de buses, puntualidad, congestión con GPS, interpretabilidad), cómo cada trabajo aborda el problema y qué experimento nos sugiere.
>
> **Aviso de verificación:** estas fichas salen de resúmenes y fragmentos de búsqueda web. **No leí los papers completos.** Antes de citar un número en el paper, abrir el enlace y confirmarlo. Lo marcado con ⚠️ requiere verificar con más cuidado (preprints o fuentes de calidad incierta).
>
> Los trabajos [1]–[20] del Entregable 2 ya están citados allí (Reich, Singh y Kumar, Martyanov, MBTA, ArrivalNet, Shaji, Stoll, Cortés, etc.). Aquí solo se agrega lo nuevo y se amplía lo que más nos sirve.

---

## A. Predicción de retraso / ETA con ML (tareas A y B)

### 1. Boudabbous et al. (2026) · Scalable Transit Delay Prediction at City Scale ⚠️ preprint
- Enlace: https://arxiv.org/abs/2601.18521 (existe una versión de revista, *Journal of Systems Architecture* vol. 176, art. 103811; verificar cuál citar).
- Qué hacen: retraso por segmento elemental en toda la red de Montréal (6 meses de datos). Comparan LSTM, XGBoost, xLSTM y Autoformer, con validación *walk-forward* y evaluación a tres niveles (segmento, tramo y viaje).
- Ingeniería de variables: 1,683 variables espacio-temporales agregadas de 23 formas, comprimidas a 83 componentes con PCA (95 % de varianza), y **clusters de rutas** como variable.
- Resultado: el LSTM global con variables por cluster gana (R² ≈ 0.71) y supera a XGBoost por ~9 %.
- **Para nosotros:** (a) respalda **usar clusters como variables**, que es OE5; (b) usan *walk-forward*, igual que nuestra validación con ventana creciente; (c) su R² de 0.71 es comparable al nuestro (0.805 en A), pero con una red más grande y otra tarea, así que no es comparable directo.

### 2. Rodríguez-Deniz y Villani (2021/2022) · Robust Real-Time Delay Predictions in a Network of High-Frequency Urban Buses
- Enlace: https://arxiv.org/abs/2106.13576
- Qué hacen: modelo bayesiano con errores **Student-t** (robusto a retrasos extremos), datos de Estocolmo. Entregan una **distribución predictiva** y la probabilidad de que el retraso supere un umbral.
- **Para nosotros:** nuestra tarea B es justamente "probabilidad de pasar el umbral de 5 min". Se puede justificar con (a) **regresión por cuantiles** o LightGBM con objetivo `quantile`/`huber` en lugar de MAE puro, y (b) reportar **probabilidad de atraso** en la demo en vez de solo la clase. Apoya además conservar los atípicos con una pérdida robusta en lugar de descartarlos.

### 3. Estudio con CNN-LSTM-Attention (TRID 2671429) ⚠️ solo vi el resumen
- Enlace: https://trid.trb.org/View/2671429
- Hallazgo citado: el tiempo de viaje **del bus anterior** fue la variable más importante; quitarla aumentó el error ~12.8 %. Su modelo mejora hasta 29.7 % en MSE a un LightGBM base.
- **Para nosotros:** idea de variable nueva: el **retraso del bus anterior de la misma ruta** en el mismo punto (bus "líder"). Nuestros datos lo permiten (45 buses en una sola ruta). No está en el E2 y es una variable sin fuga si se usa el último bus que ya pasó.

### 4. Estudio comparativo LSTM, regresión lineal, KNN, XGBoost y GRU (PMC9388288)
- Enlace: https://pmc.ncbi.nlm.nih.gov/articles/PMC9388288
- Qué hacen: comparan esos modelos sobre datos reales para el tiempo de un viaje. No leí el ranking.
- **Para nosotros:** referencia más para la comparación de modelos. Confirmar quién gana antes de afirmar algo.

### 5. Tesis de Trinity College Dublin (TCD-SCSS-DISSERTATION-2020-078)
- Enlace: https://publications.scss.tcd.ie/theses/diss/2020/TCD-SCSS-DISSERTATION-2020-078.pdf
- Hallazgo del resumen: gradient boosting supera a otros modelos y es más robusto en llegada a paradas; para el tiempo del viaje completo, LSTM supera a regresión lineal y rinde parecido a una red ANN.
- **Para nosotros:** refuerza que los ensambles de árboles son una buena elección con datos tabulares y poco volumen.

### 6. Hybrid LSTM con variables derivadas del GPS (VEHITS 2025)
- Enlace: https://www.scitepress.org/publishedPapers/2025/133492/pdf/index.html
- Qué hacen: predicen la llegada a partir de **tiempos de recorrido y de permanencia (dwell) derivados del GPS**, sin tráfico ni clima, pensando en entornos con pocos datos.
- **Para nosotros:** muestra qué variables GPS construir (tiempo de parada y de marcha) y sirve de referencia para una ablación "solo GPS básico".

### 7. Comparación en Malasia: LightGBM, XGBoost y AdaBoost
- Hallazgo: LightGBM fue el mejor y con buena relación complejidad/precisión; otro estudio por tramos encontró lo contrario, con XGBoost mejor.
- **Para nosotros:** el ganador depende del dato. Justifica incluir **XGBoost y CatBoost** como comparación adicional barata, y no afirmar "boosting siempre gana".

---

## B. Puntualidad, confiabilidad y operación (tareas A y B, caso de negocio)

### 8. Cham (2005/2006) · Understanding Bus Service Reliability: A Practical Framework Using AVL/APC Data (MIT)
- Enlace: https://dspace.mit.edu/handle/1721.1/34381
- Contenido: marco para medir confiabilidad con datos AVL: **puntualidad y regularidad de intervalos (headway)**, causas de la falta de confiabilidad y estrategias de mejora.
- Hallazgo del resumen: las **desviaciones en la salida de la terminal se propagan** a lo largo de la ruta; recomienda mejor supervisión en terminal.
- **Para nosotros:** explica por qué la **hora/retraso de salida** pesa tanto en el modelo (37 % de importancia). Sugiere analizar el retraso **en el punto 0** como variable y como diagnóstico operativo. También sugiere añadir una métrica de **regularidad entre buses (headway)**, que hoy no medimos.

### 9. TU Delft · Schedule-based control con datos AVL
- Enlace: https://research.tudelft.nl/files/52556826/Untitled_3.pdf
- Hallazgo del resumen: los conductores **ajustan su velocidad según la información de horario** en tiempo real.
- **Para nosotros:** da una explicación al patrón observado de que los buses "corrigen" adelantos y que el retraso crece en la segunda mitad. Útil para la discusión.

### 10. Predicción de headway con SVM (bus bunching) ⚠️ fuente por identificar
- Predice el intervalo entre buses como primer paso para detectar apelotonamiento (*bunching*).
- **Para nosotros:** idea de **trabajo futuro**: pasar de "retraso vs horario" a "intervalo entre buses consecutivos".

---

## C. Congestión y clustering con GPS (tarea F)

### 11. Estudio de Penn State · Modeling and Prediction of Bus Operation States for Bunching Analysis
- Enlace: https://pure.psu.edu/en/publications/modeling-and-prediction-of-bus-operation-states-for-bunching-anal/
- Qué hacen: **cinco estados de operación** con K-means y evolución de estados como **cadena de Markov**.
- **Para nosotros:** respaldo de usar K-means para estados y una extensión interesante: modelar la **transición** entre regímenes de un tramo al siguiente (útil porque el retraso se acumula).

### 12. Tesis TUM · Perfiles de velocidad de la línea 54 de Múnich ⚠️ tesis de maestría
- Enlace: https://www.mos.ed.tum.de/fileadmin/w00ccp/vt/theses/pdf/MA/2025/MA-Asad-Aushang-Apr25.pdf
- Qué hacen: **DTW** (Dynamic Time Warping) para comparar trayectorias de velocidad y **K-Medoids** para agruparlas; los clusters se separan en hora punta y valle.
- **Para nosotros:** alternativa de clustering a nivel de **perfil de velocidad de la vuelta completa** (secuencia de tramos), en lugar de solo por celda. Es más costosa, pero conecta con la forma de hacer el clustering por vuelta.

### 13. K-means para estados de tráfico con MLP (MDPI Sensors 20(18):5039)
- Enlace: https://www.mdpi.com/1424-8220/20/18/5039/htm
- Qué hacen: K-means en 4 estados de tráfico como **etiquetas** para entrenar un clasificador.
- **Para nosotros:** precedente de usar los clusters como etiquetas o variables en un modelo supervisado posterior (igual que OE5).

### 14. Traffic state con NMF (arXiv 1212.5264) y selección de K
- Enlace: https://arxiv.org/pdf/1212.5264
- Mencionan que K=5 fue adecuado para patrones de tráfico en red y eligen K por un criterio de compacidad.
- **Para nosotros:** muestra que el número de regímenes típico en la literatura es **3 a 5**, coherente con nuestra prueba preliminar (k=3 con el mejor silhouette).

---

## D. Interpretabilidad (SHAP) y variables

### 15. MBTA benchmark (arXiv 2512.02336) — ya citado como [6]
- Enlace: https://arxiv.org/pdf/2512.02336
- Con SHAP, la variable más influyente fue el **retraso total del día anterior**; gradient boosting entre los mejores.
- **Para nosotros:** posible variable: **retraso medio del mismo bus/horario en días anteriores**, siempre calculado solo con días de entrenamiento.

### 16. IJITCS (dic. 2025) · XGBoost con datos operativos y meteorológicos ⚠️ revista de menor impacto
- Enlace: https://www.mecs-press.org/ijitcs/ijitcs-v17-n6/IJITCS-V17-N6-1.pdf
- R² ≈ 0.72; los **ciclos operativos (diario, semanal) y el contexto espacial (ruta, paradas)** concentran más del 52 % de la importancia; el clima fue secundario.
- **Para nosotros:** consistente con lo que ya vimos (hora de salida y punto objetivo dominan). Justifica **no priorizar el clima**, que además no tenemos.

### 17. Thessaloniki (MDPI) · XGBoost multiclase de severidad de retraso ⚠️
- Enlace: https://www.mdpi.com/2624-6511/9/6/99
- Variables estacionales y meteorológicas aparecen como importantes. Contradice parcialmente al anterior, lo que indica que depende del dato.

### 18. Uso correcto de SHAP (arXiv 2609.34692, trenes holandeses) ⚠️
- Enlace: https://arxiv.org/pdf/2609.34692
- Advierte que SHAP sirve para **interpretar** y no para **seleccionar variables**, porque seleccionar con SHAP puede empeorar el desempeño.
- **Para nosotros:** en `analisis_shap.md` usar SHAP solo para explicar, y decidir las variables con la **ablación**.

### 19. Detección de anomalías en buses de Niterói con autoencoder (arXiv 2610.35710) ⚠️
- Enlace: https://arxiv.org/pdf/2610.35710
- SHAP y *permutation importance* dieron el mismo ranking superior.
- **Para nosotros:** conviene reportar **permutation importance junto a SHAP** como comprobación.

---

## Experimentos que sugiere la literatura (propuesta para la bitácora)

| # | Experimento | Fuente | Tarea | Esfuerzo |
|---|---|---|---|---|
| 1 | Ablación: solo horario → + GPS → + GPS y clusters | [1], [6], [13] | A/B | Medio |
| 2 | Variable del **bus anterior** (retraso del último bus que ya pasó por el punto) | [3] | A/B | Medio |
| 3 | Pérdida robusta (Huber) o **regresión por cuantiles** y reporte de probabilidad de atraso | [2] | A/B | Bajo |
| 4 | Validación *walk-forward* (ventana creciente) | [1] | A/B | Bajo |
| 5 | Agregar XGBoost y CatBoost como comparación | [7] | A/B | Bajo |
| 6 | Clustering con K-means, GMM y HDBSCAN con k de 3 a 5, y transición de regímenes | [11], [13], [14] | F | Medio |
| 7 | Clustering por **perfil de vuelta** (DTW + K-Medoids) como análisis complementario | [12] | F | Alto |
| 8 | Retraso en el punto 0 como diagnóstico de propagación | [8] | A | Bajo |
| 9 | SHAP más permutation importance, y SHAP solo para interpretar | [15], [18], [19] | A/B | Bajo |
| 10 | Retraso histórico del mismo horario en días de train | [15] | A/B | Bajo |

## Lo que no encontré
- Ningún estudio que pruebe **a la vez** variable del bus anterior, GPS y clusters con LightGBM sobre una ruta de una ciudad andina. Ese cruce es la contribución que podemos defender.
- Un trabajo directo sobre **este dataset de Cusco con puntualidad respecto al horario** (los de Cusco que conocemos predicen tiempo entre paraderos).

## Pendientes
- Abrir y leer completos [1], [2], [3], [11] y [12]; son los que más cambian nuestros experimentos.
- Confirmar el estado de publicación de [1] (preprint vs revista).
- Pasar las fichas confirmadas al formato IEEE para el paper final.
