# Resultados de clustering (Tarea F)

> Código: `codigo/10_clustering.py`; salidas en `codigo/resultados/clustering.log`, `clustering.json` y `clustering_barrido.csv`; figuras `analisis/figuras/clu_01_mapa_regimenes.png`, `clu_02_seleccion_k.png`, `clu_03_perfil_y_validacion.png`. La parte de **uso en A y B (ablación)** está al final y en `resultados_regresion.md` / `resultados_clasificacion.md`.

## 1. Diseño (sigue el plan del Entregable 1)
- **Unidad:** celda espacial de **220 m** × **sentido de marcha** (4 sectores de rumbo) × **franja de 2 h** (4–21 h) × **tipo de día** (laborable, sábado, domingo), con **≥ 30 pings** → **4,813 celdas** (283 celdas espaciales con sentido).
- **Variables (E1):** mediana, P10, P90, coeficiente de variación de la velocidad y fracción de pings < 5 km/h (con raíz cuadrada por su asimetría). Se estandarizan antes de agrupar.
- **Dos vistas:** **A (absoluta)**, tal como en el E1; **B (relativa)**, que divide las velocidades por la **velocidad libre de la celda espacial** (P85 de todas sus horas). Motivo: la velocidad absoluta mide sobre todo "qué calle es" (el tramo explica el 12.5 % de la velocidad y la hora solo el 1.1 %); la relativa aísla la congestión.
- **Sin fuga:** se ajusta solo con los pings del **1 al 12 de enero** (537,967 pings en servicio, periodo anterior o igual a la semana S1, que es entrenamiento en todos los folds). El mapa de regímenes queda fijo.
- **Algoritmos:** K-means, GMM (covarianza completa), HDBSCAN (min_cluster_size 30–250), jerárquico Ward, y K-means con PCA (95 % de varianza, 3 componentes). k de 2 a 10.

## 2. Comparación de algoritmos y selección de k
| Vista | Algoritmo | k | Silhouette | Davies-Bouldin | Calinski-Harabasz | Estabilidad (ARI bootstrap) |
|---|---|---|---|---|---|---|
| A | K-means | 2 | 0.361 | 1.01 | 3,567 | 0.96 |
| A | K-means | 3 | 0.350 | 0.96 | 3,759 | 0.94 |
| A | K-means | 4 | 0.282 | 1.13 | 3,368 | 0.81 |
| B | K-means | 2 | 0.368 | 1.08 | 2,930 | 0.96 |
| B | K-means | 3 | 0.279 | 1.19 | 2,542 | 0.95 |
| **B** | **K-means** | **4** | **0.276** | **1.15** | **2,242** | **0.91** |
| B | K-means | 5 | 0.249 | 1.18 | 2,074 | 0.90 |
| B | K-means | 6 | 0.239 | 1.25 | 1,914 | 0.59 |
| B | GMM | 2 | 0.408 | 1.29 | 1,691 | — |
| B | GMM | 3 | 0.180 | 1.57 | 1,543 | — |
| A / B | HDBSCAN | 2 | 0.27–0.39 | 0.88–1.26 | — | 45–76 % de ruido |
| B | Ward | 3 | 0.234 | 1.30 | 2,254 | — |
| B | K-means + PCA(3) | 4 | 0.299 | 1.07 | 2,505 | — |

- **Silhouette baja para k ≥ 3 (0.25–0.35), sobre todo en GMM y Ward.** El mejor silhouette siempre está en **k = 2** (fluido vs lento), pero es una división demasiado gruesa para operar. El **BIC de GMM no tiene codo claro** (sigue bajando hasta k = 7–10). **HDBSCAN** solo encuentra 2 grupos y marca como ruido entre el 45 % y el 76 % de las celdas.
- **Lectura honesta:** la congestión en esta ruta es un **continuo**, no hay regímenes bien separados. Los clusters son una **discretización útil**, no una partición natural.
- **Elección:** vista **B (relativa)**, **K-means con k = 4**, por un puntaje compuesto (silhouette alto, Davies-Bouldin bajo, estabilidad alta) entre k = 3 y 6. K-means+PCA da resultados parecidos (silhouette 0.299), así que el PCA no cambia la conclusión.
- **Estabilidad temporal:** si el modelo ajustado con 1–12 ene se aplica a las celdas de 13–26 ene, coincide con un reajuste independiente en esas semanas con **ARI 0.78** (k = 4). El reajuste independiente por periodo da ARI 0.33 porque los clusters intermedios se reordenan, lo que confirma que los límites entre regímenes intermedios son difusos.

## 3. Perfil de los 4 regímenes (0 = más congestionado)
| Régimen | Celdas | Vel. mediana (km/h) | Vel. relativa a la libre | P10 | P90 | CV | % pings < 5 km/h |
|---|---|---|---|---|---|---|---|
| **0 congestionado** | 575 | 14.0 | 0.60 | 5.4 | 24.3 | 0.51 | 9.5 % |
| 1 intermedio-lento | 1,983 | 24.0 | 0.72 | 12.0 | 35.0 | 0.37 | 1.3 % |
| 2 intermedio-fluido | 1,597 | 29.0 | 0.81 | 19.3 | 37.8 | 0.26 | 0.2 % |
| **3 fluido** | 658 | 28.0 | 0.84 | 15.6 | 40.5 | 0.34 | 0.9 % |

- **Cuándo ocurre:** en la franja 4–5 h el 60 % de las celdas son "fluido" y solo el 7 % "congestionado"; de 16 a 19 h el "fluido" casi desaparece (1 %) y el "congestionado" sube a 16–17 %. Los domingos hay más fluido (23 %) que en días laborables (7 %).
- **Dónde:** el mapa (`clu_01_mapa_regimenes.png`) muestra que el régimen congestionado se concentra en la zona oeste de la ruta (tramos 3–4, 7, 10 y 12) y en el terminal del punto 0. Fracción de pings congestionados por tramo: 34 % en el tramo 7, 32 % en el 10, 24 % en el 4, 20 % en el 12 y 19 % en el 3; menos de 6 % en los tramos 0, 1, 5, 8, 9, 13, 14.
- **Cobertura:** el 92.7 % de los pings cae en una celda con régimen asignado.

## 4. Validación externa (semanas S2–S3, no usadas para ajustar)
28,148 pares vuelta × tramo, con cada medida centrada por tramo para quitar el efecto de la calle:
- **Aumento de retraso por quintil de congestión del tramo** (centrado por tramo; de **más** a **menos** congestionado de lo habitual en ese tramo): **+55 s, +29 s, +17 s, +7 s y −41 s**. Es decir, **cuando un tramo está más congestionado de lo normal, se acumula más retraso** (Spearman 0.25 con la fracción de pings congestionados).
- **Velocidad vs retraso:** −0.51 (centrado por tramo). Es mayor que la del régimen, y es en parte mecánica (menos velocidad = más tiempo en el tramo).
- **¿El régimen aporta más allá de la velocidad?** R² del aumento de retraso: solo velocidad **0.230**; velocidad + régimen **0.240** (**+0.010**). El aporte es pequeño.
- **Conclusión:** los regímenes son **coherentes con el retraso** (validación externa positiva) pero **casi redundantes con la velocidad medida**; su valor está en ser una **variable esperada para los tramos que faltan** (que la velocidad actual no da) y en la **interpretabilidad** para el operador.

## 5. Vista complementaria: vuelta × tramo (S1, K-means)
Con velocidad relativa al tramo, CV y fracciones lenta y detenida (≈ 8,000 pares): silhouette **0.31 (k = 2), 0.33 (k = 3)**, 0.30 (k = 4); el máximo es k = 3 con Davies-Bouldin 1.06. Coincide con el hallazgo de que la estructura es débil y de unos 2–4 estados.

## 6. Uso en A y B
- Se construyen 6 variables por muestra: régimen medio y fracción congestionada en los **últimos 5 min** (`reg_rank5`, `reg_hi5`), y régimen esperado en el **siguiente tramo** y en los **tramos que faltan** (`reg_hi_next`, `reg_hi_rem`, `reg_hi_max_rem`, `reg_rank_rem`), usando una tabla tramo × hora × tipo de día fija del periodo de ajuste.
- **Chequeo anti-fuga:** pasan la prueba de recorte (9 cortes, cero diferencias).
- El resultado de la **ablación** (con y sin regímenes) está en `resultados_regresion.md` y `resultados_clasificacion.md`.

## 7. Limitaciones
- Estructura continua: los límites entre regímenes intermedios son arbitrarios.
- Solo 12 días de ajuste y una ruta; las celdas con pocos pings (< 30) quedan sin régimen.
- El régimen "congestionado" a veces coincide con paradas y semáforos recurrentes, no solo con tráfico.
