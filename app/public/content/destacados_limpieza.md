# Destacados de limpieza

> Cada decisión de limpieza con su motivo y el número de registros afectados. Código: `codigo/02_limpieza.py`; conteos en `codigo/resultados/limpieza.json`. Salida: `codigo/datos/{trips.parquet, arrays.npz, pings.parquet}` (no se versionan; se regeneran con el script).
>
> **Principio:** la limpieza solo hace correcciones **deterministas y sin fuga** (no usa estadísticas calculadas con los datos). La imputación, el escalado, la normalización y la codificación de categóricas se hacen **dentro de los pipelines de modelado, ajustados solo con train**, para que nada del test contamine el ajuste.

## Times.csv (4,707 vueltas → 4,671 tras limpiar)
| # | Decisión | Motivo | Afectados | Resultado |
|---|---|---|---|---|
| T1 | **Ordenar el horario programado** de las vueltas con horario desordenado | En 148 vueltas los primeros puntos vienen mezclados; ordenarlos reproduce una plantilla válida en el 100 % de los casos y los tiempos reales son monótonos | 148 vueltas | Retrasos de esas vueltas ya no son artificiales |
| T2 | Hora real `00:00:00` → NaN (paso no registrado) | El sistema no registró el paso | 7,746 pasos (9.1 %) | Se conserva el NaN; **no se rellena con 0** |
| T3 | Pasos con hora real que **retrocede más de 10 min** → NaN | Hora real errónea: desfase medio de ~16 h (|retraso| ≈ 57,000 s), no es un atraso real | 120 pasos en 30 vueltas | Eran la mayor parte de lo que parecían ser "atípicos" |
| T4 | Retraso en segundos = real − programado (no se usa `difference_time`) | `difference_time` está truncado a minutos | todos | Resolución de 1 s |
| T5 | Cruce de medianoche (diferencias > ±12 h) | Vueltas que cruzan 00:00 | 0 casos | Sin efecto en estos datos |
| T6 | **Atípicos |retraso| > 60 min** → se marcan y quedan fuera de las entradas y del entrenamiento | Valores extremos (mayormente del vehículo 22) | 36 pasos en 30 vueltas | Se conservan en una versión "completa" para el **test completo** |
| T7 | Eliminar vueltas sin ningún dato observable | No aportan | 36 vueltas | Quedan 4,671 vueltas |
| T8 | Duplicados (fecha, vuelta, vehículo) | — | 0 | — |

**Resultado:** 76,852 pasos observados; 8.59 % de faltantes. Se guardan tres versiones del retraso: `d_full` (sin corregir, para el test completo), `d_raw` (con pasos erróneos en NaN) y `d_cln` (además sin atípicos; la que usan las variables).

**Qué no se hizo y por qué**
- **No se imputaron los faltantes.** Son MNAR (aumentan con el retraso y con la hora de salida). Rellenar con 0 o con la media mezcla "sin dato" con "a tiempo". Los modelos de árboles usan NaN de forma nativa y para los lineales/MLP se imputa **dentro del pipeline con la mediana de train y un indicador de faltante**.
- **No se eliminó el vehículo 22.** Sus atípicos se manejan a nivel de paso.
- **No se eliminaron las filas con faltantes intermedios.** Cada muestra (vuelta, k, h) solo exige que el punto actual y el objetivo estén observados (criterio simple y comparable).

## Monitoring.csv (1,630,431 pings → 1,621,672)
| # | Decisión | Motivo | Afectados |
|---|---|---|---|
| M1 | Eliminar duplicados exactos (fecha, hora, vehículo, posición) | Registros repetidos | 6,690 |
| M2 | Misma fecha, hora y vehículo con posición distinta → conservar el primero | Conflicto no resoluble | 93 |
| M3 | Recortar a la caja de la ciudad (lat −13.60 a −13.45, lon −72.05 a −71.80) | Coordenadas erróneas (casi todas del vehículo 28) | 114 |
| M4 | Velocidad > 100 km/h → eliminar | Imposible para un bus urbano | 3 |
| M5 | **Picos GPS:** ping con salto > 150 km/h hacia él **y** desde él → eliminar | Error puntual de posición (si solo hubiera un salto podría ser un cambio real tras un hueco) | 1,859 |
| M6 | Ordenar por vehículo y hora; marcar `in_service` (lap > 0) | `lap = 0` es fuera de servicio (esperando en terminal) | 47,918 marcados, no eliminados |

**No se corrigió:** los huecos largos entre pings (12,028 mayores a 5 min). Las variables GPS usan solo pings recientes, y si no hay ninguno quedan en NaN.

## Estandarización y normalización
- **Árboles (RF, LightGBM, XGBoost, CatBoost):** sin escalado; invariantes a transformaciones monótonas.
- **Ridge, regresión logística y MLP:** `StandardScaler` dentro del pipeline, ajustado solo con train (y dentro de cada fold). El recorte de variables con cola larga (retraso, tiempos) a los percentiles 0.5–99.5 de train se evalúa como experimento en la bitácora (no es parte de la limpieza base).
- **Variable objetivo (regresión):** se prueba en crudo y con pérdidas robustas (L1, Huber); no se normaliza porque el MAE en segundos es la métrica de negocio.
- **Categóricas (vehículo):** one-hot en modelos lineales/MLP y categórica nativa en LightGBM/CatBoost; nunca como número entero.
