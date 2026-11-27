# Puntualidad de buses de Cusco · código reproducible

Pipeline completo del proyecto, en orden y sin intervención manual: limpieza e integración de los dos archivos de datos, construcción de variables sin fuga de información, agrupamiento de congestión, regresión del retraso (tarea A), clasificación de puntualidad (tarea B), ablación, SHAP y exportación de los datos para la app web (`../app`).

## 1. Requisitos
- Python 3.12 (se usó 3.12.13) y ~16 GB de RAM. No usa GPU.
- Los dos archivos de datos del curso: `Times.csv` y `Monitoring.csv` (no se incluyen en el repositorio).
- Tiempo: la corrida completa toma **varias horas** (en un Ryzen 7 5800H de 16 hilos: ajuste de modelos ≈ 75 min en regresión y ≈ 90 min en clasificación, más el resto de pasos). La corrida rápida toma ≈ 1 h.

## 2. Instalación
```bash
cd codigo_limpio
python -m venv .venv
.venv\Scripts\activate            # Windows  (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## 3. Dónde poner los datos
Opción A: crea la carpeta `codigo_limpio/datos_originales/` y copia ahí `Times.csv` y `Monitoring.csv`.
Opción B: define la variable de entorno `PUNTUALIDAD_DATOS` con la carpeta que los contiene:
```bash
set PUNTUALIDAD_DATOS=D:\ruta\a\Dataset              # Windows (cmd)
export PUNTUALIDAD_DATOS=/ruta/a/Dataset             # Linux/Mac
```

## 4. Cómo ejecutarlo
```bash
python run_all.py --rapido      # PRUEBA: 1/8 de las vueltas y 20 s por modelo. Comprueba que todo corre de punta a punta; NO reproduce las cifras del informe
python run_all.py               # corrida completa (reproduce los resultados)
python run_all.py --desde 11    # reanuda desde el paso 11 (usa lo ya generado por los pasos anteriores)
python -m pytest tests          # pruebas de la partición temporal
```
Cada paso muestra su avance y, al final, `OK` o `ERROR` con su duración. Si un paso falla, la ejecución se detiene: corrige y reanuda con `--desde NN`.

## 5. Qué hace cada paso (`pipeline/`)
| Paso | Qué hace | Salidas principales (en `salidas/`) |
|---|---|---|
| 01 | Análisis exploratorio de los datos crudos | `resultados/eda_crudo.txt` |
| 02 | Limpieza: horario desordenado, pasos con hora errónea, duplicados GPS, picos | `datos/trips.parquet`, `resultados/limpieza.json` |
| 03 | Integración Times + GPS: ubica los 18 puntos de control y asigna lecturas GPS a tramos | `datos/pings_seg.parquet`, `resultados/puntos_control.csv` |
| 04 | Tabla de ejemplos (vuelta, punto actual, horizonte) con 56 variables sin fuga | `datos/samples.parquet` |
| 05 | Agrupamiento de congestión (K-means, GMM, HDBSCAN, Ward, PCA) | `resultados/clustering.json` |
| 06 | Variables de régimen de congestión | `datos/samples_reg.parquet` |
| 07 | **Chequeos anti-fuga** (partición temporal y recorte por día y hora); detiene la ejecución si algo falla | `resultados/chequeos_antifuga.json` |
| 08–10 | Regresión: selección de variables, objetivo, ajuste con Optuna y evaluación final en S4 | `resultados/regresion_*.json` |
| 11 | Clasificación: variables, ajuste, calibración, decisión por costos y evaluación final | `resultados/clasificacion_*.json` |
| 12 | Ablación (GPS, regímenes, bus anterior) | `resultados/ablacion_regimen.json` |
| 13 | SHAP de ambos modelos finales | `resultados/shap_*.json`, `figuras/shap_*.png` |
| 14–15 | Exporta los datos que lee la app (`../app/public/data`) | JSON de la app |

Los resultados van a `salidas/` (o `salidas_rapido/` en la corrida rápida, que nunca toca la app).

## 6. Protocolo de evaluación (importante para entender los resultados)
Partición temporal por semanas: **F1 = S1→S2** y **F2 = S1+S2→S3** para decidir variables, hiperparámetros, umbrales y calibración; **S4 se evalúa una sola vez** por tarea, en versión *limpia* (sin atípicos del objetivo) y *completa*. Los chequeos del paso 07 detienen la ejecución si una variable cambia al ocultar el futuro. Semilla fija 42.

## 7. Estructura
```
src/puntualidad/   config (rutas y constantes), features (variables), splits (partición), modelos, modelos_clf
pipeline/          pasos numerados (01 … 15)
tests/             pruebas de la partición
run_all.py         punto de entrada
```

## 8. Problemas frecuentes
- *«No se encuentran Times.csv / Monitoring.csv»*: revisa la sección 3.
- *Falta memoria*: cierra otros programas o usa `--rapido` para probar.
- *Cambió algún resultado en el tercer decimal*: es normal entre máquinas y versiones de librerías; usa las versiones de `requirements.txt`.
- *Los tiempos reportados son de otro equipo*: dependen del procesador (se usan 10 hilos por defecto).
