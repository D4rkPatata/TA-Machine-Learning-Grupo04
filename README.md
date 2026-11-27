# Predicción de la puntualidad de buses urbanos en Cusco

Proyecto final de Aprendizaje de Máquina 2026-2 (PUCP). Estudia con datos de puntos de control y GPS de una línea de buses de Cusco: cuánto retraso tendrá un bus en los puntos que le faltan (regresión), si llegará adelantado, a tiempo o atrasado (clasificación) y qué tipos de congestión hay en la ruta (agrupamiento).

## Resultados en una línea
Error medio de **110 s** (17 % menos que la mejor regla simple) y **F1 macro 0.74**; casi todo lo útil está en el horario y el estado de la vuelta, y el GPS en vivo y los tipos de congestión aportan poco. Los sábados el error se duplica.

## Qué hay en el repositorio
| Carpeta | Contenido | Cómo usarla |
|---|---|---|
| `codigo/` | **Código original de la experimentación**: los scripts con los que se obtuvieron los resultados del informe, tal como se ejecutaron (incluye `06b_regresion_objetivo.py`, `run_cadena.sh` y `resultados/` con los registros y JSON de cada corrida) | Para auditar de dónde sale cada cifra. Se ejecuta desde dentro de `codigo/` con el Python del entorno (`python 05_split_y_chequeos.py`, etc.). Necesita los datos originales y su carpeta `datos/` (artefactos intermedios, ~1.5 GB) **no se sube** |
| [`codigo_limpio/`](codigo_limpio/README.md) | **Versión ordenada y reproducible** del mismo pipeline (limpieza → variables → modelos → SHAP → exportación), con un solo comando; es la que conviene usar para repetir el trabajo | `python run_all.py --rapido` para probar; ver su README |
| [`app/`](app/README.md) | Simulador web y exploración de datos | `npm install && npm run dev` |
| `analisis/` | Notas y resultados de cada experimento (EDA, limpieza, variables, regresión, clasificación, clustering, SHAP, uso en el negocio, bitácora) | Leer; empieza por `resultados_regresion.md` y `resultados_clasificacion.md` |
| `entregables/` | Paper (PDF), diapositivas (PDF), guion de exposición y guía de la app | Fuentes en HTML; el PDF se genera imprimiendo el HTML desde un navegador |

## Inicio rápido
**Ver el simulador** (no requiere Python):
```bash
cd app && npm install && npm run dev      # abrir http://127.0.0.1:5173/
```
**Reproducir los experimentos** (requiere Python 3.12 y los archivos `Times.csv` y `Monitoring.csv`, que no se incluyen):
```bash
cd codigo_limpio
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
set PUNTUALIDAD_DATOS=D:\ruta\a\los\datos
python run_all.py --rapido                # prueba de punta a punta (≈ 1 h)
python run_all.py                         # corrida completa (varias horas)
```

## ¿`codigo/` o `codigo_limpio/`?
Ambos contienen la misma lógica. `codigo/` es el trabajo tal como se hizo (scripts sueltos, con sus pasos exploratorios y los resultados guardados en `codigo/resultados/`); `codigo_limpio/` es esa misma lógica reorganizada como paquete, con un `run_all.py` y modo de prueba rápida. Si solo quieres **reproducir**, usa `codigo_limpio/`; si quieres **verificar una cifra del informe**, mira `codigo/resultados/`.

## Nota sobre los datos
Los datos originales no se publican. La app incluye datos derivados (lecturas GPS y pronósticos de 6 días de prueba); revisa que su difusión esté permitida antes de publicarla en internet.
