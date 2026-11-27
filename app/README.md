# Simulador de puntualidad · buses de Cusco

Aplicación web que **repite un día de la semana de prueba (S4)** con un reloj simulado y muestra, bus por bus, lo que el sistema habría **predicho** (retraso con intervalo, probabilidad de adelanto / a tiempo / atraso) frente a lo que **realmente ocurrió**, con el error calculado en vivo. Los tramos se colorean por **régimen de congestión**.

Las predicciones están **precalculadas** por el pipeline de Python (los modelos nunca vieron la semana S4) y se sirven como archivos JSON estáticos, así que la app es un sitio estático que se puede abrir en local o alojar en cualquier servicio de archivos estáticos (el despliegue en Cloudflare queda configurado en `wrangler.jsonc`, pero **no se ha publicado**; los JSON contienen lecturas GPS por bus de 6 días).

## Cómo usarla
**Requisitos:** Node.js 20 o superior y npm.
```bash
cd app
npm install          # una sola vez
npm run dev          # servidor de desarrollo: http://127.0.0.1:5173/
npm test             # pruebas del motor de simulación
npm run build        # genera la carpeta dist/ (sitio estático listo para alojar)
npm run preview      # sirve dist/ para probarla
```
1. Abre http://127.0.0.1:5173/ y pulsa **Play**. Elige el día y la velocidad arriba.
2. Haz clic en un bus del mapa para ver su predicción y, cuando llegue, el resultado real.
3. El recuadro amarillo «¿Cómo leer esta pantalla?» y la leyenda del mapa explican los colores. Una explicación detallada de cada elemento está en `../entregables/guia_app.md`.
4. Enlace de demostración con hora y bus seleccionado: `/?hora=10:30&bus=1`. La pestaña de exploración abre en `/#eda`.

**Datos de la app (`public/data/`)**: ya vienen generados. Para regenerarlos hay que correr el pipeline de Python (pasos 14 y 15 de `codigo_limpio`, que escriben en `public/data`, `public/content` y `public/img`). **Mapa de fondo:** `public/img/mapa_base.jpg` es una sola imagen de OpenStreetMap; para regenerarla, `python scripts/make_basemap.py` (necesita Pillow e internet; solo se hace una vez).

## Pestañas
- **Simulador:** repetición de un día de la semana de prueba con predicciones y error en vivo (necesita los datos de `13_exportar_app.py`).
- **Exploración de datos:** conclusiones del EDA, 10 gráficos interactivos, limpieza aplicada, variables construidas y resultados del clustering, con las figuras del análisis. **No depende de los modelos**; se alimenta de `codigo/14_exportar_eda.py`, que también copia los textos de `analisis/*.md` (una sola fuente de verdad). Enlace directo: `/#eda` o `/#eda:graf`.

## Estructura
```
app/
├─ index.html                 # esqueleto de la página (mapa, paneles, barra superior, línea de tiempo)
├─ package.json / vite.config.ts / tsconfig.json / wrangler.jsonc
├─ public/data/               # DATOS generados por codigo/13_exportar_app.py (no se editan a mano)
│   ├─ meta.json              # modelos usados, umbrales, métricas de la semana de prueba, días disponibles
│   ├─ route.json             # 18 estaciones, polilínea de la ruta y 17 tramos
│   ├─ regimes.json           # fracción de pings congestionados por tramo × hora × tipo de día
│   ├─ day-AAAA-MM-DD.json    # vueltas del día: horario, tiempos reales, pings GPS y pronósticos
│   └─ eda.json               # series para los gráficos de la pestaña de exploración (codigo/14_exportar_eda.py)
├─ public/content/            # textos markdown de analisis/ (conclusiones, limpieza, variables, clustering)
├─ public/img/                # figuras del análisis
├─ src/
│   ├─ main.ts                # arranque: carga datos, crea reloj, mapa, paneles y el bucle de animación
│   ├─ types.ts               # CONTRATO de datos (Python → app) y tipos del motor
│   ├─ config.ts              # constantes (velocidades, umbrales, colores)
│   ├─ data/loader.ts         # carga de los JSON
│   ├─ sim/
│   │   ├─ clock.ts           # reloj simulado (play, pausa, velocidad, saltar a un instante)
│   │   ├─ engine.ts          # estado de cada bus en el instante t (posición, última estación, pronóstico vigente) y eventos de evaluación
│   │   └─ evaluator.ts       # error acumulado modelo vs persistencia vs media histórica, cobertura del intervalo, recall de atraso
│   ├─ ui/
│   │   ├─ map.ts             # mapa Leaflet: ruta por régimen, estaciones, buses coloreados por P(atraso)
│   │   ├─ controls.ts        # barra superior y línea de tiempo
│   │   ├─ panelBus.ts        # pronóstico del bus seleccionado y real/error cuando llega
│   │   ├─ panelEval.ts       # evaluación en vivo (gráfico y últimas llegadas)
│   │   └─ alerts.ts          # buses con P(atraso) sobre el umbral de decisión por costos
│   ├─ views/                 # pestaña de exploración (eda.ts), gráficos y mapas de calor (charts.ts), tipos de eda.json
│   ├─ utils/                 # formato de horas y geometría
│   └─ styles/app.css
└─ tests/sim.test.ts          # pruebas del motor, el evaluador y el reloj (vitest)
```

## Uso
```bash
cd app
npm install
# 1) generar los datos (desde la raíz del repo, con el entorno de Python y los modelos ya entrenados)
../.venv/Scripts/python.exe ../codigo/14_exportar_eda.py   # pestaña de exploración
../.venv/Scripts/python.exe ../codigo/13_exportar_app.py   # simulador (requiere modelos entrenados)
# 2) desarrollo / pruebas / producción
npm run dev       # servidor local
npm test          # pruebas
npm run build     # compila a app/dist
npm run deploy    # publica en Cloudflare (wrangler)
```

## Qué muestra cada elemento
- **Bus (círculo):** verde = baja probabilidad de atraso; ámbar = intermedia; rojo = supera el umbral de alerta (decisión por costos, pérdida de un atraso = 5 × falsa alarma).
- **Tramos de la ruta:** color por régimen de congestión esperado a la hora y tipo de día simulados (rojo = congestionado, verde = fluido).
- **Panel del bus:** pronóstico emitido al pasar por la última estación para cada estación que falta (retraso predicho, intervalo de predicción al 90 %, probabilidades) y, cuando el bus llega, el valor real y el error.
- **Evaluación en vivo:** MAE acumulado del modelo frente a la persistencia y la media histórica, cobertura real del intervalo, exactitud de la clase y recall de atraso.

## Notas y límites
- Es una **repetición histórica**, no tiempo real. Cada pronóstico usa solo información disponible hasta el instante en que se emitió (verificado con las pruebas anti-fuga del pipeline).
- Solo hay pronóstico para las estaciones cuyo paso real fue registrado (si falta el registro no se puede evaluar).
- Los mosaicos del mapa vienen de OpenStreetMap, por lo que se necesita conexión a internet para ver el fondo.
