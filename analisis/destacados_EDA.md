# Destacados del EDA

> Hallazgos del análisis exploratorio, cada uno con su **implicancia** para limpieza, variables o modelado. Código: `codigo/01_eda_crudo.py` (datos crudos) y `codigo/03_integracion.py` (datos integrados Times + GPS). Salidas completas en `codigo/resultados/eda_crudo.txt` y `eda_integrado.txt`; figuras en `analisis/figuras/eda_*.png`.
> Los hallazgos nuevos que aparezcan en pasos posteriores se agregan al final, en "Hallazgos posteriores".

## 1. Visión general
- **Times.csv:** 4,707 vueltas, 45 vehículos, 27 días (6-ene a 1-feb-2025), 18 puntos de control por vuelta. Sin nulos ni duplicados.
- **Monitoring.csv:** 1,630,431 pings, 32 días (desde 1-ene), 45 vehículos. Sin nulos. Un ping cada 25 s (mediana, mínimo 12 s).
- **Una sola ruta circular** (ida y vuelta por las mismas calles). Los buses salen **cada ~5 min** (mediana 5.0, P90 7 min) y operan unas 41 unidades por día.
- Semanas (partición temporal): S1 = 1,200 vueltas, S2 = 1,182, S3 = 1,192, S4 = 1,133. **Los domingos solo existen en S1–S3** (12, 19 y 26 de enero): la semana de prueba (S4) no tiene domingo.
- Llaves (vehículo, fecha, vuelta) de Times presentes en Monitoring: **99.9 %**. Se puede unir por vehículo, fecha y hora.

## 2. Los 18 puntos de control en el mapa (OE1)
Posición = mediana de los pings más cercanos en el tiempo (≤ 30 s) a cada paso observado. Dispersión mediana 25–49 m, así que la ubicación es confiable. Archivo: `codigo/resultados/puntos_control.csv` (incluye enlace a Google Maps). Figura: `eda_05_mapa_puntos_y_velocidad_tramo_hora.png`.

| k | Latitud | Longitud | Dispersión (m) | Dist. al anterior (m) | Minutos programados desde el punto 0 |
|---|---|---|---|---|---|
| 0 | -13.55521 | -71.85682 | 36 | — | 0 |
| 1 | -13.55350 | -71.86065 | 49 | 457 | 2 |
| 2 | -13.54453 | -71.88829 | 25 | 3,149 | 13 |
| 3 | -13.52877 | -71.93715 | 43 | 5,565 | 30 |
| 4 | -13.52156 | -71.96505 | 37 | 3,121 | 42 |
| 5 | -13.52559 | -71.98332 | 32 | 2,026 | 60 |
| 6 | -13.52586 | -71.98266 | 31 | 77 | 61 |
| 7 | -13.53587 | -71.98037 | 28 | 1,140 | 67 |
| 8 | -13.54416 | -71.98213 | 34 | 941 | 73 |
| 9 | -13.55432 | -71.99080 | 40 | 1,469 | 83 |
| 10 | -13.54191 | -71.98208 | 31 | 1,671 | 92 |
| 11 | -13.53554 | -71.98036 | 31 | 733 | 96 |
| 12 | -13.52256 | -71.98180 | 26 | 1,452 | 108 |
| 13 | -13.52330 | -71.97280 | 32 | 976 | 114 |
| 14 | -13.52257 | -71.97137 | 35 | 175 | 118 |
| 15 | -13.54230 | -71.89904 | 41 | 8,121 | 146 |
| 16 | -13.54410 | -71.88883 | 27 | 1,122 | 149 |
| 17 | -13.55292 | -71.86474 | 36 | 2,783 | 160 |

Lectura del trazado: el punto 0 está en el extremo este; la ruta va al oeste por el eje principal (puntos 1–4), hace un circuito en la zona oeste (5–14, con tramos de ida y vuelta por las mismas calles) y regresa por el eje principal (15–17). El tramo 14→15 es el más largo (8.1 km, 28 min programados). Los puntos 5–6 y 13–14 están muy cerca (77 m y 175 m).

## 3. Variable objetivo: el retraso
- **Definición:** retraso = hora real − hora programada (s); positivo = atrasado.
- **Distribución:** mediana +19 s, P5 = −321 s, P95 = +617 s. Colas pesadas: P99.9 = 27,806 s por valores erróneos (ver sección 5). Clases (adelantado / a tiempo / atrasado): **28.5 % / 58.0 % / 13.6 %**; por semana son estables (atrasado entre 12.0 % y 14.9 %).
- **Crece a lo largo de la ruta:** media −55 s en el punto 0, −105 s en el 1 (salen adelantados), y +174 s en el 17; la desviación estándar pasa de 120 s a 507 s. → los puntos finales son mucho más difíciles de predecir.
- **Correlación entre puntos:** muy alta entre vecinos (0.9–1.0 casi siempre) pero baja al inicio (0.46 entre 1 y 2, 0.51 entre 2 y 3) y **−0.08 entre el punto 0 y el 17**. → el retraso de salida casi no predice el del final; hay que usar el estado reciente.
- **¿Qué explica el retraso?** (varianza explicada, η²): hora de salida 26 %, número de vuelta 15 %, fecha 9.5 %, día de la semana 8.8 %, punto 8.6 %, **vehículo solo 0.8 %**. La combinación punto × hora de salida × día explica el **71 %**. → el patrón "cuándo y dónde" domina; el vehículo casi no importa. Por eso la media histórica por celda es un baseline fuerte y conviene como variable.
- **Efectos:** las salidas de 4–5 h van muy adelantadas (−607 s y −271 s en el retraso medio) y desde las 17 h se atrasan (+315 s; +792 s a las 19 h y +1,362 s a las 20 h). Sábado y viernes son los días más atrasados.
- **Deriva semanal:** pequeña (retraso medio en el punto 17: S1 178 s, S2 164 s, S3 217 s, S4 133 s). La semana de prueba es algo menos atrasada. → riesgo de sesgo moderado; reportar.

## 4. El bus anterior (hallazgo nuevo, clave)
- La correlación entre el retraso de un bus y el del **bus inmediatamente anterior en el mismo punto** (cualquier vehículo, mediana 5.4 min de separación) es **0.27 en el punto 2, 0.78 en el 8, 0.79 en el 12 y 0.87 en el 16**.
- Implicancia: la información de los buses que ya pasaron por un punto es muy valiosa y **no estaba en el E2**. Se construyen variables de "último retraso conocido en el punto objetivo" y "retraso del bus líder" (ver `destacados_feature_engineer.md`). Es legítimo en operación real: el sistema de seguimiento conoce el paso de los buses anteriores.

## 5. Faltantes y atípicos en Times
- **9.1 % de pasos sin registro** (hora 00:00:00), distribuidos de forma muy desigual por punto: 6–10 % en general, **12.2 % en el punto 2 y 27.2 % en el 16**. Por vehículo van de 2.6 % a 19 %.
- **Los faltantes NO son aleatorios (MNAR):** aumentan con la hora de salida (≈5–6 % hasta las 15 h; 15 % a las 16 h, 19 % a las 18 h, 32 % a las 19 h y **50 % a las 20 h**), y cuando el siguiente paso falta, el retraso del punto previo era **702 s en promedio frente a 73 s** cuando el siguiente sí se registró. → los buses muy atrasados tienden a no registrar pasos. Las muestras con target observado excluyen justo los casos más atrasados, así que **los resultados subestiman la dificultad real**. Es una limitación que hay que declarar.
- **Vueltas sin ningún dato:** 29 (36 tras limpiar atípicos). 380 vueltas tienen 9 o más pasos faltantes. 443 vueltas pierden los dos últimos puntos.
- **Atípicos (|retraso| > 60 min):** 156 pasos en 60 vueltas, 135 positivos. Se concentran en los puntos finales (10–17) y en el **vehículo 22 (87 de los 156)**. → en la limpieza se descubrió que 120 de ellos son pasos con hora inconsistente (retroceden más de 10 min) y no atrasos reales.
- **Horario programado corrupto en 148 vueltas** (hallazgo nuevo): los primeros puntos vienen desordenados (por ejemplo 08:50, 09:01, 08:52, 09:15…). Al ordenar el horario se obtiene exactamente una de las plantillas válidas en el 100 % de los casos y los tiempos reales son monótonos, así que es un error de registro corregible. El E1 mencionaba "148 vueltas con horario desordenado" y el E2 las usó sin corregir.
- **Plantillas de horario:** 27 distintas; cuatro concentran casi todo (duración programada 161 min: 3,077 vueltas; 147: 737; 170: 651; 168: 242).

## 6. Datos GPS (Monitoring)
- **Duplicados:** 6,690 exactos y 93 pings con misma hora y vehículo pero distinta posición.
- **Fuera de la ciudad:** 115 pings (0.01 %), casi todos del vehículo 28. **Saltos imposibles:** 2,872 con velocidad implícita > 150 km/h.
- **Velocidad:** km/h; media 25, mediana 24, 0.58 % exactamente 0, solo 419 pings > 70 y 3 > 100. La velocidad reportada y la implícita por distancia se correlacionan 0.65 (la implícita es un límite inferior porque usa línea recta). La velocidad reportada es la fuente adecuada.
- **Cobertura temporal:** casi sin pings entre las 0 y las 3 h; 54,000 por día en promedio; el 1-ene solo 17,141 (día incompleto/feriado). 12,028 huecos de más de 5 min y 1,502 de más de 2 h.
- **47,918 pings con lap = 0** (fuera de servicio, esperando en terminal): se marcan y no se usan para velocidad de tramo.
- **Dirección:** la velocidad depende del sentido de marcha (media por octante del rumbo de 18.0 a 27.6 km/h). → el clustering debe distinguir el sentido de circulación (como pedía el E1).

## 7. Velocidad y congestión (datos integrados)
- **80.4 % de los pings** se asigna a un tramo de una vuelta (por tiempo entre pasos; los pasos faltantes se interpolan, afectan al 5.7 % de lo asignado). Quedan 59,641 pares vuelta × tramo con 5 o más pings.
- **Lo que explica la velocidad:** el tramo 12.5 %, la hora 1.1 %, el vehículo 0.2 %; tramo × hora × tipo de día 14.3 %. → **casi toda la variación es espacial**. Hay tramos lentos (4, 7, 10, 11, 13: 18–19 km/h) y rápidos (0, 2, 14, 15: 28–30 km/h).
- **Fracción de tiempo lento** (< 10 km/h): hasta 17.6 % en los tramos 4 y 7, y 3–9 % en los rápidos.
- **Efecto temporal sobre la velocidad relativa al tramo (v_rel):** 1.19 a las 4 h, 1.00 al mediodía, 0.94 a las 18–19 h (≈ −6 %), +4 % los domingos. Es una señal de congestión real pero débil.
- **Relación con el retraso:** en cada tramo, cuanto más lenta fue la vuelta, más retraso se acumuló (Spearman −0.42 global, **−0.51 dentro de cada tramo**). Advertencia: parte de esto es mecánico (a menor velocidad, más tiempo en el tramo), así que valida que el GPS mide el tiempo de tramo pero no prueba por sí solo que aporte información adicional al modelo. Eso lo decide la ablación.
- **Tiempo real vs programado:** los tramos 4, 6 y 12 duran más de lo programado (19.9 vs 18, 7.1 vs 6, 9.1 vs 6 min); los 0, 5, 7 y 13 duran menos. El horario sobre/subestima ciertos tramos de forma sistemática.

## 8. Implicancias para el diseño
1. Partición temporal por semanas; la evaluación debe declarar que S4 no tiene domingo y que los faltantes son MNAR.
2. La media histórica por (punto, hora, día) es una variable fuerte; se calcula solo con train y con exclusión del propio día (leave-one-day-out) en entrenamiento.
3. Variables nuevas prioritarias: bus anterior / último retraso conocido en el punto objetivo, velocidad reciente y por tramo (GPS), indicadores de faltante.
4. Para el clustering, usar la **velocidad relativa al tramo** y el sentido de marcha, porque la velocidad absoluta mide más la calle que la congestión.

## Hallazgos posteriores
- **El sábado es el día difícil:** retraso medio +261 s, y el error del modelo en el sábado de prueba es el doble (202 s frente a ~100 s). Solo hay 3 sábados de entrenamiento.
- **La información de horario y estado de la vuelta explica ≈ 90 % de lo que usa el modelo** (SHAP); el GPS en vivo ≈ 2 %.
- **El tráfico tiene estructura continua, no regímenes bien separados:** el clustering (k = 4) es estable (ARI 0.91) pero el aporte de los regímenes a la predicción es marginal.
- **Retrasos extremos imprevisibles** (peor caso +39 min) no se anticipan con ninguna variable disponible: probablemente incidentes.
- **Los buses anteriores informan sobre la clase (atrasado/no)** más que sobre los segundos exactos: ayudan al clasificador (19.5 % del SHAP), no al regresor.
