# Guía de la app: qué muestra cada cosa y qué decir al exponerla

> Para abrirla: `cd app && npm run dev` y entrar a http://127.0.0.1:5173/ (o `npm run build` y servir `dist/`). Todo lo que se ve son **predicciones precalculadas** por los modelos finales sobre la **semana de prueba (S4, 27 de enero al 1 de febrero de 2025)**, datos que los modelos no vieron al entrenar. La app no calcula nada con IA en el navegador: reproduce resultados ya guardados.
> Enlace de demostración que abre directo a una hora con un bus seleccionado: `http://127.0.0.1:5173/?hora=10:30&bus=1`

## 1. Pestaña «Simulador»

### Barra superior
| Elemento | Qué es | Qué decir |
|---|---|---|
| **Día** | Uno de los 6 días de la semana de prueba (lunes a sábado). | «Cada día es una repetición real; el sábado es el día donde el modelo falla más.» |
| **Play / Pausa** | Inicia o detiene la reproducción del día. | |
| **Velocidad** | Cuántos segundos simulados pasan por cada segundo real (60× = 1 minuto por segundo). | |
| **Mostrar congestión habitual del tramo** | Pinta cada tramo de la ruta según qué tan lento suele ir el tráfico en ese tramo, a esa hora y tipo de día. Sale del agrupamiento (clustering) de congestión. | «No es el tráfico en vivo: es lo habitual en esa hora.» |
| **? Guía** | Muestra u oculta el recuadro amarillo de ayuda. | |
| **Reloj** (arriba a la derecha) | Hora simulada del día. | |
| **Barra de tiempo** (abajo) | Se arrastra para saltar a otra hora. | |

### Mapa
- **Imagen de fondo:** una sola imagen de OpenStreetMap descargada una vez (por eso carga rápido y no depende de internet para el mapa).
- **Línea de la ruta:** 17 tramos entre los 18 puntos de control. Su color (si la opción está activa) indica la congestión habitual: rojo = muy congestionado (más del 30 % de las lecturas GPS son lentas), naranja = congestionado (15–30 %), verde claro = algo lento (5–15 %), verde oscuro = fluido (menos del 5 %).
- **Círculos blancos con borde negro:** los 18 puntos de control (pasa el mouse para ver su número; 0 = salida, 17 = llegada).
- **Círculos de color:** los buses que están en ruta en ese momento (posición según el GPS real). Su color usa la **probabilidad de que llegue con más de 5 minutos de atraso al próximo punto de control**, según el clasificador: gris = todavía sin predicción, verde = riesgo bajo, naranja = riesgo medio, rojo = alerta. El umbral de alerta (16.7 %) sale de la decisión por costos: si perder un atraso cuesta 5 veces una falsa alarma, conviene avisar cuando la probabilidad supera 1/6.
- **Clic en un bus:** lo selecciona (círculo más grande) y abre su detalle.
- **Leyenda** (abajo a la izquierda): resume los colores.

### Recuadro amarillo «¿Cómo leer esta pantalla?»
Cinco pasos para quien ve la app por primera vez: Play, qué es cada círculo, clic en un bus, el panel de acierto y qué significa «retraso».

### Panel «Bus seleccionado»
- Título: número del vehículo y de la vuelta del día.
- «Ahora va X min adelantado/atrasado (medido en el punto k)»: retraso real en el último punto de control que ya pasó, y velocidad actual del GPS.
- **Tabla** con una fila por cada punto que falta (la predicción se emite cada vez que el bus pasa por un punto):
  - **Punto:** punto de control objetivo.
  - **Hora prog.:** hora a la que debía llegar.
  - **Retraso predicho:** lo que espera el regresor (CatBoost). Positivo = tarde.
  - **Rango probable (min):** intervalo del 90 %: el retraso real debería caer ahí 9 de cada 10 veces (calibrado con el método conformal).
  - **Riesgo:** barra con las probabilidades del clasificador (LightGBM): azul = adelantado, verde = a tiempo, rojo = atrasado; debajo, el % de atraso.
  - **Real:** el retraso verdadero, que aparece cuando el bus llega al punto. Verde = cayó dentro del rango; rojo = cayó fuera.
  - **Error:** diferencia entre lo predicho y lo real (en minutos).
- **Cómo explicarlo:** «el modelo predice de una vez todos los puntos que faltan; al avanzar el bus, se comprueba cada predicción contra la realidad».

### Panel «¿Qué tan bien acierta el modelo?» (evaluación en vivo)
Se calcula **solo con las predicciones cuya llegada real ya ocurrió** a la hora simulada.
- **Predicciones comprobadas:** cuántas llevamos.
- **Error promedio del modelo** y, entre paréntesis, el de la **regla simple** (repetir el retraso actual) y el del **promedio histórico**. Si el del modelo es menor, el modelo agrega valor. En el día completo debería rondar 110 s frente a unos 200 s.
- **El retraso real cae dentro del rango anunciado:** debería rondar 90 %.
- **Acierta la categoría:** porcentaje de aciertos de adelantado / a tiempo / atrasado.
- **De los atrasos reales, los avisó:** el porcentaje de atrasos reales que el clasificador marcó como tales (sin el umbral por costos).
- **Gráfico:** error promedio acumulado a lo largo del día; verde = modelo, rojo = regla simple. Cuanto más abajo, mejor. Al comienzo es inestable porque hay pocas predicciones.
- **Últimas llegadas comprobadas:** las 6 más recientes, con lo predicho, lo real y el error.

### Panel «Alertas de posible atraso»
Hasta 6 buses cuya mayor probabilidad de atraso (en cualquiera de los puntos que les faltan) supera el 16.7 %. Muestra la probabilidad y el retraso esperado.

## 2. Pestaña «Exploración de datos»
Resume lo que encontramos antes de modelar. Tiene cinco secciones:
- **Conclusiones:** los hallazgos del análisis exploratorio (qué explica el retraso, faltantes, datos GPS, etc.).
- **Gráficos:** interactivos: retraso por punto de control, pasos sin registro por punto, hora de salida (retraso medio y faltantes), clases de puntualidad por semana, distribución del retraso, qué explica el retraso (varianza explicada por vehículo, día, punto, vuelta y hora), velocidad por tramo y velocidad relativa al tramo por hora, más mapas de calor.
- **Limpieza:** qué problemas había en los datos y cómo se corrigieron (horarios desordenados, horas erróneas, etc.).
- **Variables:** las 56 variables y por qué se eligieron.
- **Clustering:** los 4 tipos de congestión, cómo se eligió el número y cómo se validó.

## 3. Lo que NO muestra la app (para no prometer de más)
- No es tráfico en vivo ni predice el futuro real: reproduce una semana ya ocurrida.
- Las alertas usan costos supuestos (perder un atraso = 5 veces una falsa alarma).
- No mide impacto en la operación (habría que hacer un piloto).
- Los datos de la app incluyen lecturas GPS por bus de esos 6 días; por eso no se ha publicado en internet sin tu autorización.
