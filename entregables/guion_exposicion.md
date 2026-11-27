# Guion de exposición (15 min + 5 min de preguntas)

> Escrito para decirse en voz alta, con palabras sencillas. Las cifras salen de `analisis/resultados_*.md`; si cambias una, cámbiala también en el paper y las diapositivas. Reparto propuesto (se puede cambiar): **Giano** diapositivas 1–4 y 14 (≈ 4 min); **Daniel** 5–6 (≈ 3.5 min); **Heber** 7–9 (≈ 4 min); **Angel** 10–13 (≈ 3.5 min).

## Giano — diapositivas 1, 2, 3, 4 y 14
**1. Portada (20 s).** Buenos días. Nuestra pregunta es: ¿se puede anticipar si un bus de Cusco llegará tarde? Somos Giano, Daniel, Heber y Angel.

**2. El problema (50 s).** Trabajamos con una línea de buses con 18 puntos de control. En cada punto se anota a qué hora llegó el bus y a qué hora debía llegar; la diferencia es el retraso, positivo si llegó tarde y negativo si llegó temprano. Queremos que, cuando un bus pasa por un punto, el sistema diga cómo llegará a los siguientes. Hicimos tres cosas: predecir cuántos segundos de retraso tendrá, clasificar si llegará adelantado, a tiempo o atrasado más de cinco minutos, y descubrir qué tipos de congestión hay en la ruta.

**3. Los datos tenían problemas (70 s).** Antes de modelar revisamos los datos y encontramos varios problemas. En 148 vueltas el horario programado estaba desordenado y lo corregimos. En 120 pasos la hora real estaba corrida unas 16 horas, así que no eran retrasos reales. Además faltan datos, y no al azar: faltan más en las salidas tardías y cuando el bus ya va retrasado. Ubicamos los 18 puntos en el mapa y asignamos las lecturas GPS a cada tramo. En el gráfico se ve que lo que más explica el retraso es el punto de control y la hora de salida; el vehículo casi nada.

**4. Cómo evaluamos (80 s).** Nos preocupó no engañarnos. Primero, cada predicción usa solo lo que se sabía cuando el bus pasó por el punto actual; lo comprobamos ocultando el futuro y viendo que las variables no cambian. Segundo, dividimos por semanas: con las tres primeras decidimos y ajustamos, y la cuarta se usa una sola vez al final. Tercero, como son pocos días de prueba, para saber si una diferencia es real repetimos la comparación remuestreando días completos. Y comparamos contra una regla simple exigente: el retraso actual más lo que suele cambiar hasta el punto objetivo. Ganarle a «repetir el retraso actual» es fácil; esta regla es más difícil.

**14. Conclusiones (60 s).** Los modelos predicen el retraso con un error medio de 110 segundos y clasifican con un F1 macro de 0.74, un 17 % mejor que la mejor regla simple. Casi todo lo que se puede predecir está en el horario y en cómo va la vuelta; el GPS en vivo y los tipos de congestión aportan poco. Los sábados son el punto débil. Entregamos además rangos de incertidumbre, decisiones según costos y un simulador. Lo siguiente sería tener más semanas, sobre todo sábados, probar la información de los buses anteriores en la regresión, agregar clima y eventos, y hacer un piloto real. Gracias.

## Daniel — diapositivas 5 y 6
**5. Regresión (110 s).** Comparamos ocho modelos y buscamos automáticamente sus mejores parámetros, con un máximo de nueve minutos por modelo. El mejor, CatBoost, se equivoca 110 segundos en promedio. Eso es 45 % menos que repetir el retraso actual, pero la comparación justa es con la mejor regla simple: ahí la mejora es de 17 %. CatBoost, LightGBM y HistGB no se distinguen entre sí; LightGBM entrena nueve veces más rápido. Las redes neuronales y los modelos lineales quedaron atrás.

**6. Dónde se equivoca más (100 s).** El error crece con la distancia: 63 segundos para el punto siguiente y 163 para 17 puntos adelante. El hallazgo más importante son los sábados: el error es de 202 segundos, el doble que los demás días. Tuvimos solo tres sábados para entrenar y uno para probar. Las salidas de 18 a 19 horas también son más difíciles. Además de un número, damos un rango: el retraso real cae dentro de ese rango el 91 % de las veces, cuando debía ser 90 %, con un ancho de unos cuatro minutos. El peor caso fue un bus que llegó 39 minutos tarde y que nada en los datos anticipaba, probablemente un incidente.

## Heber — diapositivas 7, 8 y 9
**7. Clasificación (80 s).** Aquí el modelo dice si llegará adelantado, a tiempo o atrasado. El F1 macro es el promedio del acierto en las tres categorías, así que no se puede ganar acertando solo la más frecuente. LightGBM llega a 0.744, y los modelos de boosting no se distinguen entre sí. Usar la predicción de la regresión con umbrales da casi lo mismo, 0.739. Los errores casi siempre son a la categoría vecina. Lo más difícil son los adelantos: solo detectamos el 56 %.

**8. Decidir según costos (80 s).** Las probabilidades del modelo ya están bien calibradas: cuando dice 70 %, ocurre cerca del 70 %. Eso permite decidir según lo que cuesta equivocarse. Si perder un atraso es más grave que una falsa alarma, conviene avisar aunque haya menos certeza, y esto se ajusta sin reentrenar. Por ejemplo, si perder un atraso cuesta cinco veces una falsa alarma, detectamos el 90 % de los atrasos, aunque solo la mitad de los avisos sean ciertos. Aclaramos que esos costos son un supuesto nuestro; el operador debería definirlos.

**9. Tipos de congestión (80 s).** Dividimos la ruta en casi cinco mil celdas, según tramo, hora y tipo de día, y las agrupamos por la velocidad de los buses. Salieron cuatro tipos, desde congestionado, con 14 km/h de mediana, hasta fluido. La agrupación es estable al repetirla con otros datos. Pero el tráfico cambia de forma continua: los tipos describen bien, aunque no hay fronteras nítidas.

## Angel — diapositivas 10, 11, 12 y 13
**10. ¿Ayudan el GPS y la congestión? (50 s).** Probamos qué información agrega valor. Pasar de usar solo el horario a las variables elegidas mejora el error cerca de un 1 %. Agregar los tipos de congestión mejora 0.25 segundos, que está dentro del ruido. Es un resultado negativo y lo mostramos tal cual. Usar todas las variables incluso empeora.

**11. Qué usa el modelo (60 s).** Con una técnica llamada SHAP medimos cuánto influye cada variable. El horario y el estado de la vuelta son cerca del 90 %; el GPS en vivo, menos del 2 %. Para clasificar, también importa cómo llegaron los buses anteriores al mismo punto. Las salidas muy tempranas restan hasta 800 segundos y ser sábado suma entre 100 y 280. Esto muestra qué usa el modelo, no la causa real del retraso.

**12. Simulador (40 s).** Construimos una página web que reproduce un día de la semana de prueba con las predicciones ya calculadas. Cada bus tiene un color según su riesgo de llegar tarde. Al hacer clic se ve lo que predijo el modelo y, cuando el bus llega, lo que pasó de verdad. Un panel compara el error del modelo con el de la regla simple, y otra pestaña resume la exploración de los datos.

**13. Uso y límites (50 s).** Lo usaríamos para avisar al despacho de posibles atrasos, para mostrar al pasajero la hora estimada con su rango, y para planificar los horarios en los sábados y las salidas de la tarde. El impacto real no lo estimamos: habría que hacer un piloto, primero en paralelo y luego comparando días con y sin alertas. Los límites son pocos días de prueba, un solo sábado, un solo mes de datos, costos supuestos y datos faltantes que no son al azar.

---
# Preguntas frecuentes (5 min) — respuestas cortas
| Pregunta | Quién | Respuesta |
|---|---|---|
| ¿Cómo saben que no hay fuga de información (que el modelo no «ve el futuro»)? | Giano | Probamos ocultar todo lo posterior a un día y hora, reconstruimos las variables y comprobamos que son idénticas. Lo hicimos en 9 cortes y no hubo diferencias. |
| ¿Por qué CatBoost y no LightGBM? | Daniel | No se distinguen estadísticamente. Mostramos CatBoost porque fue el mejor en la semana de prueba, aunque en validación fue LightGBM; eso puede inflar su ventaja en menos de un segundo. LightGBM entrena nueve veces más rápido. |
| ¿Se puede confiar con solo 6 días de prueba? | Giano | Con poco días, los márgenes son anchos (el error está entre 90 y 144 s). Por eso comparamos remuestreando días completos y no afirmamos diferencias menores a 2 s. Lo declaramos como limitación. |
| ¿Por qué falla el sábado? | Daniel | Tuvimos 3 sábados para entrenar y 1 para probar; además el sábado tiene el retraso medio más alto (+261 s) y más variable. Hacen falta más sábados. |
| ¿Por qué es tan poco mejor que la regla simple? | Daniel | Porque casi todo lo que se puede predecir está en el horario y el retraso actual, y la regla simple ya los usa. Lo que aportan los modelos es el resto, un 17 %, y además rangos y probabilidades. |
| ¿Los costos 5 : 1 : 2 son reales? | Heber | No, son supuestos para ilustrar el efecto. El operador debe fijarlos. |
| ¿Por qué no sirven los tipos de congestión? | Heber | Describen bien el tráfico, pero el retraso futuro depende más del horario. Mejoran 0.25 s, dentro del ruido. Sirven para entender y mostrar la operación. |
| ¿Cómo mejorarían la detección de atrasos? | Heber | Moviendo el umbral: sin ajuste detectamos 73 %; con costo 5 : 1, 90 %, a cambio de más falsas alarmas (precisión 51 %). |
| ¿Cómo se usaría en la práctica? | Angel | Alertas al despacho con umbral por costos; hora de llegada con rango al pasajero; planificación. Antes, un piloto en paralelo y luego una prueba con y sin alertas. |
| ¿El GPS no ayuda? | Angel | En vivo aporta menos del 2 % para predecir puntos futuros. La velocidad habitual del tramo sí aporta algo (entre 5 y 8 %). |
| ¿Qué harían con más tiempo? | Angel | Más semanas y sábados, probar la información de los buses anteriores en la regresión, clima y eventos, y el piloto. |
| ¿Cuánto tarda en predecir? | Daniel | Menos de 0.3 milisegundos por bus; una laptop alcanza. |
| ¿De dónde sale el mapa del simulador? | Angel | Es una imagen de OpenStreetMap descargada una vez, para que la página cargue rápido sin depender de servidores externos. |
