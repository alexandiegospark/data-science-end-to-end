# Despliegue del modelo de rebalanceo de Ecobici

Modelo: gradient boosting con el perfil estacional calculado fuera de pliegue, registrado en MLflow con el `run_id` `e346287150e340eab48bbd6fc2940c8e` (experimento `ecobici-rebalanceo`, ver `modelado/experimentos_proyecto.ipynb`). Predice `y_salidas_prox_60m`: cuántas bicis van a salir de cada estación en la hora siguiente.

## Decisión: por lotes, un lote cada 15 minutos

El modelo se sirve **por lotes**: al cierre de cada franja de 15 minutos (00, 15, 30 y 45 de cada hora) un proceso programado predice las salidas de la hora siguiente para **las 682 estaciones a la vez** y deja el resultado en una tabla que lee el panel de operación. El lote tiene que estar listo **a más tardar 2 minutos después del cierre de la franja**.

No es un lote nocturno ni un servicio que responde petición por petición: es un lote pequeño y frecuente (un micro-lote), porque así es la decisión que habilita.

## Qué decisión habilita, quién la usa y cuánto puede esperar

* **La decisión:** a qué estaciones mandar un camión de rebalanceo antes de que se vacíen. Con la predicción y el inventario en vivo del feed GBFS se calcula el inventario proyectado para la hora siguiente; si cae bajo el 10 % de la capacidad (o sube sobre el 90 %), la estación entra en la lista de alertas.
* **Quién la usa:** el equipo de operación de Ecobici que despacha los camiones, desde un panel que se actualiza cada 15 minutos.
* **Cuánto puede esperar:** la predicción mira 60 minutos hacia adelante, y un camión necesita del orden de 20 a 30 minutos para cargar y llegar a la estación. Si el lote está listo 2 minutos después del cierre de la franja, al operador le quedan más de 25 minutos para decidir y despachar. **La latencia que importa son esos 2 minutos para el lote completo, no milisegundos por predicción.** Más tarde que eso, la alerta llega cuando la estación ya se vació.
* **Holgura medida:** el modelo predice 1.000 filas en unos 8 milisegundos en el Codespace (Semana 10, Sesión 2), así que las 682 estaciones toman milisegundos. El tiempo del lote lo pone leer los datos de la última franja, no el modelo.

## Cuántos casos hay que predecir y si se conocen de antemano

* **682 estaciones × 96 franjas al día = 65.472 predicciones diarias**, casi 2 millones al mes, en grupos de 682 cada 15 minutos.
* **Los casos se conocen de antemano:** son siempre las mismas 682 estaciones del catálogo, en franjas fijas. No hay un usuario que llegue con un caso nuevo, como el pasajero que escribe un destino en la app de taxis.
* **Pero las predicciones no se pueden calcular de antemano:** las features más importantes son las salidas de la franja que acaba de cerrar y de la hora previa (`salidas`, `salidas_ultima_hora`; la segunda tiene la correlación más alta con el objetivo, 0,686). Esos datos existen recién al cierre de cada franja, así que la predicción de las 8:15 no se puede hacer antes de las 8:15.

## Qué datos necesitan las features al predecir, y si están disponibles

| Feature | De dónde sale al predecir | ¿Disponible al cierre de la franja? |
|---|---|---|
| Calendario (`hora`, `dia_semana`, feriado, día laboral, hora pico, `franja_sin`/`franja_cos`) | La fecha y la hora del cierre | Sí, siempre |
| Atributos de la estación (ubicación, capacidad, tamaño, si es doble) | El catálogo de estaciones del warehouse | Sí; cambia muy rara vez |
| `perfil_estacional` | Una tabla calculada al entrenar y guardada **dentro del modelo** | Sí, no depende de datos nuevos |
| Salidas y llegadas de la franja, de la franja anterior, de la hora previa, de ayer y de la semana pasada | Conteo de viajes por estación y franja | **Supuesto de operación:** Ecobici publica los viajes una vez al mes, así que en operación estos conteos tienen que salir de los cambios de inventario del feed GBFS en vivo (una bici menos en la estación = una salida). Ayer y la semana pasada salen de la misma tabla de conteos ya guardada |
| Inventario en vivo (bicis y anclajes) | Feed GBFS, cada 2 minutos | Sí; no entra al modelo, se usa después para calcular la alerta |

El riesgo está en la fila del supuesto: si el feed GBFS deja de responder, el lote no tiene las salidas recientes. En ese caso el lote sigue corriendo con los rezagos faltantes (la preparación los imputa con la mediana) y su error se acerca al del perfil solo; eso se vigila en el monitoreo (Semanas 13 y 14).

## Qué se pierde con los patrones descartados

**En línea (un servicio que responde cada petición en el momento):**

* Ganaría poder preguntar por una estación en cualquier minuto, no solo al cierre de cada franja, y usar datos de hace 3 minutos en vez de los del último cierre.
* Ninguna de las dos cosas sirve aquí: las features están definidas por franjas de 15 minutos, así que preguntar a las 8:07 da la misma respuesta que a las 8:00, y el operador trabaja con el ciclo de 15 minutos del panel. A cambio, habría que mantener un servicio disponible todo el tiempo y que cada consulta calcule los rezagos al vuelo.
* Lo que **sí** se pierde al no tenerlo es la consulta puntual fuera de ciclo (por ejemplo, para probar qué predice el modelo si se cambia un dato). Para eso, en la Semana 12, Sesión 2 el modelo se empaqueta como servicio con una API: el proceso programado lo llama con las 682 filas cada 15 minutos, y la misma API responde una consulta puntual cuando haga falta. El patrón de uso sigue siendo por lotes.

**Un lote por noche (como las tarifas de los viajes reservados en la Semana 12, Sesión 1):**

* Se perdería justo la información reciente, que es lo que hace al modelo mejor que el promedio histórico. Sin las salidas de la última hora, la predicción se reduce al perfil estacional: en octubre de 2026, un MAE de 1,598 en vez de 1,429 (**12 % más error**) y un costo 3:1 de 3,180 en vez de 2,862. Además, un día con un evento (una marcha, una lluvia, un partido) no se vería hasta el día siguiente.

## Pruebas

`modelado/test_pipeline_proyecto.py` prueba la preparación con filas escritas a mano: que el objetivo y las columnas del futuro no entran al modelo, que la franja queda en un círculo, que el perfil da lo que se calcula a mano, que el perfil fuera de pliegue no usa el objetivo de la propia fila, que la división es por fecha y purga el 30 de septiembre, y que la preparación acepta estaciones y categorías que no vio al entrenar. GitHub Actions las corre en cada push (`.github/workflows/pruebas.yml`).
