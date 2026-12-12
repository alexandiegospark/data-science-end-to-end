# Semana 9, Sesión 1: Ingeniería de características: principios aplicados

> Objetivo de la sesión: explicar por qué una misma variable cruda puede necesitar codificaciones distintas según el modelo que la consuma, y diseñar al menos dos features derivadas para el dataset de tu proyecto.

**Lectura previa de esta sesión:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen (O'Reilly, 2022), Capítulo 5: Feature Engineering.

## Requisitos antes de esta sesión

pandas y matplotlib, de la sesión pasada. numpy se instala junto con pandas; verifica con:

```
python3 -c "import numpy; print(numpy.__version__)"
```

Ten a mano tu notebook de exploración de la Semana 8, Sesión 2: las features de hoy salen de tus 3 hallazgos.

Los laboratorios de hoy siguen siendo notebooks: diseñar una feature es probar varias ideas y mirar cuál aporta. La próxima sesión, las features que se queden pasan a un script, que es lo que corre en producción.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué diferencia a una feature que tiene sentido de negocio de una que solo mejora una métrica?**

>
> Una feature con sentido de negocio representa un comportamiento o patrón real que podemos explicar y relacionar con el problema. En cambio, una que solo mejora una métrica puede aumentar la precisión del modelo sin aportar una explicación clara. Lo ideal es que la variable sea útil para predecir y también tenga una interpretación lógica.

**Elige uno de los ejemplos del artículo: ¿qué conocimiento del negocio traduce a una columna, y cómo?**

>
> El artículo menciona el porcentaje de compras en línea de un cliente. Dos clientes pueden tener 5 compras en línea, pero si uno realizó 100 compras en total y el otro solo 5, su comportamiento es diferente.
>
> Para representar esto, se crea una columna `porcentaje_compras_online`, dividiendo las compras en línea para el total de compras. Así, obtenemos 5% y 100%, lo que permite al modelo comprender mejor el comportamiento de cada cliente.

## Pregunta de apertura

La exploración encontró dos patrones que no existen como columnas: la tarifa fija entre JFK y Manhattan, y viajes que cuestan más por kilómetro a ciertas horas. El modelo solo ve columnas. ¿Cómo le das esa información?

>
> - `es_tarifa_fija`: identifica con 1 los viajes entre JFK y Manhattan que cumplen las condiciones de tarifa fija, y con 0 los demás.
> - `es_hora_pico`: identifica con 1 los viajes realizados en horarios de mayor congestión de lunes a viernes, y con 0 los demás.
>
> De esta manera, transformamos el conocimiento del negocio en variables numéricas que el modelo puede utilizar para aprender patrones y mejorar sus predicciones.

## Ejercicio 1: features de fecha y hora

Notebook: [`starter/ejercicio1_features_tiempo.ipynb`](./starter/ejercicio1_features_tiempo.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv), el mismo dataset de la sesión pasada. Ya quita los errores confirmados, convierte `fecha_hora_inicio` y compara la tarifa por kilómetro según la hora pico; faltan 4 `TODO`: hora, día de la semana, fin de semana, hora pico y la hora como ciclo. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 4), antes de ver la solución:** si dejas la hora como un número del 0 al 23, ¿qué tan lejos queda la hora 23 de la hora 0 para un modelo que mide distancias entre números? ¿Y en el reloj?

> Si dejamos la hora como un número, la distancia entre las 23 y las 0 es de 23 horas. Sin embargo, en el reloj solo están separadas por 1 hora. Por eso, usamos seno y coseno para representar la hora como un ciclo.


**Respuesta 2 (TODO 3):** sin el TODO 3, el Paso 4 muestra un solo grupo. Con la hora pico construida, ¿esperas que la tarifa por kilómetro sea más alta o más baja en hora pico? ¿Por qué, si la tarifa depende de la distancia y de la duración?

> Espero que la tarifa por kilómetro sea más alta en hora pico, porque hay mayor tráfico y los viajes pueden durar más tiempo, aunque recorran la misma distancia.

**Respuesta 3:** la duración del viaje no existe al pedir el taxi, pero la hora sí. ¿Qué parte de lo que la duración le diría al modelo puede traer `es_hora_pico`?

> La variable `es_hora_pico` puede ayudar al modelo a anticipar parte del efecto del tráfico sobre la duración del viaje. Aunque todavía no conocemos su duración, podemos estimar si habrá mayor congestión según la hora.

**Lo que confirmó la salida, TODO por TODO:**

> - **TODO 1:** Se obtuvo la hora (0–23) y el día de la semana (0–6).
> - **TODO 2:** Se identificaron los fines de semana.
> - **TODO 3:** La mediana de la tarifa por kilómetro fue de **3.22 fuera de hora pico** y **3.52 en hora pico**. Esto confirma que la tarifa por kilómetro es mayor durante las horas pico.
> - **TODO 4:** Se representó la hora como un ciclo utilizando seno y coseno.
>
> **Distancias del Paso 5:**
>
> - **23 y 0:** distancia numérica = 23; distancia cíclica ≈ 0.26.
> - **11 y 12:** distancia numérica = 1; distancia cíclica ≈ 0.26.
>
> Esto demuestra que la representación cíclica reconoce la cercanía entre horas consecutivas, incluso cuando cambia el día.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: zona, codificación y disponibilidad

Solo o en pareja. Notebook: [`starter/ejercicio2_features_zona.ipynb`](./starter/ejercicio2_features_zona.ipynb), sobre el mismo `viajes_taxi.csv`. Completa los 4 `TODO`. La última celda imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántos viajes tienen `es_tarifa_fija` en 1, y qué tarifa mínima y máxima tienen? ¿Qué te dice eso sobre lo que un modelo lineal puede aprender con esta columna?

> Hay **300 viajes con tarifa fija**, todos con una tarifa mínima y máxima de **70.0**. Esto indica que un modelo lineal puede aprender que los viajes con `es_tarifa_fija = 1` tienen una tarifa constante, independientemente de otras características.

**Respuesta 2:** ¿cuántas columnas crea one-hot para la zona de origen, y cuántas la codificación ordinal? Si el modelo es una regresión lineal, ¿cuál de las dos usarías, y por qué la otra le da información falsa?

>
> One-Hot Encoding crea **8 columnas**, una por cada zona de origen, mientras que la codificación ordinal crea **1 columna**.
>
> Para una regresión lineal utilizaría **One-Hot Encoding**, porque permite identificar cada zona sin establecer un orden. En cambio, la codificación ordinal asigna números del 0 al 7, haciendo que el modelo interprete una relación numérica entre zonas que realmente no existe.

**Respuesta 3:** ¿qué columnas del dataset no existen al pedir el taxi? ¿Qué pasaría con el modelo si las usaras para entrenar?

>
> Las columnas que no están disponibles al solicitar el taxi son `duracion_min`, `metodo_pago`, `tarifa` y `propina`.
>
> Si las utilizamos para entrenar un modelo que predice la tarifa, provocaríamos **fuga de datos (data leakage)**, porque el modelo aprendería utilizando información que solo se conoce después del viaje. Esto produciría resultados aparentemente buenos durante el entrenamiento, pero poco confiables al realizar predicciones reales.

## Ejercicio 3: dos features para tu proyecto

Usa el mismo archivo de tu exploración de la Semana 8 y copia la plantilla [`plantilla-features/features_proyecto.ipynb`](./plantilla-features/features_proyecto.ipynb) a `psets/proyecto/modelado/`, al lado de tu notebook de exploración. Todo lo que pide este ejercicio queda en el notebook: el código de cada feature, la evidencia y la justificación en las celdas de texto.

### Paso 1: el momento de la predicción (5 minutos)

En la primera celda de texto, escribe qué predice tu modelo y en qué momento: qué información existe en ese instante y cuál todavía no.

### Paso 2: construye las 2 features (15 minutos)

Crea 2 columnas nuevas, derivadas de las existentes, cada una en su celda y con su evidencia (una correlación, una diferencia de promedios). Al menos una tiene que salir de uno de tus hallazgos de la exploración. Si pruebas una idea que no aporta, deja la celda y escribe por qué la descartas: también es evidencia.

### Paso 3: justifica cada feature (5 minutos)

Debajo de cada feature: de qué hallazgo o conocimiento del dominio sale, qué evidencia muestra que aporta, y por qué existe en el momento de predecir. Si alguna es categórica, di qué codificación usarías según el modelo que planeas entrenar. Antes de hacer commit, reinicia el kernel y corre todo.

**Ruta de tu notebook de features en tu fork:**

> [`psets/proyecto/modelado/features_proyecto.ipynb`](../../psets/proyecto/modelado/features_proyecto.ipynb): `perfil_estacional` (demanda típica de la estación a esa hora, ajustada solo con meses anteriores) y `franja_sin`/`franja_cos` (la hora como círculo), más `salidas_recientes_75m` como idea probada y descartada.

## Antes de la próxima sesión

**Lectura:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

Para escalar la distancia antes de entrenar, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

> La media y la desviación estándar deben calcularse **solo con los datos de entrenamiento**. Si utilizamos todos los viajes, estaríamos incluyendo información del conjunto de prueba, provocando **fuga de datos (data leakage)**.
>
> Esto puede hacer que el modelo obtenga resultados aparentemente mejores, pero poco confiables al predecir datos nuevos. Por eso, primero dividimos los datos y después escalamos utilizando únicamente las estadísticas del entrenamiento.
