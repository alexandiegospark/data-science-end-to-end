# Semana 8, Sesión 2: Exploración y visualización de datos

> Objetivo de la sesión: explorar el dataset de tu proyecto con estadística descriptiva y visualizaciones para identificar patrones, outliers y supuestos que romperían un modelo antes de entrenarlo.

**Lectura previa de esta sesión:** ["A Data Scientist's Essential Guide to Exploratory Data Analysis"](https://towardsdatascience.com/a-data-scientists-essential-guide-to-exploratory-data-analysis-25637eee0cf6/), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 1 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

pandas y matplotlib ya vienen en el Codespace. En tu laptop, instálalos con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import matplotlib; print(matplotlib.__version__)"
```

Los laboratorios de hoy son notebooks de Jupyter, como el diagnóstico de la Semana 4: cada gráfico aparece debajo de la celda que lo dibuja. Una exploración se lee para decidir qué hacer con los datos; por eso va en un notebook y no en un script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué preguntas responde la exploración de datos antes de entrenar cualquier modelo?**

> La exploración permite conocer cómo están distribuidos los datos, si existen valores faltantes, errores o valores atípicos, y qué relaciones hay entre las variables. Esto ayuda a identificar problemas que podrían afectar al modelo antes de entrenarlo.

**El artículo distingue la exploración de una sola variable de la exploración de la relación entre dos. ¿Qué herramienta propone para cada una?**

> Para analizar una sola variable se utilizan histogramas o gráficos de barras, dependiendo del tipo de dato. Para estudiar la relación entre dos variables numéricas se utilizan gráficos de dispersión y correlaciones.

## Pregunta de apertura

Entrenas un modelo que predice la tarifa de un viaje en taxi. Sin que lo sepas, 15 de los 3000 viajes tienen una tarifa de 999.99 por un error de captura. ¿Qué le pasa al modelo? ¿Lo notarías mirando solo su resultado final?

> Estos errores pueden distorsionar el entrenamiento, porque el modelo podría aprender patrones incorrectos y generar predicciones poco precisas. Si únicamente reviso la métrica final, podría notar un error elevado, pero no necesariamente identificaría su causa. Por eso es importante explorar y limpiar los datos antes de entrenar.

## Ejercicio 1: resumen, distribución y atípicos

Notebook: [`starter/ejercicio1_explorar.ipynb`](./starter/ejercicio1_explorar.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv): 3000 viajes en taxi de Nueva York, con fecha y hora de inicio, zona de origen y de destino, distancia, duración, pasajeros, método de pago, tarifa y propina. Ya lee el archivo y arma los gráficos; faltan 4 `TODO`. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1), antes de ver la solución:** en `describe()`, ¿qué dos valores de la tabla te harían sospechar de un error sin necesidad de graficar nada?

> El valor máximo de la tarifa (999.99), porque es demasiado alto para un viaje normal, y el valor mínimo de la duración, si es negativo, porque un viaje no puede tener una duración menor a cero.

**Respuesta 2 (TODO 2):** mira el histograma después del TODO 2. ¿Por qué casi todo el histograma queda comprimido a la izquierda?

> Porque existen tarifas extremadamente altas, como 999.99, que amplían mucho el eje X. Esto provoca que la mayoría de las tarifas normales queden concentradas a la izquierda y sea difícil observar su distribución.

**Respuesta 3 (TODO 3 y 4):** la regla del IQR marca más de 300 viajes con tarifa atípica. ¿Esperas que todos sean errores? ¿Cómo lo averiguarías?

> No necesariamente. Un valor atípico puede representar un viaje largo o una tarifa especial. Para comprobarlo, revisaría la distancia, duración y zona del viaje. También buscaría valores que se repiten demasiado, como 70.00, y errores evidentes como 999.99.

**Lo que confirmó la salida, TODO por TODO:**

> **TODO 1:** Se identificó una tarifa máxima de 999.99, que corresponde a un error de captura. También se deben revisar las duraciones negativas.

> **TODO 2:** El histograma mostró que las tarifas extremas comprimen la mayoría de los datos hacia la izquierda.

> **TODO 3:** El método IQR identificó más de 300 viajes atípicos. Entre las tarifas más frecuentes aparecen 70.00 (302 viajes), 999.99 (15 viajes) y 63.36 (1 viaje).

> **TODO 4:** Se confirmaron 15 registros con tarifa de 999.99 y 302 registros con tarifa exacta de 70.00. Esto demuestra que no todos los valores atípicos representan errores.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: relaciones entre variables

Solo o en pareja. Notebook: [`starter/ejercicio2_relaciones.ipynb`](./starter/ejercicio2_relaciones.ipynb), sobre el mismo `viajes_taxi.csv`. Quita solo los errores que el Ejercicio 1 ya confirmó y completa los 5 `TODO`: dispersión de distancia contra tarifa, propina por método de pago, correlaciones con la tarifa, y pasajeros vacíos o en 0. La última celda imprime una comprobación por TODO: completa los 5 hasta que todas digan `OK`.

**Hallazgo 1: qué muestra el gráfico de distancia contra tarifa, además de la tendencia general.**

> El gráfico muestra una relación positiva entre la distancia y la tarifa: mientras más largo es el viaje, mayor suele ser el costo. Sin embargo, se observa una línea horizontal en $70, correspondiente a 302 viajes identificados anteriormente, lo que sugiere una posible tarifa fija. También aparecen viajes con distancia de 0 km que deberían revisarse para identificar posibles errores de registro.

**Hallazgo 2: qué pasa con la propina según el método de pago, y si crees que describe a los pasajeros o al sistema que registra los datos.**

> Los 888 viajes pagados en efectivo registran una propina promedio de $0, mientras que los 2027 viajes con tarjeta tienen un promedio de $4.73 y ninguno registra propina cero. Considero que esto refleja principalmente cómo el sistema registra las propinas, ya que las entregadas en efectivo podrían no estar contabilizadas, y no necesariamente que los pasajeros no dejen propina.

**Hallazgo 3: la duración tiene una correlación con la tarifa tan alta como la distancia. Si el modelo tiene que estimar la tarifa en el momento en que alguien pide el taxi, ¿puede usar la duración?**

> La distancia tiene una correlación de 0.9602 con la tarifa y la duración de 0.9559, ambas muy fuertes. Sin embargo, no utilizaría la duración real porque todavía no se conoce al solicitar el taxi, lo que generaría fuga de información (data leakage). En su lugar, podría usar una duración estimada a partir de la distancia y las condiciones del tráfico.

## Ejercicio 3: explora el dataset de tu proyecto

Usa el archivo que tu pipeline de la Semana 7 deja listo para modelar. Copia la plantilla [`plantilla-eda/explorar_proyecto.ipynb`](./plantilla-eda/explorar_proyecto.ipynb) a `psets/proyecto/modelado/`: el notebook es tu entregable, con el código, lo que mostró y lo que concluyes en el mismo lugar.

### Paso 1: resumen y variable objetivo (5 minutos)

Reemplaza la ruta del archivo y el nombre de la columna que tu modelo va a predecir. Corre los pasos 1 a 3: filas, columnas, faltantes por columna, la distribución del objetivo y cuántos atípicos marca el IQR.

### Paso 2: relaciones (10 minutos)

Completa el paso 4: la relación entre tu objetivo y la variable que esperas que más influya.

### Paso 3: tres hallazgos que afectarían el modelado (10 minutos)

En el paso 5 del notebook, para cada hallazgo: una celda de código con el número o el gráfico que lo confirma, y debajo, en la celda de texto, qué encontraste y qué cambia en el modelo por su causa (una fila que quitas, una columna que no puedes usar, una variable que hay que transformar). Antes de hacer commit, reinicia el kernel y corre todo.

**Ruta de tu notebook de exploración en tu fork:**

> [`psets/proyecto/modelado/explorar_proyecto.ipynb`](../../psets/proyecto/modelado/explorar_proyecto.ipynb), sobre una muestra del 5 % de las filas de cada día de la OBT de Ecobici (`psets/proyecto/data/processed/obt_muestra.parquet`, generada con [`psets/proyecto/warehouse/exportar_obt.py`](../../psets/proyecto/warehouse/exportar_obt.py)).

## Antes de la próxima sesión

**Lectura:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

La tarifa fija de JFK y la hora del día no existen como columnas del dataset de taxis. ¿Cómo le darías esa información a un modelo?

_(tu respuesta)_
