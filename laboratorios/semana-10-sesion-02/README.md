# Semana 10, Sesión 2: Entrenamiento y comparación de modelos II: ¿ensamblaje, red neuronal simple o un LLM?

> Objetivo de la sesión: comparar, sobre el problema de tu proyecto, un modelo de ensamblaje, una red neuronal simple entrenada con una librería de alto nivel y un LLM usado vía prompting, y decidir cuál conviene según desempeño, costo y explicabilidad.

**Lectura previa de esta sesión:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

**Referencia de esta sesión:** [Neural network models, supervised (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/neural_networks_supervised.html).

## Requisitos antes de esta sesión

- Nada nuevo que instalar: la red neuronal es `MLPRegressor`, de scikit-learn.
- Acceso a un LLM de chat (ChatGPT, Claude, Gemini u otro; la versión gratuita alcanza), para el Ejercicio 2.
- La tabla de resultados de tu proyecto de la sesión pasada, y tu `pipeline_proyecto.py`.

Como la sesión pasada, los laboratorios son notebooks que importan la preparación de un script (`preparacion_taxis.py` en los Ejercicios 1 y 2, tu `pipeline_proyecto.py` en el 3).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿para qué tipo de datos y de problema conviene el aprendizaje automático clásico, y para cuál un LLM?**

>
> El aprendizaje automático clásico conviene para **datos estructurados**, como tablas con distancias, horarios y tarifas, especialmente en problemas de predicción numérica o clasificación.
>
> En cambio, los LLM son más adecuados para trabajar con **lenguaje natural y datos no estructurados**, como interpretar textos, responder preguntas o generar contenido.

**El artículo compara las dos opciones en datos, costo y explicabilidad. ¿Cuál de esas tres diferencias pesa más para tu proyecto?**
>
> Como trabajamos con datos tabulares, un modelo de ML clásico puede ofrecer buena precisión sin necesitar tantos recursos como un LLM. Además, resulta más sencillo evaluar sus predicciones numéricas.

## Pregunta de apertura

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

>
> Además del error de predicción, mediría el **tiempo de respuesta, el costo computacional, el consumo de recursos y la estabilidad de las predicciones**.
>
> Para una app de taxis, elegiría el modelo que tenga un buen equilibrio entre precisión, rapidez y costo. También consideraría la facilidad de implementación y mantenimiento, porque necesitamos estimar tarifas de manera confiable y en tiempo real.

## Ejercicio 1: una red neuronal frente al ensamblaje

Notebook: [`starter/ejercicio1_red_neuronal.ipynb`](./starter/ejercicio1_red_neuronal.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv). Ya entrena el gradient boosting de la sesión pasada con la misma preparación y la misma división, importadas de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Los 3 `TODO` son la red neuronal, cuántos parámetros aprendió y qué columnas usa más el ensamblaje. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** sin resolver, la red sale peor que el ensamblaje y aparece una advertencia `ConvergenceWarning`. ¿Qué crees que significa? ¿Qué esperas al dejarla entrenar hasta 1000 iteraciones?

>
> La advertencia `ConvergenceWarning` significa que la red neuronal alcanzó el límite de iteraciones sin terminar de converger. Al aumentar a 1000 iteraciones, espero que aprenda mejor los patrones y disminuya su error, aunque no está garantizado.
>
> Los resultados muestran que la red neuronal obtuvo un MAE de **1.1695 en prueba**, mejor que el **1.2754 del ensamblaje**.

**Respuesta 2 (TODO 2):** una capa oculta de 64 neuronas recibe las 25 columnas preparadas y entrega una tarifa. ¿Cuántos números tiene que aprender?

>
> La red neuronal necesita aprender **1729 parámetros**, entre pesos y sesgos.
>
> - Primera capa: (25 × 64) + 64 = 1664 parámetros.
> - Capa de salida: (64 × 1) + 1 = 65 parámetros.
> - **Total: 1729 parámetros.**
>
> Estos valores se ajustan durante el entrenamiento para aprender la relación entre las características del viaje y su tarifa.

**Respuesta 3 (TODO 3):** ¿qué columna esperas que el ensamblaje use más? Si la app le muestra al conductor por qué la tarifa estimada es 70 dólares, ¿cuál de los dos modelos te permite responder?

>
> Espero que el ensamblaje utilice principalmente `distancia_km`, porque la tarifa depende en gran parte de la distancia recorrida.
>
> Los resultados lo confirman: `distancia_km` tiene una importancia de **0.982386**. Para explicar una tarifa de 70 dólares, utilizaría el **ensamblaje**, porque permite identificar qué variables influyen más en las predicciones. Por ejemplo, `es_tarifa_fija` puede ayudar a explicar una tarifa fija entre JFK y Manhattan.
>
> Sin embargo, la importancia global no explica por sí sola una predicción individual.

**Lo que confirmó la salida, TODO por TODO:**

>
> - **TODO 1 - Comparación de modelos:**
>   - Gradient Boosting: MAE de **1.0705 en entrenamiento** y **1.2754 en prueba**. Tiempo: **0.283 segundos**.
>   - Red neuronal: MAE de **1.0882 en entrenamiento** y **1.1695 en prueba**. Tiempo: **2.246 segundos**.
>   - La red neuronal obtuvo menor error en prueba, pero tardó más en entrenar.
>
> - **TODO 2 - Parámetros de la red:**
>   - La red neuronal aprendió **1729 parámetros**, correspondientes a los pesos y sesgos de sus neuronas.
>
> - **TODO 3 - Tres columnas más importantes del ensamblaje:**
>   1. `numericas__distancia_km`: **0.982386**
>   2. `ya_listas__es_tarifa_fija`: **0.011997**
>   3. `ya_listas__es_hora_pico`: **0.002842**
>
> **Conclusión:** La red neuronal obtuvo el menor error en prueba y la menor brecha entre entrenamiento y prueba, mientras que Gradient Boosting fue más rápido y permite interpretar más fácilmente la importancia de las variables.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: tres soluciones sobre los mismos 20 viajes

Solo o en pareja. Notebook: [`starter/ejercicio2_tres_soluciones.ipynb`](./starter/ejercicio2_tres_soluciones.ipynb), sobre el mismo `viajes_features.csv`. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación.

1. Completa los `TODO` 1 a 3 y corre las celdas hasta la que escribe `prompt_llm.txt`: 30 viajes con su tarifa como ejemplos y 20 viajes sin tarifa.
2. Copia `prompt_llm.txt` completo en un LLM de chat. Guarda los 20 números que responda, uno por línea, en `respuestas_llm.txt`, en la carpeta `starter`.
3. Completa los pasos 4 y 5 y corre sus celdas y la de la comprobación hasta que todas digan `OK`. Los modelos ya están entrenados en el kernel: no hace falta volver a correr las celdas de arriba. Para el paso 5, busca el precio por millón de tokens de entrada del modelo que usaste en la página de precios de su proveedor.

**Respuesta 1:** ¿qué LLM usaste? Completa la tabla con los números de tu corrida.
>
> Utilicé **ChatGPT (LLM) modelo gpt-6.1-sol** para estimar las tarifas de los 20 viajes.
>
> | Modelo | MAE en 20 viajes | Tiempo de entrenamiento | Costo de 10 000 viajes al mes | ¿Puede explicar una predicción? |
> |---|---:|---:|---:|---|
> | Gradient Boosting | 0.8957 | 0.37 s | Bajo, depende del servidor | Sí, mediante importancia de variables |
> | Red neuronal | 0.9637 | 17.21 s | Bajo, depende del servidor | Más difícil de interpretar |
> | LLM | 4.0025 | No se entrenó | $0.7255 estimados | Sí, pero sus explicaciones pueden no ser confiables |
>
> **Conclusión:** Gradient Boosting obtuvo el menor error en los 20 viajes, mientras que el LLM tuvo el error más alto. Aunque el LLM no necesitó entrenamiento adicional, los modelos clásicos fueron más precisos para este problema de predicción numérica.

**Respuesta 2:** corre el mismo prompt otra vez, en una conversación nueva. ¿Te dio los mismos 20 números? ¿Qué problema le trae eso a una app que le cobra al pasajero?
>
> Si las predicciones cambian entre consultas, esto es un problema para la aplicación, porque un pasajero podría recibir tarifas diferentes para el mismo viaje. Esto afectaría la confianza y la consistencia del servicio.

**Respuesta 3:** busca en tus 20 respuestas la peor predicción del LLM. ¿Qué tiene de particular ese viaje? ¿Lo habría aprendido el ensamblaje con las 2380 filas de entrenamiento?
>
> Una predicción especialmente sospechosa es el viaje de **JFK Airport a JFK Airport**, con una distancia de apenas **1.01 km**, al que el LLM asignó una tarifa de **70 dólares**.
>
> Parece que el LLM generalizó incorrectamente la tarifa fija de JFK a Manhattan, aplicándola a un viaje dentro del aeropuerto.
> El ensamblaje, al entrenarse con **2380 viajes**, tiene más oportunidades de aprender las condiciones específicas de la tarifa fija. Sin embargo, para confirmar que este fue el peor error del LLM, debemos comparar las 20 predicciones con sus tarifas reales.

**Si terminas antes:** el error en los 20 viajes de muestra no es el mismo que en los 595 de prueba. ¿Por qué no se mide el LLM sobre los 595, y qué tan confiable es una comparación sobre 20?

>
> No se evalúa el LLM con los 595 viajes porque consultar tantos casos puede aumentar el costo y el tiempo de respuesta.
>
> Una comparación con solo **20 viajes es menos confiable**, porque la muestra es pequeña y algunos viajes atípicos pueden influir mucho en el error. Para comparar correctamente los modelos, sería mejor evaluarlos sobre el mismo conjunto de prueba y con más observaciones.

## Ejercicio 3: ¿qué solución conviene para tu proyecto?

Usa tu pipeline y la tabla de resultados de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: `comparar_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí tu preparación y tu división, y entrene el mejor ensamblaje de la sesión pasada y una red neuronal simple (`MLPRegressor` o `MLPClassifier`), y registre para cada uno la métrica de prueba, los segundos de entrenamiento y, para la red, la cantidad de parámetros.

### Entregable 2: la prueba del LLM

Elige 10 filas de tu conjunto de prueba y escribe un prompt con algunas filas de entrenamiento como ejemplos, como el de `prompt_llm.txt`. Pásalo a un LLM y registra su métrica sobre esas 10 filas, junto con la de tus dos modelos sobre las mismas 10. Si tu problema no se puede plantear así (por ejemplo, porque cada predicción necesita una historia larga), explica por qué; eso también es una respuesta.

### Entregable 3: la decisión

Una tabla con las tres opciones (métrica, costo, explicabilidad) y un párrafo que diga cuál usarías en tu proyecto y por qué, con los números de tu tabla.

> Notebook: [`psets/proyecto/modelado/comparar_proyecto.ipynb`](../../psets/proyecto/modelado/comparar_proyecto.ipynb). Prueba = octubre de 2026; las 10 filas del LLM son de octubre al azar, con 4 ejemplos de entrenamiento de la misma estación y hora para cada una.
>
> | Solución | MAE en octubre (101.595 filas) | MAE en las 10 filas | Costo 3:1 en octubre | Costo de entrenar | Costo de predecir | Explicabilidad |
> |---|---|---|---|---|---|---|
> | **Gradient boosting** | **1,443** | **0,966** | **2,895** | 37 s en el dev container | 7,8 ms cada 1.000 predicciones, en la misma máquina | Media-alta: importancia de cada columna (por permutación, como en el PSet 3) y la contribución del perfil y de las salidas recientes |
> | Red neuronal (64 neuronas, 2.113 parámetros) | 1,464 | 1,031 | 2,979 | 167 s (34 pasadas) | 1,7 ms cada 1.000 | Baja: 2.113 pesos sin significado directo |
> | LLM por prompting (`gpt-6.1-sol`) | sin medir (solo 10 filas) | 1,200 | sin medir | 0 s (no se entrena) | ~USD 253 al mes solo de entrada para casi 2 M de predicciones, más la espera de cada llamada | Aparente: puede escribir una explicación, pero no hay forma de comprobar que sea la razón real de su número |
 
> Usaría el **gradient boosting**. Es el más preciso en todo octubre (MAE 1,443 frente a 1,464 de la red) y el que menos cuesta en la métrica de negocio (2,895 frente a 2,979); entrena en 37 segundos, 4,5 veces más rápido que la red, y predecir las 682 estaciones cada 15 minutos le toma milisegundos. Además se puede auditar: se sabe qué columnas pesan en cada predicción. La red es más rápida para predecir (1,7 contra 7,8 ms cada 1.000), pero esa diferencia no importa cuando hay 682 predicciones cada 15 minutos, y no le gana en nada más.
>
> El LLM no es una opción para operar. En las 10 filas tuvo un MAE de 1,200, frente a 0,966 del gradient boosting y 1,031 de la red, y eso que le di 4 ejemplos de la misma estación a la misma hora para cada caso. Acertó los ceros de la madrugada, pero se pasó en las estaciones activas (8 bicis donde salieron 4, en la 152 a las 13:45; 4 donde salió 1, en la 301). Diez filas son muy pocas para medir una diferencia (una sola fila mueve el MAE en 0,4), pero aunque empatara habría que pagar unos USD 253 al mes, esperar cada respuesta, aceptar que el mismo prompt puede dar números distintos y dar una explicación que no se puede verificar. Ninguno de los dos modelos tiene esos problemas.

## Antes de la próxima sesión

**Lectura:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://towardsdatascience.com/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc/), Towards Data Science.

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

>
> Para descubrir por qué los errores son diferentes, compararía la **versión de los datos, el código, los hiperparámetros del modelo, el `random_state` y las versiones de las librerías** utilizadas.
>
> También verificaría que ambos hayan utilizado la misma división de entrenamiento y prueba y el mismo preprocesamiento. Registrar esta información permite reproducir los experimentos e identificar qué cambios provocaron las diferencias en los resultados.