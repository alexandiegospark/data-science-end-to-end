# Semana 11, Sesión 1: Gestión y trazabilidad de experimentos: eligiendo el modelo ganador con evidencia

> Objetivo de la sesión: registrar de forma trazable los parámetros, métricas y artefactos de las corridas de entrenamiento de las dos sesiones anteriores, y elegir el modelo final de tu proyecto con esa evidencia.

**Lectura previa de esta sesión:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://towardsdatascience.com/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc/), Towards Data Science.

**Referencia de esta sesión:** [ML Experiment Tracking (documentación oficial de MLflow)](https://mlflow.org/docs/latest/ml/tracking/).

## Requisitos antes de esta sesión

Hoy se agrega una herramienta: MLflow, que registra cada corrida de entrenamiento. Como en un equipo de datos, el registro vive en un servidor de seguimiento (tracking server), no en tu notebook: el Codespace levanta uno en el puerto 5050 cada vez que inicia, y los notebooks lo encuentran por la variable de entorno `MLFLOW_TRACKING_URI`.

Si tu Codespace se creó antes de esta sesión, sincroniza tu fork y reconstruye el contenedor (`Ctrl+Shift+P` o `Cmd+Shift+P` → "Codespaces: Rebuild Container"; en tu laptop, "Dev Containers: Rebuild Container"). Reconstruir instala MLflow y configura el servidor; tus archivos no se pierden. Al terminar, comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Las últimas líneas deben decir `mlflow, version 2.17.2` y `servidor de MLflow: responde en http://127.0.0.1:5050`. Si el servidor no responde (por ejemplo, después de detener y volver a abrir el Codespace sin que arranque), levántalo a mano con `bash .devcontainer/mlflow-server.sh`.

La interfaz de MLflow se abre desde la pestaña **Ports** de VS Code: el puerto 5050, "MLflow (Semana 11)", con el ícono del globo. Ahí ves cada experimento, sus corridas, y puedes compararlas lado a lado.

Los laboratorios de hoy son notebooks, como los de la Semana 10, y la preparación se importa de `preparacion_taxis.py`. El registro (la base de datos del servidor y los modelos guardados) queda en la carpeta `.mlflow/` de la raíz del repositorio, que no se sube (está en `.gitignore`): lo que entregas es el notebook y la tabla de corridas que exporta.

**Si trabajas en tu laptop sin el contenedor (Opción B del README):** instala con `pip install -r requirements.txt` y, en una terminal aparte desde la raíz de tu fork, levanta el mismo servidor con `mlflow server --backend-store-uri sqlite:///.mlflow/mlflow.db --artifacts-destination .mlflow/artefactos --port 5050`. Antes de abrir los notebooks, define la variable `MLFLOW_TRACKING_URI=http://127.0.0.1:5050`. Sin esa variable, MLflow guarda el registro en una carpeta `mlruns` al lado de cada notebook, sin servidor: los notebooks también funcionan, pero cada carpeta tiene su propio registro.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué tres cosas hay que versionar en un proyecto de machine learning, y con qué herramienta versiona el autor cada una?**

>
> Según el artículo, debemos versionar tres elementos:
>
> - **Código:** con Git, para registrar los cambios en los scripts.
> - **Datos:** con DVC, para controlar las diferentes versiones de los datasets.
> - **Modelos:** con MLflow, para guardar y comparar versiones de los modelos entrenados.
>
> Esto permite reproducir experimentos y recuperar versiones anteriores si algo falla.

**¿Por qué no alcanza con Git para versionar los datos?**

>
> Porque los datasets pueden ser muy grandes y cambiar constantemente. Git está diseñado principalmente para controlar archivos de código, por lo que almacenar muchas versiones de datos pesados resulta poco eficiente.
>
> Por eso utilizamos **DVC**, que permite gestionar versiones de los datos sin guardar todos los archivos pesados directamente en Git.

## Pregunta de apertura

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

>
> Para identificar por qué los errores son diferentes, compararía la **versión de los datos, el código, los hiperparámetros, el `random_state` y las versiones de las librerías**.
>
> También verificaría que ambos compañeros hayan utilizado la misma división de entrenamiento y prueba, el mismo preprocesamiento y la misma métrica de evaluación.
>
> Con **MLflow** podemos registrar esta información y comparar las corridas para identificar qué provocó las diferencias.

## Ejercicio 1: registrar cada corrida con MLflow

Notebook: [`starter/ejercicio1_registrar_corridas.ipynb`](./starter/ejercicio1_registrar_corridas.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Entrena el bosque y el gradient boosting de la Semana 10, y después la corrida de un compañero. Los 4 `TODO` son el registro. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (antes de los TODO):** sin resolver, el notebook entrena los tres modelos e imprime sus errores. ¿Cuál de los dos gradient boosting tiene razón? ¿Qué parte de la salida te permite saberlo, y qué parte no?

>
> Ambos Gradient Boosting tienen razón, porque fueron evaluados con diferentes divisiones de los datos. Uno obtuvo un MAE de **1.2754** y el otro de **1.1867**.
>
> La salida muestra los errores y la semilla de división, pero por sí sola no permite identificar todos los detalles de cada experimento ni garantizar su reproducibilidad.

**Respuesta 2 (TODO 2 y 3):** de todo lo que se puede registrar de una corrida, ¿qué crees que explica la diferencia entre los dos gradient boosting? ¿Qué parámetro esperas ver distinto en la tabla del paso 5?

>
> La diferencia se debe principalmente a la **semilla utilizada para dividir los datos**, porque cambia qué viajes se utilizan para entrenamiento y prueba.
>
> En la tabla de MLflow espero encontrar diferentes valores de `semilla_division`: **42 y 7**. Los demás parámetros del modelo, como `n_estimators=100`, y la huella del dataset son iguales.

**Respuesta 3 (TODO 4):** el registro ya tiene los parámetros y las métricas. ¿Para qué guardar además el modelo entrenado?

>
> Guardar el modelo entrenado permite reutilizarlo para realizar nuevas predicciones sin tener que entrenarlo otra vez.
>
> Además, permite recuperar exactamente el modelo de una corrida, compararlo con otras versiones y utilizarlo posteriormente en producción.

**Lo que mostró la tabla del paso 5:**

>
> - **Bosque aleatorio:** MAE en prueba de **1.3016**, semilla de división **42** y huella de datos `cc636c7813cf`.
>
> - **Gradient Boosting (semilla 42):** MAE en prueba de **1.2754**, semilla de división **42** y huella de datos `cc636c7813cf`.
>
> - **Gradient Boosting (semilla 7):** MAE en prueba de **1.1867**, semilla de división **7** y huella de datos `cc636c7813cf`.
>
> **Conclusión:** Los dos Gradient Boosting utilizaron el mismo dataset y los mismos hiperparámetros, pero diferentes divisiones de entrenamiento y prueba. MLflow permitió identificar esta diferencia y comparar las corridas de manera reproducible.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: comparar con evidencia y elegir

Solo o en pareja. Notebook: [`starter/ejercicio2_comparar_y_elegir.ipynb`](./starter/ejercicio2_comparar_y_elegir.ipynb), sobre el mismo `viajes_features.csv`. Mismo esqueleto del Ejercicio 1, con los cinco modelos de la Semana 10 en un experimento propio. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué modelo quedó primero en el registro, y por cuánto le gana al segundo?

>
> El modelo ganador fue la **red neuronal**, con un MAE en prueba de **1.1695**, seguida de Gradient Boosting con **1.2754**.
>
> La red neuronal obtuvo un error **0.1059 menor**, aproximadamente un **8.3% de mejora** respecto al segundo modelo.

**Respuesta 2:** el paso 5 carga el modelo ganador desde el registro y vuelve a calcular su error. ¿Qué te garantiza que coincida con el número registrado? ¿Qué no te garantiza sobre ese modelo?

>
> El error coincide porque MLflow permite recuperar el mismo modelo entrenado y evaluarlo nuevamente con los mismos datos de prueba. El MAE registrado y reproducido fue **1.169505**.
>
> Sin embargo, esto no garantiza que el modelo funcione igual de bien con datos nuevos, que no tenga sesgos o que sus predicciones sean siempre confiables en producción.

**Respuesta 3:** si mañana alguien cambia una fila de `viajes_features.csv` y vuelve a entrenar, ¿cómo lo notarías mirando solo el registro?

>
> Lo identificaría comparando la **huella de los datos (`huella_datos`)** registrada en MLflow. Si alguien modifica una fila del CSV, la huella debería cambiar, indicando que se utilizó una versión diferente del dataset.
>
> Esto permite detectar cambios en los datos y comprobar si los experimentos se realizaron con la misma información.

**Si terminas antes:** abre la interfaz de MLflow (pestaña **Ports**, puerto 5050), entra al experimento `tarifa-taxis-comparacion`, selecciona las cinco corridas y compáralas lado a lado con **Compare**. Además del error, ¿qué te dice el registro de la red neuronal que no te diría una tabla escrita a mano?

>
> MLflow permite conocer información adicional de la red neuronal, como sus **hiperparámetros, tiempo de entrenamiento, identificador de corrida (`run_id`), fecha de ejecución y modelo guardado**.
>
> A diferencia de una tabla escrita a mano, MLflow permite recuperar el modelo, comparar experimentos y verificar los resultados sin depender únicamente de los valores anotados.

> **Conclusión**
>
> La red neuronal fue seleccionada como modelo ganador por obtener el menor error en prueba (**1.1695**). MLflow permitió guardar el modelo, identificar su corrida y reproducir exactamente su resultado.

## Ejercicio 3: el registro de tu proyecto

Usa tu `pipeline_proyecto.py` y los modelos que entrenaste en las dos sesiones de la Semana 10. Esta vez no hay plantilla.

### Entregable 1: `experimentos_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí la preparación y la división y registre en MLflow, en un experimento con el nombre de tu proyecto, una corrida por cada modelo de la Semana 10 (línea base, modelo lineal, ensamblaje, red neuronal). Cada corrida registra:

- Los hiperparámetros del modelo.
- Cómo se dividieron los datos (la semilla, o la fecha de corte si divides por fecha) y la huella del archivo de datos.
- La métrica de tu proyecto en entrenamiento y en prueba, y los segundos de entrenamiento.
- El pipeline entrenado, como artefacto.

Al final, el notebook marca la corrida que eliges como final (`candidato` = `final`), carga su modelo desde el registro y comprueba que reproduce la métrica registrada.

### Entregable 2: `corridas_proyecto.csv`

La tabla de corridas de tu experimento, exportada con `mlflow.search_runs(...).to_csv("corridas_proyecto.csv", index=False)` desde el mismo notebook. Antes de hacer commit, borra las corridas de prueba del experimento de tu proyecto (en la interfaz de MLflow: selecciónalas y **Delete**), reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa.

### Entregable 3: la decisión

**¿Qué modelo elegiste como final? Escribe su `run_id` y los números del registro que sostienen la decisión.**

_(tu respuesta)_

**Si otra persona clona tu repositorio, ¿qué necesita para obtener exactamente el mismo número? ¿Qué de eso quedó registrado en MLflow y qué no?**

_(tu respuesta)_

## Antes de la próxima sesión

**Lectura:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://towardsdatascience.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), Towards Data Science.

Hoy elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

>
> El error podría cambiar si utilizamos otra división de los datos, porque el modelo se entrenaría y evaluaría con viajes diferentes.
>
> Esto ya lo observamos en MLflow con Gradient Boosting: usando la semilla **42**, el MAE fue **1.2754**, mientras que con la semilla **7** fue **1.1867**, una diferencia de **0.0887**.
>
> Esto demuestra que el error depende también de la división de los datos. Por eso, sería conveniente evaluar el modelo con varias divisiones para comprobar qué tan estables son sus resultados.
