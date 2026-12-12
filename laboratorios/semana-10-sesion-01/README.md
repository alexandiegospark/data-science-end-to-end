# Semana 10, Sesión 1: Entrenamiento y comparación de modelos I: línea base y ensamblajes

> Objetivo de la sesión: entrenar un modelo de línea base y un modelo de ensamblaje sobre los datos preparados de tu proyecto, y aplicar regularización cuando el modelo se sobreajusta, sin derivar la matemática del descenso de gradiente.

**Lectura previa de esta sesión:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

**Referencia de esta sesión:** [Ensemble methods (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/ensemble.html).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn, que ya usaste la sesión pasada. Ten a mano el script `pipeline_proyecto.py` de tu proyecto, de la Semana 9, Sesión 2.

Los laboratorios de hoy son notebooks: entrenar y comparar modelos es experimentar, y en un notebook vuelves a correr solo el modelo que cambiaste, sin reentrenar los demás. La preparación no se copia en el notebook: se importa del script, para que todos los modelos usen exactamente la misma.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es un ensamblaje, y en qué se diferencian bagging y boosting en la forma de combinar sus modelos?**

>
> Un ensamblaje (ensemble) combina varios modelos para obtener predicciones más precisas y estables.
>
> - **Bagging:** entrena varios modelos de manera independiente, utilizando diferentes muestras de los datos, y combina sus predicciones mediante un promedio o votación.
> - **Boosting:** entrena modelos de forma secuencial, donde cada nuevo modelo intenta corregir los errores de los anteriores.


**¿Por qué un promedio de muchos árboles puede equivocarse menos que el mejor de esos árboles por separado?**

>
> Porque cada árbol puede cometer errores diferentes. Al promediar sus predicciones, algunos errores se compensan, reduciendo la variabilidad y obteniendo resultados más estables. Esto funciona especialmente bien cuando los errores de los árboles no están muy correlacionados.

## Pregunta de apertura

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

>
> El modelo está presentando **sobreajuste (overfitting)**, porque aprende demasiado bien los datos de entrenamiento, incluyendo el ruido, pero tiene dificultades para generalizar a datos nuevos.
>
> Por eso, obtiene un error bajo en entrenamiento y un error mucho mayor en prueba.

## Ejercicio 1: línea base, un árbol y un bosque

Notebook: [`starter/ejercicio1_linea_base_y_ensamblaje.ipynb`](./starter/ejercicio1_linea_base_y_ensamblaje.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), el mismo de la sesión pasada. La preparación de la Semana 9 está en [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py) y el notebook la importa. Ya trae una función `evaluar` que entrena cada modelo, mide el error absoluto medio en entrenamiento y en prueba, y lo registra en una tabla. Los 4 `TODO` son los modelos, cada uno en su celda. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** la línea base predice siempre la mediana de la tarifa. ¿Cuánto esperas que se equivoque en promedio? ¿Para qué sirve un modelo que no usa ninguna columna?

>
> Espero que la línea base tenga un error relativamente alto, porque predice siempre la misma tarifa sin considerar las características de cada viaje.
>
> El MAE obtenido en prueba fue de **12.5308**. Este modelo sirve como punto de referencia para comprobar si los modelos más complejos realmente mejoran las predicciones.

**Respuesta 2 (TODO 2):** un árbol sin límite puede seguir partiendo los datos hasta dejar un viaje por hoja. ¿Qué error esperas en entrenamiento, y qué esperas en prueba?

>
> Un árbol sin límite puede memorizar casi todos los viajes de entrenamiento, por lo que espero un error cercano a cero. Sin embargo, en prueba el error será mayor porque puede presentar sobreajuste.
>
> Los resultados lo confirman: **MAE de 0.0029 en entrenamiento** y **1.7017 en prueba**, con una brecha de **1.6988**.

**Respuesta 3 (TODO 3 y 4):** ¿qué esperas que pase con la brecha entre entrenamiento y prueba al limitar la profundidad? ¿Y con 200 árboles promediados?

>
> Al limitar la profundidad del árbol, espero que disminuya el sobreajuste y se reduzca la brecha entre entrenamiento y prueba. Con 200 árboles promediados, espero predicciones más estables y una mejor capacidad de generalización.
>
> Los resultados muestran que el árbol con `max_depth=8` tuvo la menor brecha (**0.2630**) y el menor error en prueba (**1.2728**). El bosque aleatorio obtuvo un MAE de **1.3016** y una brecha de **0.8276**.
>
> **Conclusión:** El árbol limitado generalizó mejor en este ejercicio, mientras que el bosque aleatorio también logró un buen resultado, aunque necesitó más tiempo de entrenamiento.

**Lo que confirmó la tabla, TODO por TODO:**

>
> - **TODO 1 - Línea base:** MAE de **13.1998** en entrenamiento y **12.5308** en prueba, con una brecha de **-0.6690**.
>
> - **TODO 2 - Árbol sin límite:** MAE de **0.0029** en entrenamiento y **1.7017** en prueba, con una brecha de **1.6988**. Esto evidencia sobreajuste.
>
> - **TODO 3 - Árbol con max_depth=8:** MAE de **1.0098** en entrenamiento y **1.2728** en prueba, con una brecha de **0.2630**. Fue el modelo con menor error en prueba y menor brecha.
>
> - **TODO 4 - Bosque aleatorio:** MAE de **0.4739** en entrenamiento y **1.3016** en prueba, con una brecha de **0.8276**. Mejoró respecto al árbol sin límite, aunque presentó mayor brecha que el árbol limitado.
>
> **Conclusión:** El árbol con profundidad máxima de 8 obtuvo el mejor resultado en prueba, demostrando que un modelo más complejo no siempre predice mejor.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: regularizar una regresión que se sobreajusta

Solo o en pareja. Notebook: [`starter/ejercicio2_regularizacion.ipynb`](./starter/ejercicio2_regularizacion.ipynb), sobre el mismo `viajes_features.csv` y con la misma preparación importada. Mismo esqueleto del Ejercicio 1; `evaluar` acepta además `grado_interacciones=3`, que agrega como columnas todos los productos entre columnas hasta grado 3. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántas columnas recibe la regresión con interacciones de grado 3, y cuántas filas de entrenamiento hay? ¿Qué tiene que ver esa comparación con el error en prueba que obtuviste?

>
> La regresión de grado 3 genera muchas columnas al combinar las variables mediante interacciones. Hay **2380 filas de entrenamiento**, pero no se muestra el número exacto de columnas generadas.
>
> Al tener demasiadas variables e interacciones, el modelo puede sobreajustarse. Esto explica que tenga un MAE de **0.9112 en entrenamiento**, pero un error extremadamente alto de **3,064,373,000 en prueba**.

**Respuesta 2:** ¿qué cambió entre `lineal grado 3` y `ridge grado 3` en el error de entrenamiento, y qué cambió en el de prueba? ¿Por qué Ridge empeora un poco en entrenamiento?

>
> Al utilizar Ridge, el MAE de entrenamiento aumentó de **0.9112 a 1.0272**, mientras que el MAE de prueba disminuyó considerablemente, de **3,064,373,000 a 1.3209**.
>
> Ridge empeora un poco el entrenamiento porque penaliza los coeficientes demasiado grandes, evitando que el modelo se ajuste excesivamente a los datos. Esto permite mejorar su capacidad de generalización.


**Respuesta 3:** ¿qué modelo quedó mejor en prueba? ¿Cuánto mejor que la línea base?

>
> El mejor modelo en prueba fue **Gradient Boosting**, con un MAE de **1.2754**, frente al **12.5308** de la línea base.
>
> Esto representa una reducción del error de aproximadamente **89.8%**, demostrando que Gradient Boosting logra predicciones mucho más precisas.

**Si terminas antes:** la brecha de la línea base es negativa (se equivoca menos en prueba que en entrenamiento). ¿Cómo puede pasar eso con un modelo que no aprende nada?

>
> La brecha negativa de la línea base ocurre porque los viajes del conjunto de prueba pueden ser más fáciles de predecir o tener tarifas menos variables que los de entrenamiento.
>
> Aunque el modelo siempre predice una tarifa constante, el error depende de los valores reales de cada conjunto. Por eso, puede equivocarse menos en prueba sin que exista fuga de datos.

## Ejercicio 3: los primeros modelos de tu proyecto

Usa tu pipeline de la Semana 9, Sesión 2, con la misma división de entrenamiento y prueba. Esta vez no hay plantilla: escribe el notebook tú.

### Entregable 1: `modelos_proyecto.ipynb`

Un notebook, en la misma carpeta que tu `pipeline_proyecto.py` (`psets/proyecto/modelado/`), que importe de ahí la preparación y la división (`from pipeline_proyecto import cargar_y_dividir, construir_preparacion`) en vez de copiarlas, y que entrene:

- Una línea base. Elige la que corresponde a tu problema y justifícala abajo: `DummyRegressor` o `DummyClassifier`, o una regla del dominio (por ejemplo, "mañana igual que hoy" si predices una serie en el tiempo).
- Un modelo lineal (`Ridge` si es regresión, `LogisticRegression` si es clasificación), con la regularización que haga falta.
- Un ensamblaje (`RandomForestRegressor`, `GradientBoostingRegressor` o sus versiones `Classifier`).

### Entregable 2: `resultados_proyecto.csv`

Una fila por modelo, con la métrica de tu proyecto en entrenamiento y en prueba, la brecha y los segundos de entrenamiento, escrita por el notebook. Antes de hacer commit, reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa, no de celdas corridas en momentos distintos.

### Entregable 3: respuestas

**¿Cuál es tu línea base, y por qué esa y no otra?**

> El **perfil estacional**: la demanda típica de cada estación ese día de la semana a esa hora, calculada solo con el entrenamiento. Es lo que haría hoy un operador sin modelo ("a las 8 en esta estación suelen salir tantas bicis") y la línea base de negocio del PSet 1, así que un modelo que no le gane no justifica su costo. Entrené también la mediana (`DummyRegressor`) y la persistencia ("la próxima hora igual que la hora previa"), pero son demasiado fáciles de superar: en octubre, el perfil tiene un MAE de 1,598, frente a 2,867 de la mediana y 2,168 de la persistencia.

**¿Alguno de tus modelos se sobreajusta? Muestra la evidencia con números de tu tabla.**

> Sí, el **random forest sin límites** (hojas de 1 fila): MAE de 1,121 en entrenamiento y 1,466 en prueba, una brecha de **0,345**, casi el triple que la de los demás modelos (0,12–0,16). Esa brecha común de los demás tiene dos causas: octubre es un mes algo más difícil (la mediana, que no memoriza nada, ya tiene 0,039) y el perfil estacional se calcula con las mismas filas del entrenamiento, con unas 11 filas por estación × día × hora, así que en entrenamiento "recuerda" en parte el objetivo. Por eso el propio perfil tiene la brecha más alta después del bosque (0,156). Se corrige calculándolo fuera de pliegue.

**¿Qué regularización aplicaste (o por qué no hizo falta), y qué cambió en la tabla?**

> En el **random forest**, hojas de al menos 50 filas (`min_samples_leaf=50`): la brecha bajó de 0,345 a **0,125**, el MAE en prueba mejoró un poco (de 1,466 a 1,460) y entrenó más rápido (de 26 a 20 segundos); a cambio, el costo 3:1 subió un poco (de 2,897 a 2,945). En **`Ridge`** no hizo falta: con 1,29 M de filas y 31 columnas no hay nada que memorizar. Entre `alpha` 0,01 y 100 el error en prueba no cambia (1,537), con 10.000 mejora apenas (1,534) y con 1.000.000 el modelo deja de aprender: la brecha baja a 0,065, pero porque el error sube en los dos lados (1,611 y 1,676).

**¿Cuánto mejora tu mejor modelo a la línea base?**

> El mejor es el **gradient boosting** (`HistGradientBoostingRegressor`): MAE de **1,443** en octubre frente a **1,598** del perfil estacional, un **9,7 % menos**. En la métrica de negocio, el costo 3:1 baja de 3,180 a 2,895 (**9 % menos**). Es la misma familia que el LightGBM que ganó en el PSet 3.

## Antes de la próxima sesión

**Lectura:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

>
> Además del error de predicción, mediría el **tiempo de respuesta, el costo computacional, el consumo de recursos y la facilidad de implementación y mantenimiento**.
>
> También evaluaría la estabilidad de las predicciones y qué tan fácil es explicar los resultados. Para una app de taxis, elegiría el modelo que ofrezca un buen equilibrio entre precisión, rapidez y costo, ya que necesitamos estimar tarifas de manera confiable y en tiempo real.
