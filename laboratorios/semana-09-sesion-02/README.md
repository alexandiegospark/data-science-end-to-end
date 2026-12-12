# Semana 9, Sesión 2: Pipeline reproducible de features

> Objetivo de la sesión: construir un pipeline de transformación reproducible con scikit-learn (imputación, codificación, escalado) para el dataset de tu proyecto, que evite la fuga de información entre entrenamiento y validación.

**Lectura previa de esta sesión:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

**Referencia de esta sesión:** [Pipelines and composite estimators (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/compose.html).

## Requisitos antes de esta sesión

scikit-learn ya viene en el Codespace. En tu laptop, instálalo con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import sklearn; print(sklearn.__version__)"
```

Este laboratorio usa `sparse_output=False` en `OneHotEncoder`, disponible desde scikit-learn 1.2. El `requirements.txt` del repositorio ya fija una versión posterior.

Ten a mano tu notebook de features de la sesión pasada. Los tres ejercicios de hoy son scripts, no notebooks: un pipeline de preparación es código de producción, que tiene que correr igual cada vez y que otros archivos importan. En el Ejercicio 3, la preparación de tu proyecto pasa del notebook donde la probaste a ese script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la fuga de información, y por qué un modelo con fuga puede verse excelente en la evaluación y fallar en producción?**

>
> La fuga de información (data leakage) ocurre cuando el modelo utiliza datos que no estarían disponibles al momento de realizar una predicción. Esto puede hacer que obtenga resultados excelentes durante la evaluación, pero que falle en producción porque ya no cuenta con esa información.

**El artículo describe varias formas en que se produce una fuga. ¿Cuál de ellas viste la sesión pasada con la duración del viaje?**

>
> Vimos una fuga de información futura, porque `duracion_min` solo se conoce cuando termina el viaje. Si la usamos para predecir la tarifa al solicitar el taxi, el modelo estaría aprendiendo con información que todavía no existe.

## Pregunta de apertura

Para escalar la distancia, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

>
> La media y la desviación estándar deben calcularse **solo con los datos de entrenamiento**. Si utilizamos todos los viajes, incluiríamos información del conjunto de prueba, provocando fuga de datos.
>
> Esto puede generar una evaluación poco confiable. Por eso, primero dividimos los datos y luego ajustamos el escalado con el conjunto de entrenamiento, aplicando esos mismos parámetros al conjunto de prueba.

## Ejercicio 1: encontrar y corregir la fuga

Archivo: [`starter/ejercicio1_fuga.py`](./starter/ejercicio1_fuga.py), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv): los viajes de taxi con las features de la sesión pasada, sin los errores confirmados, y con la distancia 0 y los 0 pasajeros marcados como faltantes. La primera parte del script es el código de un compañero: imputa y escala la distancia y los pasajeros con todo el dataset, después divide en entrenamiento y prueba, y entrena una regresión lineal. La segunda parte es la versión correcta, con 3 `TODO`. Córrelo una vez antes de tocar nada:

```
cd laboratorios/semana-09-sesion-02/starter
python3 ejercicio1_fuga.py
```

**Respuesta 1, antes de ver la solución:** en la versión del compañero, ¿en qué línea entra el conjunto de prueba al entrenamiento? ¿Qué número de la salida lo delata?

>
> La fuga ocurre antes de `train_test_split()`, cuando se utiliza `X_preparado`, que ya fue escalado con todos los datos, incluyendo los de prueba.
>
> El número que lo delata es **2975 filas**, porque el escalador vio todo el dataset en lugar de utilizar únicamente las filas de entrenamiento.

**Respuesta 2 (TODO 1 y 3):** sin resolver, la versión correcta dice que tiene 2975 filas de prueba. ¿Qué está midiendo ese error, si prueba y entrenamiento son las mismas filas?

>
> Si entrenamiento y prueba utilizan las mismas filas, el error mide qué tan bien el modelo predice datos que ya conoce, no su capacidad para generalizar a datos nuevos.
>
> Por eso, las **2975 filas** no representan una prueba independiente y el resultado puede ser demasiado optimista.

**Respuesta 3:** ¿cuánto esperas que cambie el error absoluto medio en prueba al corregir la fuga? Si casi no cambia, ¿significa que no había fuga?
>
> Espero que el error cambie poco, porque la diferencia entre las medias utilizadas para escalar es pequeña. Si casi no cambia, no significa que no existía fuga, ya que el problema está en haber utilizado información del conjunto de prueba, independientemente de cuánto afecte a la métrica.

**Lo que confirmó la salida, TODO por TODO:**

>
> - **Versión del compañero:** el escalador vio **2975 filas**, con una media de distancia de **8.5034** y un MAE de **2.5375**.
> - **Versión correcta:** el escalador vio **2380 filas**, con una media de distancia de **8.5576** y **595 filas de prueba**.
> - **MAE correcto:** **2.5373**.
> - **Diferencia de MAE:** **0.0002**, una variación mínima.
>
> **Conclusión:** Aunque el error casi no cambió, la versión correcta evita la fuga de datos y permite evaluar el modelo con mayor confiabilidad.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el pipeline completo

Solo o en pareja. Archivo: [`starter/ejercicio2_pipeline.py`](./starter/ejercicio2_pipeline.py), sobre el mismo `viajes_features.csv`. Completa los 5 `TODO`: división, `ColumnTransformer` con tres grupos de columnas, `fit` solo con entrenamiento, verificación de las medianas, y un viaje desde una zona que el entrenamiento nunca vio. Al final, el script imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

```
python3 ejercicio2_pipeline.py
```

**Respuesta 1:** ¿cuántas columnas quedan después de preparar los datos? Explica de dónde sale ese número a partir de los tres grupos de columnas.

>
> Quedaron **25 columnas** después de preparar los datos. Este número resulta de combinar **2 columnas numéricas**, **18 columnas generadas por One-Hot Encoding** para las variables categóricas y **5 columnas creadas mediante Feature Engineering** que pasan sin modificaciones.

**Respuesta 2:** ¿las medianas que aprendió el imputador coinciden con las de entrenamiento o con las de todo el dataset? ¿Qué demuestra eso?

>
> Las medianas aprendidas coinciden con las del entrenamiento: **6.94 para distancia_km** y **1 para pasajeros**. En cambio, la mediana de distancia del dataset completo es **6.93**. Esto demuestra que el imputador aprendió únicamente de los datos de entrenamiento, evitando la fuga de información.

**Respuesta 3:** ¿qué le pasa al viaje desde el Bronx? ¿Qué habría pasado con `pd.get_dummies` aplicado por separado a ese viaje?

>
> Como Bronx es una zona que no apareció durante el entrenamiento, `OneHotEncoder(handle_unknown="ignore")` deja todas las columnas de zona_origen en **0**, sin generar errores.
>
> Si utilizáramos `pd.get_dummies()` por separado, se crearía una nueva columna `origen_Bronx`, que no existe en los datos de entrenamiento. Esto provocaría una diferencia entre las columnas que espera el modelo y las del nuevo viaje.

## Ejercicio 3: el pipeline de tu proyecto, como script

Copia la plantilla [`plantilla-pipeline/pipeline_proyecto.py`](./plantilla-pipeline/pipeline_proyecto.py) a `psets/proyecto/modelado/`, al lado de tu notebook de features. Desde la próxima sesión, tus notebooks de modelos importan este archivo en vez de copiar su código:

```python
from pipeline_proyecto import cargar_y_dividir, construir_preparacion
```

### Paso 1: pasa tus features a `agregar_features` (5 minutos)

Copia de tu notebook de la sesión pasada solo las líneas que construyen tus 2 features, dentro de la función `agregar_features`. Sin gráficos, sin `print` y sin las celdas que usaste para probar ideas: esas se quedan en el notebook, como evidencia de por qué elegiste cada feature.

### Paso 2: clasifica tus columnas (5 minutos)

Escribe qué columnas son numéricas, cuáles categóricas y cuáles ya están listas, y cuál es el objetivo. Deja fuera toda columna que no exista al momento de predecir.

> **Objetivo:** `y_salidas_prox_60m`, las salidas de la estación en la hora siguiente (franjas *t+1 … t+4*).
>
> | Grupo | Columnas | Preparación |
> |---|---|---|
> | Numéricas (16) | `latitud`, `longitud`, `capacidad_actual`, `hora`, `dia_semana`, `salidas`, `llegadas`, `salidas_lag_15m`, `llegadas_lag_15m`, `salidas_ultima_hora`, `llegadas_ultima_hora`, `salidas_mismo_momento_ayer`, `salidas_mismo_momento_semana_pasada`, `llegadas_mismo_momento_semana_pasada`, y la feature 2: `franja_sin`, `franja_cos` | Mediana (los rezagos faltan la primera semana) y escalado |
> | Categóricas (2) | `periodo_del_dia`, `tamano` | Moda y one-hot |
> | Ya listas (5) | `es_fin_de_semana`, `es_feriado`, `es_dia_laboral`, `es_hora_pico`, `es_estacion_doble` | Tal cual (0/1, sin faltantes) |
> | Feature 1 | `perfil_estacional`, calculada con `estacion_codigo`, `dia_semana`, `es_dia_laboral` y `hora` | Dentro de la preparación, ajustada solo con el entrenamiento porque aprende del objetivo; luego escalada |
>
> **Fuera, porque no existen al predecir:** `y_llegadas_prox_60m` y `y_critica_prox_60m` (miran *t+1 … t+4*, igual que el objetivo). **Fuera por otras razones:** las 9 columnas del inventario GBFS (solo hay 6 días), `estacion_codigo` (682 categorías; entra a través del perfil), `fecha` y `franja_key` (identificadores; su información ya está en el calendario y en `franja_sin`/`franja_cos`) y `salidas_recientes_75m` (descartada en la sesión pasada).

### Paso 3: decide cómo dividir (5 minutos)

¿Tu modelo predice el futuro a partir de filas con fecha? Si sí, divide por fecha dentro de `cargar_y_dividir`; si no, al azar. Justifica.

> **Por fecha.** El modelo predice la hora siguiente a partir del pasado, así que se entrena con el 1-sep-2025 al 29-sep-2026 y se prueba con **octubre de 2026**, la misma división del PSet 3. El 30 de septiembre se deja fuera porque su objetivo suma viajes del 1 de octubre. Dividir al azar pondría en el entrenamiento franjas *posteriores* de la misma estación y el mismo día que las de prueba, y como las salidas recientes de una fila son parte del objetivo de otra, el modelo vería respuestas de la prueba y su error saldría optimista. Por la misma razón, `perfil_estacional` se ajusta dentro de la preparación, solo con el entrenamiento: en `features_proyecto.ipynb`, calcularlo también con los meses evaluados hizo el error un 8,9 % más optimista.

### Paso 4: corre el script (10 minutos)

Desde una terminal, en `psets/proyecto/modelado/`:

```
python3 pipeline_proyecto.py
```

Si corre de principio a fin en una terminal nueva, sin el notebook abierto, otro código ya lo puede importar. Anota la forma de los conjuntos de entrenamiento y prueba ya preparados, y la lista de columnas que produce.

Si corre de principio a fin en una terminal nueva, sin el notebook abierto, otro código ya lo puede importar. Anota la forma de los conjuntos de entrenamiento y prueba ya preparados, y la lista de columnas que produce.
 
> ```
> Filas -> entrenamiento: 1,288,302 | prueba: 101,595
> Entrenamiento: (1288302, 31) Prueba: (101595, 31)
> Faltantes despues de preparar: 0
> ```
>
> Las **31 columnas** que produce la preparación:
> * 16 numéricas, imputadas y escaladas: `latitud`, `longitud`, `capacidad_actual`, `hora`, `dia_semana`, `salidas`, `llegadas`, `salidas_lag_15m`, `llegadas_lag_15m`, `salidas_ultima_hora`, `llegadas_ultima_hora`, `salidas_mismo_momento_ayer`, `salidas_mismo_momento_semana_pasada`, `llegadas_mismo_momento_semana_pasada`, `franja_sin`, `franja_cos`.
> * 9 de one-hot: `periodo_del_dia` (Madrugada, Mañana, Mediodía, Noche, Tarde) y `tamano` (Chica (<20), Mediana (20-34), Grande (35+), Sin dato).
> * 1 de `perfil_estacional`, ajustado solo con el entrenamiento.
> * 5 binarias tal cual: `es_fin_de_semana`, `es_feriado`, `es_dia_laboral`, `es_hora_pico`, `es_estacion_doble`.
>
> Entrenamiento (sep-2025 a 29-sep-2026) y prueba (octubre de 2026) suman 1.389.897 filas; las 3.302 que faltan para llegar a las 1.393.199 de la muestra son las del 30 de septiembre, que se purgan. No queda ningún faltante después de preparar. La categoría `Sin dato` de `tamano` muy probablemente corresponde a las estaciones sin capacidad en el catálogo que aparecieron en la exploración (0,73 % de las filas).

## Antes de la próxima sesión

**Lectura:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

>
> El modelo está presentando **sobreajuste (overfitting)**, porque aprende demasiado bien los patrones y el ruido de los datos de entrenamiento, pero no logra generalizar a datos nuevos.
>
> Por eso, tiene un error bajo en entrenamiento y mucho mayor en prueba. Esto indica que el modelo puede estar memorizando los datos en lugar de aprender patrones generales.
