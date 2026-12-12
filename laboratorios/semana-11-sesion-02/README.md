# Semana 11, Sesión 2: Esquemas de validación y evaluación de modelos

> Objetivo de la sesión: seleccionar un esquema de validación adecuado al contexto de los datos de tu proyecto (aleatorio, temporal, por grupo) y elegir la métrica de evaluación correcta según el costo relativo de cada tipo de error.

**Lectura previa de esta sesión:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://towardsdatascience.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 6 (desarrollo y evaluación de modelos offline).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn. Ten a mano tu `pipeline_proyecto.py` y el modelo final que elegiste la sesión pasada. Los laboratorios de hoy son notebooks, como los de la Semana 10 y la sesión pasada.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la paradoja de la exactitud (accuracy paradox)? ¿Qué métricas recomienda en su lugar?**

>
> La paradoja de la exactitud ocurre cuando un modelo tiene una accuracy muy alta, pero no cumple bien su objetivo. Por ejemplo, si el 99% de los pacientes están sanos, un modelo que siempre predice "sano" tendría 99% de accuracy, pero no detectaría ningún enfermo.
>
> El artículo recomienda utilizar **Precision, Recall y F1-score**, especialmente cuando las clases están desbalanceadas.


**El artículo cita la ley de Goodhart: "cuando una medida se convierte en objetivo, deja de ser una buena medida". ¿Qué ejemplo da, y qué tiene que ver con elegir un modelo por una sola métrica?**

>
> El artículo presenta una empresa que quería aumentar el tiempo de visualización de sus contenidos. Para mejorar esa métrica, empezó a agregar introducciones largas y contenido innecesario. Aunque el tiempo aumentó, la calidad disminuyó.
>
> Esto se relaciona con Machine Learning porque elegir un modelo únicamente por su menor MAE puede ocultar otros problemas, como errores grandes en ciertos viajes o tiempos de respuesta elevados. Por eso, debemos evaluar varias métricas y considerar el contexto.

## Pregunta de apertura

La sesión pasada elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

>
> El error puede cambiar dependiendo de la división de los datos. En MLflow observamos que Gradient Boosting obtuvo un MAE de **1.2754 con la semilla 42** y **1.1867 con la semilla 7**, una diferencia de **0.0887**.
>
> Esto demuestra que los resultados dependen de los viajes utilizados para entrenamiento y prueba. Para comprobar la estabilidad del modelo, sería conveniente evaluarlo con varias divisiones, por ejemplo, mediante validación cruzada.

## Ejercicio 1: tres formas de validar el mismo modelo

Notebook: [`starter/ejercicio1_validacion.ipynb`](./starter/ejercicio1_validacion.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Ya trae una función `evaluar` que corre una validación cruzada con el esquema que le pases y guarda el error de cada pliegue. Los 4 `TODO` son tres esquemas de validación y dos métricas. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** con una sola división, el gradient boosting dio 1.2754 y el bosque 1.3016. Con 5 pliegues al azar, ¿esperas que los cinco errores del gradient boosting sean parecidos entre sí? ¿Cuánto esperas que varíen?

>
> Espero que los cinco errores de Gradient Boosting sean parecidos, porque los pliegues al azar tienen una distribución similar de viajes.
>
> Los resultados lo confirman, con un MAE promedio de **1.2288** y una desviación de **0.0361**, lo que indica poca variación entre los pliegues.

**Respuesta 2 (TODO 2):** en la validación temporal, cada pliegue entrena con los viajes anteriores y valida con los siguientes. ¿Esperas un error mayor o menor que con pliegues al azar? ¿Por qué?

>
> Espero un error mayor en la validación temporal, porque el modelo debe predecir viajes futuros utilizando únicamente información de viajes anteriores.
>
> Esto se confirmó con un MAE de **1.3099**, superior al **1.2288** de la validación aleatoria. Esto demuestra que predecir datos futuros puede ser más difícil.

**Respuesta 3 (TODO 3):** en la validación por zona, ninguna zona de origen aparece a la vez en entrenamiento y en validación. ¿Qué pliegue crees que va a tener el peor error?

>
> Espero que el peor error ocurra cuando el modelo tenga que predecir viajes de una zona con características diferentes a las que utilizó durante el entrenamiento.
>
> Los resultados muestran que el **quinto pliegue** tuvo el mayor error, con un MAE de **6.43**. Esto indica que el modelo tiene dificultades para generalizar a ciertas zonas desconocidas.

**Respuesta 4 (TODO 4):** la app muestra una tarifa estimada antes del viaje, y el pasajero reclama si la real sale más de 20% por encima. ¿Qué métrica dice mejor cuántos reclamos va a haber: el MAE, el RMSE, o el porcentaje de viajes subestimados en más de 20%?

>
> La mejor métrica es el **porcentaje de viajes subestimados en más de 20%**, porque mide directamente cuántos pasajeros podrían reclamar al pagar una tarifa real mucho mayor que la estimada.
>
> El MAE y el RMSE miden errores generales, pero no identifican específicamente este tipo de problema.

**Lo que confirmó la tabla, esquema por esquema:**

>
> - **Validación aleatoria - Gradient Boosting:** MAE promedio de **1.2288**, desviación de **0.0361** y peor pliegue de **1.28**.
>
> - **Validación aleatoria - Bosque Aleatorio:** MAE promedio de **1.2880**, desviación de **0.0291** y peor pliegue de **1.34**.
>
> - **Validación temporal - Gradient Boosting:** MAE promedio de **1.3099**, desviación de **0.0693** y peor pliegue de **1.40**.
>
> - **Validación por zona - Gradient Boosting:** MAE promedio de **2.2996**, desviación de **2.0648** y peor pliegue de **6.43**.
>
> **Conclusión:** Gradient Boosting obtuvo resultados estables con validación aleatoria, pero presentó mayores errores en validación temporal y especialmente por zona. Esto demuestra que un buen MAE promedio no garantiza que el modelo funcione igual de bien en todas las situaciones.

## Durante los ConcepTests

**ConcepTest 1. Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

**ConcepTest 2. Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

## Ejercicio 2: el 95% que no detecta nada

Solo o en pareja. Notebook: [`starter/ejercicio2_fraude_y_umbral.ipynb`](./starter/ejercicio2_fraude_y_umbral.ipynb), sobre [`starter/pagos_taxi.csv`](./starter/pagos_taxi.csv): 6000 pagos de la app de taxis, de los que unos 300 resultaron fraudulentos. Mismo esqueleto del Ejercicio 1, con un problema de clasificación. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué accuracy tiene la línea base que nunca predice fraude? ¿Y qué recall?

>
> La línea base obtuvo una **accuracy de 95.08%**, pero un **recall de 0%**, porque siempre predice que los pagos son legítimos y no detecta ningún fraude.
>
> Esto demuestra que una accuracy alta no siempre significa que el modelo sea útil, especialmente cuando las clases están desbalanceadas.

**Respuesta 2:** ¿cuánto mejora la accuracy del gradient boosting sobre la línea base, y cuánto mejora el recall? ¿Cuál de los dos números describe mejor lo que gana la empresa?

>
> Gradient Boosting mejoró la accuracy de **95.08% a 97.12%**, una diferencia de **2.04 puntos porcentuales**. El recall aumentó de **0% a 46.10%**.
>
> El recall representa mejor el beneficio para la empresa, porque indica qué porcentaje de fraudes logra detectar el modelo, evitando posibles pérdidas económicas.

**Respuesta 3:** con el umbral 0.5, ¿cuántos fraudes deja pasar el gradient boosting? ¿Qué umbral eligió el paso 5, y cuántos fraudes y falsas alarmas tiene con ese umbral?

>
> Con el umbral de **0.5**, Gradient Boosting dejó pasar **159 fraudes** y generó **14 falsas alarmas**.
>
> El paso 5 seleccionó un umbral de **0.1**, porque obtuvo el menor costo total, de **$5546**, frente a los **$6402** del umbral 0.5.
>
> Sin embargo, para conocer cuántos fraudes y falsas alarmas corresponden exactamente al umbral 0.1, necesitamos calcular su matriz de confusión.

**Si terminas antes:** si la revisión manual de una falsa alarma costara 20 dólares en vez de 3, ¿el umbral elegido sube o baja? Cambia la constante y comprueba.

>
> Si el costo de una falsa alarma aumenta de **$3 a $20**, esperaría que el umbral óptimo **suba**, porque la empresa tendría que ser más cuidadosa al clasificar pagos legítimos como fraudulentos.
>
> Un umbral mayor generalmente reduce las falsas alarmas, aunque puede dejar pasar más fraudes. El nuevo umbral exacto debe comprobarse calculando nuevamente los costos.

## Ejercicio 3: la validación y la métrica de tu proyecto

Usa tu `pipeline_proyecto.py` y el modelo final de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: `validacion_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que evalúe tu modelo final (y el segundo mejor) con validación cruzada, con dos esquemas: el que corresponde a tus datos (temporal si predices el futuro, por grupo si la misma entidad aparece muchas veces, estratificado si clasificas una clase poco frecuente) y uno al azar, para comparar. El notebook guarda una tabla con el promedio, la desviación y cada pliegue.

### Entregable 2: la métrica del negocio

Escribe qué error es más caro en tu proyecto (sobreestimar o subestimar, un falso positivo o un falso negativo) y cuánto, aunque sea aproximado. Calcula en el mismo notebook una métrica que refleje ese costo, además de la métrica que venías usando.

### Entregable 3: respuestas

**¿Qué esquema de validación corresponde a tu proyecto, y por qué?**

> Notebook: [`psets/proyecto/modelado/validacion_proyecto.ipynb`](../../psets/proyecto/modelado/validacion_proyecto.ipynb); tabla por pliegue: [`validacion_proyecto.csv`](../../psets/proyecto/modelado/validacion_proyecto.csv).
>
> **Temporal**: `TimeSeriesSplit` sobre **días**, 5 pliegues, con 1 día de hueco. El modelo predice el futuro (la hora siguiente) a partir del pasado, así que la validación tiene que hacer lo mismo: entrenar con meses anteriores y validar con los siguientes. Se divide por días y no por filas para no partir un día entre entrenamiento y validación, y el día de hueco evita que el objetivo de las últimas franjas del entrenamiento (que suma la hora siguiente) mire la validación. Un esquema al azar pondría en el entrenamiento franjas *posteriores* de la misma estación y el mismo día que las de validación, y como las salidas recientes de una fila son parte del objetivo de otra, el modelo vería parte de las respuestas. Además, cada pliegue temporal valida con una época distinta del año (nov–ene, ene–mar, mar–may, may–jul, jul–sep), así que la desviación entre pliegues mide algo real: cuánto cambia el error de una estación a otra.
 
**¿Cambió la conclusión entre el esquema al azar y el tuyo? Muestra los números.**
 
> **Cuál modelo gana, no cambió; cuánto se puede confiar en el número, sí.** En los dos esquemas el gradient boosting le gana al random forest en los 5 pliegues. Pero el esquema al azar es optimista y, sobre todo, esconde la variación:
>
> | Gradient boosting (final) | MAE medio | Desviación entre pliegues | Costo 3:1 medio | Desviación |
> |---|---|---|---|---|
> | Al azar | 1,4093 | 0,0012 | 2,8238 | 0,0091 |
> | Temporal | 1,4636 | 0,0373 | 2,8368 | 0,1300 |
>
> * Al azar, el MAE sale un **3,7 % más bajo** (1,4093 frente a 1,4636): ve parte de las respuestas. De hecho, queda por debajo de lo que el modelo logró en octubre, la prueba real (1,4425), mientras que el temporal queda por encima, en parte porque su primer pliegue entrena con solo dos meses.
> * Al azar, la desviación del MAE es **31 veces menor** (0,0012 frente a 0,0373). Con filas mezcladas, los 5 pliegues tienen el mismo reparto de meses y parecen idénticos; el temporal muestra que el error cambia según la época, de 1,418 (jul–sep) a 1,521 (nov–ene), y el costo 3:1 de 2,69 a 3,00. Si se decidiera con el esquema al azar, cualquier diferencia de 0,003 parecería significativa.
 
**¿La diferencia entre tu modelo final y el segundo es mayor que la variación entre pliegues? ¿Sigues eligiendo el mismo?**
 
> **Comparada con la desviación de cada modelo, no**: en la validación temporal, el gradient boosting tiene un MAE de 1,4636 ± 0,0373 y el random forest de 1,4908 ± 0,0482, una diferencia de 0,0272, menor que cualquiera de las dos desviaciones (en costo 3:1, 0,0523 frente a ± 0,13). **Pero esa desviación es casi toda la época del año, que mueve a los dos modelos juntos.** Comparados pliegue por pliegue, el gradient boosting gana en **los 5**, por 0,019 a 0,047 de MAE (diferencia media 0,0271, con una desviación de solo 0,0116) y por 0,034 a 0,066 de costo 3:1. Una diferencia que aparece en todas las épocas no es casualidad de octubre.
>
> **Sigo eligiendo el gradient boosting**: es mejor en todos los pliegues, en MAE y en costo 3:1 con cualquiera de los tres pesos (2:1: 2,150 frente a 2,190; 5:1: 4,210 frente a 4,287), y además entrena más rápido.
>
> **Y se puede mejorar.** El perfil calculado fuera de pliegue confirmó la sospecha de la Semana 10: con el mismo gradient boosting, el MAE baja de 1,4636 a **1,4320** (−2,2 %) y el costo 3:1 de 2,8368 a **2,7689** (−2,4 %), mejora en los 5 pliegues y la desviación del MAE se reduce a menos de la mitad (de 0,0373 a 0,0172). El cambio ya pasó a `pipeline_proyecto.py` (`construir_preparacion(perfil_fuera_de_pliegue=True)`), y el modelo final se volvió a registrar en MLflow con él: `run_id` `e346287150e340eab48bbd6fc2940c8e`, MAE de 1,4294 y costo 3:1 de 2,8621 en octubre (ver la Semana 11, Sesión 1).
 
**¿Qué métrica del negocio elegiste, y qué dice que no decía la anterior?**
 
> El **costo asimétrico 3:1**: 3 × (bicis que faltaron) + 1 × (bicis que sobraron), por fila. Subestimar es el error caro: la estación se vacía sin aviso y el usuario se queda sin bici, se pierde el viaje y, si se repite, el usuario; sobreestimar solo cuesta un viaje de camión de más. El peso 3:1 es aproximado y se fijó antes de ver resultados, así que también se calcula con 2:1 y 5:1; la elección no cambia con ninguno. Al lado, las **bicis no anticipadas** por cada 1.000 filas, la unidad en que piensa el operador.
>
> Lo que dice y el MAE no:
>
> * **De qué lado está el error.** El MAE de 1,4636 del gradient boosting mezcla dos cosas: 0,69 bicis por fila que salieron y no se anticiparon, y 0,78 que se predijeron y no salieron. En bicis, el modelo se equivoca más pasándose que quedándose corto; pero quedarse corto es el **73 % de su costo**. Eso dice que un modelo que prediga un poco más alto puede ser mejor para el negocio aunque su MAE empeore, y es exactamente lo que encontró el PSet 3: entrenado para el cuantil 0,75, LightGBM empeoró el MAE pero bajó el costo un 12 %. Mirando solo el MAE, esa mejora no se ve.
> * **Cuándo duele más.** El costo varía mucho más entre épocas que el MAE (desviación de 0,13 sobre 2,84, frente a 0,037 sobre 1,46): entre enero y mayo el costo sube a 2,94–3,00 y las bicis no anticipadas a 738–774 por cada 1.000 filas, frente a 635–649 en el resto del año. Esos son los meses en que el rebalanceo necesita más margen.

## Antes de la próxima sesión

**Lectura:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic.

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

>
> Ninguno de los dos modelos se podría calcular completamente una vez por noche, porque dependen de información específica de cada viaje o pago.
>
> El modelo de **tarifas** debe responder en tiempo real, antes de que el pasajero confirme el viaje, idealmente en menos de **1 segundo**.
>
> El modelo de **fraude** también debe responder en tiempo real, antes de autorizar el pago, preferiblemente en **milisegundos** para no retrasar la transacción.
>
> Ambos necesitan predicciones online, aunque podrían utilizar datos preparados previamente mediante procesos batch.