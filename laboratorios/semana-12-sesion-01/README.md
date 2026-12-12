# Semana 12, Sesión 1: Patrones de despliegue: ¿batch u online?

> Objetivo de la sesión: elegir entre servir el modelo de tu proyecto en modalidad batch o en modalidad online, justificando la decisión según la latencia que exige el caso de uso propuesto, y proteger con pruebas automáticas, que corren en cada cambio, el código que lo sirve.

**Lectura previa de esta sesión:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 7 (despliegue de modelos y servicio de predicción).

## Requisitos antes de esta sesión

Hoy se agregan tres herramientas: joblib (guardar un modelo entrenado en un archivo), pytest (pruebas automáticas) y GitHub Actions (integración continua). Las librerías nuevas ya están en `requirements.txt`, junto con FastAPI para la sesión siguiente. Sincroniza tu fork y reconstruye el contenedor ("Rebuild Container"), como en la Semana 11. Comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Debe mostrar `pytest 8.3.3` y `fastapi 0.115.4`.

Los laboratorios de hoy son scripts, no notebooks: lo que producen corre sin nadie mirando. Cada ejercicio entrena primero su modelo con un script que ya viene completo (`entrenar.py`), que lo guarda en un archivo `.joblib` dentro de la carpeta del ejercicio. Ese archivo no se sube al repositorio (`*.joblib` está en `.gitignore`).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué distingue un sistema de predicción batch de uno online? Da un ejemplo de cada uno.**

>
> Un sistema **batch** realiza predicciones en grandes grupos de datos de manera programada, por ejemplo, calcular cada noche la demanda de taxis para el día siguiente.
>
> En cambio, un sistema **online** genera predicciones en tiempo real cuando recibe una solicitud, por ejemplo, estimar la tarifa de un taxi cuando el pasajero ingresa su destino.

**¿Qué limitación tiene el sistema batch que el online resuelve, y qué cuesta resolverla?**

>
> La principal limitación de batch es que sus predicciones pueden quedar desactualizadas y no responder a situaciones nuevas inmediatamente.
>
> Un sistema online resuelve esto al generar predicciones con información reciente, pero requiere **mayor infraestructura, disponibilidad constante y tiempos de respuesta bajos**, lo que aumenta los costos y la complejidad del sistema.


## Pregunta de apertura

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?


>
> Ninguno de los dos modelos se podría calcular completamente una vez por noche, porque dependen de información específica de cada viaje o pago.
>
> El modelo de **tarifas** debe responder en tiempo real, antes de que el pasajero confirme el viaje, idealmente en menos de **1 segundo**.
>
> El modelo de **fraude** también debe responder en tiempo real, antes de autorizar el pago, preferiblemente en **milisegundos** para no retrasar la transacción.
>
> Ambos necesitan predicciones online, aunque podrían utilizar datos preparados previamente mediante procesos batch.

## Ejercicio 1: la tarifa de los viajes programados, por lotes

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). La app permite reservar un viaje para el día siguiente. Cada noche, [`predecir_lote.py`](./starter/ejercicio1/predecir_lote.py) estima la tarifa de los 60 viajes reservados en [`viajes_programados.csv`](./starter/ejercicio1/viajes_programados.csv) con la red neuronal que elegiste en la Semana 11, y deja las estimaciones en una tabla que la app lee por la mañana. [`test_predecir_lote.py`](./starter/ejercicio1/test_predecir_lote.py) tiene sus pruebas. Los 5 `TODO`: cargar el modelo, estimar, armar la tabla de salida y dos pruebas.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python predecir_lote.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** sin resolver, `predecir_lote.py` escribe una tabla con una sola columna, y `pytest` dice `1 failed, 2 passed`. ¿Cómo pueden pasar dos pruebas si el script no estima ninguna tarifa?

>
> Dos pruebas pueden pasar porque verifican partes del programa
> que ya funcionan, aunque todavía no se calculen las tarifas.
>
> La tabla mencionada es `tarifas_estimadas.csv`, que inicialmente
> contiene solo el identificador del viaje.
>
> La prueba que falla indica que aún falta generar correctamente
> las columnas `tarifa_estimada` y `version_modelo`.
>
> Esto demuestra que pasar algunas pruebas no significa
> que todo el programa esté funcionando.

**Respuesta 2 (TODO 1 y 2):** 4 de los 60 viajes no tienen pasajeros y 2 no tienen método de pago. ¿Esperas que el script falle en esos viajes, que los salte, o que les estime una tarifa? ¿Por qué?

>
> Espero que el script estime una tarifa para los 60 viajes, incluso para aquellos que tienen datos faltantes.
>
> Esto es posible porque el Pipeline incluye `SimpleImputer`, que reemplaza los pasajeros faltantes con la mediana y el método de pago faltante con el valor más frecuente aprendido durante el entrenamiento. Así, el modelo puede realizar las predicciones sin saltarse ningún viaje.

**Respuesta 3 (TODO 3):** todas las filas de la tabla llevan la misma `version_modelo`. ¿Para qué guardarla en cada fila?

>
> Guardamos `version_modelo` en cada fila para identificar qué versión del modelo generó cada tarifa estimada.
>
> Esto permite mantener la trazabilidad de las predicciones, comparar resultados entre versiones y detectar posibles errores. Además, si se combinan predicciones de diferentes días o modelos, podemos saber cuál se utilizó en cada viaje.

**Respuesta 4 (TODO 4 y 5):** antes de escribir las dos pruebas, ¿qué cambio en `predecir_lote.py` haría fallar la del `TODO 4`? ¿Y la del `TODO 5`?

>
> - **TODO 4:** La prueba fallaría si `predecir_lote.py` eliminara algún viaje o cambiara el orden de los identificadores, porque debe generar una predicción por cada viaje y mantener el mismo orden.
>
> - **TODO 5:** La prueba fallaría si el programa dejara tarifas vacías (`NaN`) en los viajes con datos faltantes o si no guardara correctamente la versión del modelo.
>
> Estas pruebas permiten comprobar que el programa procesa todos los viajes y genera una tabla completa.

**Lo que mostró el lote:**

>
> - **Versión del modelo:** `146752019a2d`.
> - **Tarifa más baja:** $4.67, correspondiente al viaje `90014`.
> - **Tarifa más alta:** $70.26, correspondiente al viaje `90051`.
> - **Viajes sin pasajeros registrados:** El modelo también generó tarifas para estos viajes gracias a `SimpleImputer`, que reemplaza los valores faltantes con la mediana aprendida durante el entrenamiento.
>
> **Conclusión:** El modelo generó las 60 predicciones sin omitir viajes, incluso cuando algunos tenían información incompleta.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la cola de revisión de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Cada madrugada, [`puntuar_pagos.py`](./starter/ejercicio2/puntuar_pagos.py) calcula la probabilidad de fraude de los 300 pagos de ayer ([`pagos_ayer.csv`](./starter/ejercicio2/pagos_ayer.csv)) con el gradient boosting de la Semana 11, y arma la cola de revisión manual con los pagos que alcanzan el umbral de 0.10 que elegiste ese día. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO`; el paso 4 (la cola) y el paso 5 (las pruebas de [`test_puntuar_pagos.py`](./starter/ejercicio2/test_puntuar_pagos.py)) solo tienen un comentario que dice qué hacer. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** ¿cuántos pagos quedaron en la cola de revisión? ¿Cuántos fraudes esperarías encontrar en los 300 pagos, si la proporción es la de la Semana 11?

>
> De los **300 pagos**, quedaron **26 en la cola de revisión**, porque superaron el umbral de probabilidad de fraude de 0.10.
>
> En la Semana 11, el porcentaje de fraudes fue de **4.9%**. Por lo tanto, esperaría encontrar aproximadamente **15 fraudes reales** entre los 300 pagos. Sin embargo, no necesariamente todos estarán en la cola de revisión.

**Respuesta 2:** este modelo corre por lotes, una vez al día. ¿Qué pierde la empresa por no evaluar cada pago en el momento en que ocurre? ¿Qué tendría que pasar con la revisión para que eso importe?

>
> Al ejecutar el modelo una vez al día, la empresa pierde la oportunidad de **detectar y detener un fraude antes de que se complete el pago**.
>
> Esto sería importante si los pagos fraudulentos necesitan bloquearse inmediatamente para evitar pérdidas económicas. Con el procesamiento batch, la revisión ocurre después de las transacciones.

**Respuesta 3:** la prueba de la cola de revisión arma su propia tabla de cuatro pagos con probabilidades escritas a mano, en vez de usar el modelo. ¿Qué gana la prueba con eso?

>
> Al utilizar cuatro pagos con probabilidades definidas manualmente, la prueba puede comprobar directamente si la función filtra y ordena correctamente los pagos según el umbral.
>
> Esto permite evaluar el funcionamiento del código sin depender de las predicciones del modelo, haciendo que las pruebas sean más rápidas y consistentes.

**Si terminas antes:** sube `UMBRAL` a 0.50 y vuelve a correr `puntuar_pagos.py`. ¿Cuántos pagos quedan en la cola? ¿Siguen pasando todas las pruebas? ¿Por qué?

>
> Al aumentar el umbral de **0.10 a 0.50**, la cola se reduciría de **26 a 13 pagos**, según las probabilidades obtenidas.
>
> Las pruebas deberían seguir pasando porque comprueban el funcionamiento de las funciones utilizando sus propios datos y umbrales, independientemente del umbral configurado para ejecutar el programa.
>
> **Conclusión:** Un umbral más alto reduce la cantidad de pagos enviados a revisión manual, pero también aumenta el riesgo de dejar pasar fraudes.

## Ejercicio 3: el despliegue y las pruebas de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/despliegue.md`

Una página que diga si tu modelo se sirve por lotes o en línea, y por qué:

- Qué decisión habilita la predicción, quién la usa y cuánto tiempo puede esperar por ella (un número: milisegundos, horas, un día).
- Cuántos casos distintos hay que predecir, y si se conocen de antemano.
- Qué datos necesitan tus features en el momento de predecir, y si están disponibles en ese momento.
- Qué se pierde con el patrón que descartas.

### Entregable 2: las primeras pruebas de tu proyecto

Un archivo `psets/proyecto/modelado/test_pipeline_proyecto.py` con al menos tres pruebas sobre tu `pipeline_proyecto.py`, cada una con al menos un `assert`. Las pruebas arman sus propios datos (un `DataFrame` de pocas filas escrito a mano), no leen tu archivo de `data/`: en GitHub Actions ese archivo no existe. Ideas de qué probar: que la columna objetivo no está entre las que recibe el modelo; que una feature calculada da el valor que sabes calcular a mano; que una feature que mira hacia atrás en el tiempo no usa una fila del futuro; que la preparación acepta una categoría que no vio al entrenar.

Comprueba desde la raíz de tu fork que pasan, con el mismo comando que va a usar GitHub:

```
pytest psets/proyecto -v
```

### Entregable 3: la integración continua de tu fork

El archivo [`.github/workflows/pruebas.yml`](../../.github/workflows/pruebas.yml) le pide a GitHub que, en cada push, cree una máquina limpia, instale `requirements.txt` y corra `pytest psets/proyecto`. En tu fork viene apagado: en la página de tu fork, pestaña **Actions**, presiona "I understand my workflows, go ahead and enable them". Haz push de tus pruebas y espera la marca verde junto a tu commit.

**Pega el enlace a la ejecución de GitHub Actions donde pasan tus pruebas:**

> https://github.com/alexandiegospark/data-science-end-to-end/actions/runs/48927077470
>
> Es la ejecución del commit "Semana 12 Sesion 1: patron de despliegue y pruebas del pipeline (Ejercicio 3)": GitHub creó una máquina limpia con Python 3.11, instaló `requirements.txt` y corrió `pytest psets/proyecto`, con las 7 pruebas de [`psets/proyecto/modelado/test_pipeline_proyecto.py`](../../psets/proyecto/modelado/test_pipeline_proyecto.py) en verde. Las pruebas no leen `data/`, que en esa máquina no existe: arman sus propias filas a mano.

**¿Qué patrón elegiste para tu proyecto, y qué número de latencia lo decide?**

> **Por lotes, un lote cada 15 minutos** con las 682 estaciones a la vez, al cierre de cada franja ([`psets/proyecto/docs/despliegue.md`](../../psets/proyecto/docs/despliegue.md)). El número que lo decide: el lote completo tiene que estar listo **a más tardar 2 minutos después del cierre de la franja**. La predicción mira 60 minutos hacia adelante y un camión necesita unos 20 a 30 minutos para llegar, así que con 2 minutos al operador le quedan más de 25 para despachar. No hace falta responder en milisegundos (no hay un usuario esperando una respuesta, y el modelo predice 1.000 filas en unos 8 ms), pero tampoco sirve un lote por noche: las salidas de la última hora existen recién al cierre de cada franja, y sin ellas el error vuelve al del perfil estacional (MAE 1,598 en vez de 1,429 en octubre, 12 % más).

**Rompe a propósito una de tus pruebas (cambia un valor esperado), haz push y mira qué pasa en GitHub. Después arréglala. ¿Qué te dijo GitHub, y dónde lo viste?**

> Cambié el valor esperado de la prueba de la división: le pedí que el entrenamiento tuviera `[1.0, 2.0, 3.0]`, es decir, que incluyera la fila del 30 de septiembre, que el pipeline purga a propósito. Al hacer push, la ejecución quedó con una **✗ roja** en la pestaña **Actions** y junto al commit "Prueba rota a proposito" ([ejecución](https://github.com/alexandiegospark/data-science-end-to-end/actions/runs/48928642093/job/150485183843)). Entrando al trabajo **pytest**, en el paso **"Correr las pruebas de psets/proyecto"**, el registro decía:
>
> ```
> psets/proyecto/modelado/test_pipeline_proyecto.py::test_la_division_es_por_fecha_y_purga_el_30_de_septiembre FAILED
> >       assert y_ent.tolist() == [1.0, 2.0, 3.0]
> E       assert [1.0, 2.0] == [1.0, 2.0, 3.0]
> E         Right contains one more item: 3.0
> ========================= 1 failed, 6 passed in 1.62s ==========================
> Error: Process completed with exit code 1.
> ```
>
> Es decir: qué prueba falló, en qué línea, qué valor obtuvo el código (`[1.0, 2.0]`) y cuál esperaba la prueba (`[1.0, 2.0, 3.0]`). Las otras 6 siguieron pasando. Como pytest terminó con código 1, el paso falló y GitHub marcó el commit en rojo, así que cualquiera que mire el repositorio sabe que ese commit no es confiable sin abrir el código. Al devolver el valor a `[1.0, 2.0]` y hacer push, la siguiente ejecución volvió a verde. En este caso el código estaba bien y la prueba mal; si hubiera sido al revés (alguien cambia `cargar_y_dividir` y deja entrar el 30 de septiembre), la misma prueba habría avisado de la fuga antes de que llegara al modelo.

## Antes de la próxima sesión

**Lectura:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://towardsdatascience.com/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67/), Towards Data Science.

Hoy la app lee las tarifas de una tabla calculada de noche. Pero cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

>
> Tendría que existir una **API de predicción online**, por ejemplo, desarrollada con FastAPI, que permita consultar al modelo en tiempo real.
>
> La app enviaría los datos del viaje, como **origen, destino, distancia estimada, hora y número de pasajeros**. La API prepararía esos datos, ejecutaría el modelo entrenado y devolvería la tarifa estimada.
>
>En lugar de buscar la tarifa en una tabla, la aplicación envía los datos del nuevo viaje a una API, que ejecuta el modelo inmediatamente y devuelve el precio.

>Lo que cambia principalmente es cómo y cuándo hacemos las predicciones, no necesariamente el modelo. Se utiliza el mismo modelo entrenado. No se esta entrenando continuamente. Predicción ONLINE, usa el modelo ya entrenado en ese momento.

> Así, el pasajero podría conocer el precio inmediatamente, aunque su viaje no estuviera reservado previamente.
