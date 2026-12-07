# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

_(tu respuesta)_

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

_(tu respuesta)_

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

_(tu respuesta)_

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

>
> Antes de completar los TODO, `registrar_modelo.py` mostraba `Version None` y `versiones.py` no mostraba ninguna versión.
>
> Al ejecutar `promover.py`, se producía un error porque no existía la versión solicitada del modelo `tarifa-taxis` en el registro.
>
> Esto significa que el modelo podía entrenarse, pero todavía no se estaba registrando correctamente en MLflow, por lo que no había ninguna versión disponible para promover a producción.

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

>
> Esperaba encontrar dos versiones registradas en MLflow:
>
> - Versión 1: red neuronal de 64 neuronas, MAE de 1.1695.
> - Versión 2: red neuronal de 8 neuronas, MAE de 1.1877.
>
> Cuando registré la segunda versión, la primera no se eliminó ni se sobrescribió. MLflow conservó ambas, permitiendo compararlas y elegir cuál utilizar en producción.

**Respuesta 3 (TODO 2 y 3):** pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?

>
> Al asignar el alias `produccion` a la versión 2 e iniciar Uvicorn, `/salud` indica que el servicio utiliza la versión 2.
>
> Si cambio el alias a la versión 1 sin reiniciar Uvicorn, el servicio continúa utilizando la versión 2, porque el modelo ya está cargado en memoria.
>
> Después de reiniciar Uvicorn, el servicio carga nuevamente el modelo desde MLflow y comienza a utilizar la versión 1.
>
> Esto demuestra que cambiar el alias en MLflow no actualiza automáticamente un modelo que ya está cargado en el servicio.


**Respuesta 4 (TODO 4):** las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?

>
> Antes del TODO 4, la prueba `test_cada_prediccion_dice_que_version_la_calculo` falló porque la respuesta de `/predecir` todavía no incluye `version_modelo`.
>
> A diferencia de `/salud`, que indica qué versión tiene cargada el servicio, esta prueba comprueba que cada predicción incluya la versión exacta del modelo que la calculó.
>
> Esto permite mantener la trazabilidad de las predicciones y saber qué modelo produjo cada resultado.

> **Lo que respondió el servicio**
>
> - **Versión 2 (8 neuronas):** tarifa estimada de $70.03, con `version_modelo = "2"`.
> - **Versión 1 (64 neuronas):** tarifa estimada de $69.95, con `version_modelo = "1"`.
>
> Ambas predicciones utilizan los mismos datos del viaje de Midtown al aeropuerto, pero pueden producir tarifas diferentes porque corresponden a modelos entrenados con distintas arquitecturas.


## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el ciclo de vida del modelo de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1:** ¿qué versión quedó en producción, y por qué no la última que se registró?

>
> La versión 2 quedó en producción porque cumplió la regla de mejorar el recall respecto al modelo anterior, utilizando el umbral de 0.10.
>
> La versión 3, aunque fue la última registrada, fue rechazada porque no mejoró el recall de la versión que estaba en producción.
>
> Esto demuestra que no siempre se utiliza el modelo más reciente, sino el que cumple los criterios de evaluación establecidos.

**Respuesta 2:** la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?

>
> La regresión logística muy regularizada fue rechazada porque, aunque tenía la mayor precisión (precision), no mejoraba el recall, que era la métrica utilizada para decidir qué modelo pasaba a producción.
>
> Si las falsas alarmas fueran más costosas, cambiaría la regla para considerar la precision y los costos de falsos positivos y falsos negativos. También revisaría si el umbral de 0.10 sigue siendo adecuado.

**Respuesta 3:** abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?

>
> La explicación está guardada en MLflow, dentro de Models → fraude-pagos → Version 3.
>
> En las etiquetas (tags) aparece `validacion: rechazada` y `comparada_con: 2`.
>
> Esto permite saber que la versión 3 fue evaluada frente a la versión 2 y no fue aprobada para producción. Las métricas de evaluación permiten revisar el resultado que justificó esa decisión.

**Si terminas antes:** vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?

_(tu respuesta)_

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

_(tu respuesta)_

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

_(tu respuesta)_

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

>
> Aunque el servicio responda rápido y `/salud` indique que funciona correctamente, el modelo puede estar perdiendo precisión debido a cambios en los datos o en los patrones de comportamiento de los usuarios (*data drift* y *concept drift*).
>
> Para detectarlo, monitorearía continuamente sus predicciones y compararía las tarifas estimadas con las tarifas reales, utilizando métricas como el MAE. También revisaría si cambian las características de los viajes.
>
> Si el error aumenta, se podrían generar alertas y evaluar si es necesario reentrenar el modelo o volver a una versión anterior.
