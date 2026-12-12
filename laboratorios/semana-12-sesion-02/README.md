# Semana 12, Sesión 2: Despliegue de modelos como servicio de predicción

> Objetivo de la sesión: exponer el modelo entrenado de tu proyecto como un servicio de predicción mediante una API, empaquetado en un contenedor, con pruebas de su contrato de entrada y salida.

**Lectura previa de esta sesión:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://towardsdatascience.com/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67/), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 5 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

Nada nuevo que instalar: FastAPI y uvicorn ya llegaron con el contenedor reconstruido la sesión pasada. Los laboratorios de hoy son scripts y un `Dockerfile`. El servicio escucha en el puerto 8000: cuando lo levantes, aparece en la pestaña **Ports** como "Servicio de predicción (Semana 12)", y su documentación interactiva queda en la ruta `/docs` de ese puerto.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué pasos separan un modelo entrenado en un notebook de un modelo que otra aplicación puede usar?**

>
> Primero debemos guardar el modelo entrenado, después crear una **API con FastAPI** que reciba los datos y devuelva las predicciones. Finalmente, debemos empaquetar la aplicación con Docker y desplegarla para que otros sistemas puedan utilizarla.
>
> Así, el modelo deja de funcionar únicamente en un notebook y se convierte en un servicio de predicción accesible para otras aplicaciones.


**¿Para qué usa el artículo un contenedor, si el servicio ya corre en la máquina de quien lo escribió?**

>
> El artículo utiliza **Docker** para empaquetar la aplicación junto con sus librerías y dependencias, asegurando que funcione de manera consistente en diferentes computadoras.
>
> Aunque el servicio funcione en nuestra máquina, podría fallar en otra por diferencias en las versiones de Python o las librerías. Docker ayuda a evitar estos problemas y facilita el despliegue.

## Pregunta de apertura

La sesión pasada, la app leía las tarifas de una tabla calculada de noche. Cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

>
> Necesitaríamos una **API de predicción online**, desarrollada con FastAPI, que permita consultar al modelo cuando un pasajero solicita un viaje nuevo.
>
> La app enviaría información como el origen, destino, distancia estimada, hora y número de pasajeros. La API utilizaría el modelo entrenado para calcular la tarifa y devolverla inmediatamente, sin depender de una tabla generada durante la noche.

## Ejercicio 1: la tarifa, como servicio

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`servicio.py`](./starter/ejercicio1/servicio.py) es una API de FastAPI con dos rutas: `/salud`, que dice si el servicio está vivo y tiene su modelo, y `/predecir`, que recibe un viaje como JSON y devuelve la tarifa estimada. El viaje llega como lo conoce la app (fecha y hora, zonas, distancia, pasajeros, método de pago), y [`features_taxis.py`](./starter/ejercicio1/features_taxis.py) calcula el resto de las features igual que se calcularon para entrenar. [`test_servicio.py`](./starter/ejercicio1/test_servicio.py) prueba la API sin levantarla, y el [`Dockerfile`](./starter/ejercicio1/Dockerfile) la empaqueta. Los 5 `TODO`: el esquema de entrada, la predicción, dos pruebas y el comando del contenedor.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
pytest -v
uvicorn servicio:app --port 8000
```

Con el servicio levantado, abre el puerto 8000 desde la pestaña **Ports**, agrega `/docs` a la dirección y prueba `/predecir` con **Try it out**. También desde otra terminal:

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"fecha_hora_inicio": "2026-11-05 08:30", "zona_origen": "Midtown", "zona_destino": "JFK Airport", "distancia_km": 26.4, "pasajeros": 2, "metodo_pago": "tarjeta"}'
```

**Respuesta 1 (antes de los TODO):** sin resolver, `/salud` dice que el modelo está cargado, `/predecir` responde 200 y `pytest` dice `3 passed`. ¿Qué de esa salida debería preocuparte?

>
> Aunque `/salud` indique que el modelo está cargado, `/predecir` responda 200 y las pruebas pasen, esto no garantiza que las predicciones sean correctas.
>
> Me preocuparía que el servicio acepte datos incorrectos o calcule las características de manera diferente al entrenamiento. Las pruebas pueden pasar sin detectar todos estos problemas.

**Respuesta 2 (TODO 1):** con el esquema completo, ¿qué esperas que responda el servicio a un viaje sin `distancia_km`? ¿Y a uno sin `zona_origen`?

>
> Si un viaje no tiene `distancia_km`, el servicio debería estimar la tarifa, porque este campo es opcional y el Pipeline reemplaza el valor faltante con la mediana aprendida.
>
> En cambio, si falta `zona_origen`, FastAPI debe rechazar la petición con un **error 422**, porque es un campo obligatorio.

**Respuesta 3 (TODO 2):** el modelo se entrenó con `hora_sin`, `hora_cos` y `es_hora_pico`, pero la app manda solo la fecha y hora. ¿Qué pasaría si el servicio calculara `es_hora_pico` con otras horas que las del entrenamiento?

>
> Si el servicio calcula `es_hora_pico` utilizando horarios diferentes a los del entrenamiento, el modelo recibiría información inconsistente con lo que aprendió.
>
> Esto podría generar tarifas incorrectas, aunque la API funcione. Por eso, debemos utilizar las mismas reglas de Feature Engineering durante el entrenamiento y la predicción.

**Respuesta 4 (TODO 3 y 4):** el código 422 del viaje sin zona de origen, ¿lo produce tu código o FastAPI? ¿La petición llega al modelo?

>
> El error **422 lo genera FastAPI automáticamente**, mediante la validación del esquema definido con Pydantic.
>
> La petición no llega al modelo porque FastAPI detecta que falta `zona_origen` antes de ejecutar la función `predecir()`. Esto evita procesar solicitudes incompletas.

**Respuesta 5 (TODO 5):** construye y corre la imagen con el `CMD` sin resolver (`docker build -t servicio-tarifa .` y `docker run -p 8000:8000 servicio-tarifa`). El log dice que uvicorn está corriendo, pero `curl localhost:8000/salud` falla. ¿Por qué?

>
> El problema ocurre porque Uvicorn, sin configurar el host, escucha por defecto en `127.0.0.1`, es decir, únicamente dentro del contenedor.
>
> Aunque Docker publique el puerto 8000, no puede acceder correctamente al servicio desde fuera del contenedor.
>
> Para solucionarlo utilizamos:
>
> `CMD ["uvicorn", "servicio:app", "--host", "0.0.0.0", "--port", "8000"]`
>
> Así, Uvicorn acepta conexiones externas al contenedor a través del puerto publicado.

**Lo que respondió el servicio:**

>
> - **Viaje de Midtown a JFK Airport:** la API devolvió
>   una tarifa estimada de **$69.9**, con código HTTP 200.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en el momento del pago

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). La sesión pasada, los pagos se revisaban al día siguiente. Ahora la empresa quiere decidir en el momento del cobro si un pago va a revisión. [`servicio_fraude.py`](./starter/ejercicio2/servicio_fraude.py) expone el mismo gradient boosting en `/evaluar_pago`, que devuelve la probabilidad de fraude y la decisión. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO` (el esquema, la probabilidad y la prueba del pago válido); el paso 4 (la decisión con el umbral) y el paso 5 (la prueba del pago sin monto) solo tienen un comentario. El `Dockerfile` ya está completo. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** levanta el servicio y evalúa dos pagos: uno de madrugada, por app, con tarjeta nueva, dos intentos fallidos y ningún viaje previo; otro de la tarde, con tarjeta conocida y 22 viajes previos. ¿Qué probabilidad y qué decisión recibió cada uno?

>
> Evalué dos pagos mediante la API de fraude.
>
> - **Pago 1:** realizado de madrugada, con tarjeta nueva, dos intentos fallidos y ningún viaje previo. Obtuvo una probabilidad de fraude de **99%** y la decisión `revisar = [True]`.
>
> - **Pago 2:** realizado en la tarde, con tarjeta conocida y 22 viajes previos. Obtuvo una probabilidad de fraude de **99%** y la decisión `revisar = [True]`.
>
> El modelo utiliza las características de cada pago para estimar su riesgo de fraude y decidir si necesita revisión manual.

**Respuesta 2:** el servicio devuelve la decisión (`revisar`) además de la probabilidad. ¿Qué gana la app con eso? ¿Qué tendría que cambiar si la empresa decide mañana que el umbral es 0.20?

>
> Al devolver `revisar` junto con la probabilidad, la app puede tomar una decisión inmediatamente sin tener que calcularla por separado.
>
> Si la empresa cambia el umbral de 0.10 a 0.20, solo debemos modificar `UMBRAL = 0.20` y reiniciar el servicio, reconstruyendo la imagen si usamos Docker. No es necesario volver a entrenar el modelo.

**Respuesta 3:** el mismo pago, evaluado por este servicio y por el lote de la sesión pasada, ¿da la misma probabilidad? ¿Qué tiene que ser igual en los dos para que así sea?

>
> El mismo pago debería obtener la misma probabilidad tanto en batch como en online, siempre que utilicen el mismo modelo entrenado, las mismas características y el mismo preprocesamiento.
>
> Esto es importante porque ambos sistemas deben mantener resultados consistentes, aunque realicen las predicciones en momentos diferentes.
>
> Batch: guardamos la probabilidad en un CSV para revisarla después.
>
> Online: recibimos la probabilidad inmediatamente mediante la API.


**Si terminas antes:** manda a `/evaluar_pago` un pago con `"monto": "cuarenta"`. ¿Qué responde el servicio, y qué línea de `servicio_fraude.py` produce esa respuesta?

>
> Si enviamos `"monto": "cuarenta"`, FastAPI devuelve un error **422**, porque espera un número y recibe un texto que no puede convertirse a `float`.
>
> La validación ocurre gracias a la declaración `monto: float` dentro de `class Pago(BaseModel)`.
>
> Pydantic detecta el dato incorrecto y FastAPI rechaza la petición antes de ejecutar el modelo.

## Ejercicio 3: el servicio de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el modelo final que registraste en MLflow (Semana 11). Esta vez no hay plantilla. Aunque tu proyecto se despliegue por lotes, el servicio también se construye: es la forma en que otro sistema (tu propio lote, un tablero, otra aplicación) le pide una predicción a tu modelo.

### Entregable 1: el servicio, en `psets/proyecto/servicio/`

- Un script que exporte tu modelo final desde MLflow a `servicio/modelo.joblib` (`mlflow.sklearn.load_model("runs:/<run_id>/modelo")` y `joblib.dump`). El archivo no se sube: se regenera con ese script.
- `servicio/api.py`, con `/salud` y una ruta de predicción. El esquema de entrada recibe los datos como los conoce quien llama, y el servicio calcula las features con las mismas funciones de tu `modelado/pipeline_proyecto.py`, importadas desde ahí (`from modelado.pipeline_proyecto import ...`), no copiadas.
- `servicio/Dockerfile` y `servicio/requirements.txt`, con la misma versión de scikit-learn con que entrenaste. La imagen se construye desde `psets/proyecto/`, porque necesita `modelado/` además de `servicio/`: `docker build -f servicio/Dockerfile -t <tu-servicio> .`

El servicio corre desde `psets/proyecto/`: `uvicorn servicio.api:app --port 8000`. El archivo [`psets/proyecto/conftest.py`](../../psets/proyecto/conftest.py) hace que las pruebas también encuentren `modelado/` desde ahí.

### Entregable 2: `servicio/test_api.py`

Al menos tres pruebas con `TestClient`: `/salud`, una predicción válida con un modelo de prueba (no tu `modelo.joblib`, que no existe en GitHub Actions) y una entrada inválida que recibe 422. El workflow de la sesión pasada ya corre todo lo que hay en `psets/proyecto`: en tu próximo push, GitHub corre también estas pruebas.

### Entregable 3: respuestas

En `proyecto/README.md`, agrega la sección **Cómo correr el servicio**: cómo se exporta el modelo, cómo se construye y se levanta el contenedor, y un ejemplo de petición con su respuesta.

**¿Qué datos recibe tu servicio, y cuáles de tus features calcula él mismo? ¿Cómo sabes que las calcula igual que en el entrenamiento?**

> El servicio ([`psets/proyecto/servicio/api.py`](../../psets/proyecto/servicio/api.py)) recibe lo que sabe el proceso que lo llama al cierre de cada franja de 15 minutos: el código de la estación, la fecha y hora de cierre de la franja (`cierre_franja`), los datos del catálogo de la estación (latitud, longitud, capacidad, si es doble) y los conteos que ya ocurrieron: salidas y llegadas de la franja que cerró y de la hora previa (obligatorios), y de la franja anterior, de ayer y de la semana pasada (pueden faltar; la preparación los imputa). Una entrada sin un dato obligatorio, con un conteo negativo o con una hora que no cierra una franja recibe 422.
>
> **Lo que calcula él mismo**, con `filas_para_predecir` y `agregar_features` importadas de `modelado/pipeline_proyecto.py`: la franja y la hora, el día de la semana, fin de semana, feriado, día laboral, periodo del día y hora pico (con las mismas reglas de `dim_fecha`, `dim_franja` y los feriados del dbt del PSet 2), el tamaño de la estación a partir de su capacidad (`dim_estacion`) y `franja_sin`/`franja_cos`. El perfil estacional no se calcula en cada petición: es una tabla que viene dentro del modelo, ajustada con el entrenamiento.
>
> **Cómo sé que las calcula igual:**
> * **Comparándolo con la OBT real.** [`servicio/verificar_features.py`](../../psets/proyecto/servicio/verificar_features.py) toma 20.000 filas de la OBT, se queda solo con lo que mandaría quien llama, rearma las columnas con la función del servicio y compara: **0 filas distintas** en las 10 columnas que calcula el servicio, y **0 predicciones distintas** del modelo final (diferencia máxima 0,00 bicis).
> * **La comparación encontró un error que ya está corregido.** En la primera versión las columnas coincidían, pero las predicciones diferían hasta en 5,8 bicis: la OBT guarda los números en `float32` y el servicio los recibía en `float64`; después del escalado diferían en la séptima cifra, y si un valor caía justo en un corte del gradient boosting, cambiaba la predicción, sobre todo con la latitud y la longitud de algunas estaciones. Ahora el servicio usa `float32` como la OBT.
> * **Las pruebas lo vigilan en cada push.** `servicio/test_api.py` comprueba el calendario de cuatro franjas conocidas (un jueves en hora pico, un sábado de noche, el feriado del 16 de septiembre y la última franja del día) y que los números lleguen en `float32`; GitHub Actions las corre junto con las del pipeline (15 en total).

**Pega una petición a tu servicio corriendo en el contenedor, y su respuesta:**

> Con el contenedor construido desde `psets/proyecto/` (`docker build -f servicio/Dockerfile -t servicio-ecobici .`) y levantado con `docker run -d --name servicio-ecobici -p 8000:8000 servicio-ecobici`:
>
> ```
> $ curl -s localhost:8000/salud
> {"estado":"ok","modelo_cargado":true,"version_modelo":"e346287150e340eab48bbd6fc2940c8e"}
>
> $ curl -s -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"estacion_codigo": "271-272", "cierre_franja": "2026-10-08T08:15:00", "latitud": 19.42, "longitud": -99.17, "capacidad_actual": 47, "es_estacion_doble": true, "salidas": 6, "llegadas": 2, "salidas_ultima_hora": 30, "llegadas_ultima_hora": 9, "salidas_lag_15m": 9, "llegadas_lag_15m": 3, "salidas_mismo_momento_ayer": 7, "salidas_mismo_momento_semana_pasada": 5, "llegadas_mismo_momento_semana_pasada": 1}'
> {"estacion_codigo":"271-272","franja":"08:00","salidas_predichas_prox_60m":23.37,"version_modelo":"e346287150e340eab48bbd6fc2940c8e"}
>
> $ curl -s -o /dev/null -w "codigo HTTP: %{http_code}\n" -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"estacion_codigo": "271-272", "cierre_franja": "2026-10-08T08:15:00"}'
> codigo HTTP: 422
> ```
>
> La estación 271-272, una de las más concurridas, al cierre de la franja de 08:00 a 08:15 de un jueves: el modelo espera unas 23 salidas en la hora siguiente, y la respuesta dice qué modelo la produjo (su `run_id` en MLflow). La petición sin los conteos obligatorios recibe 422 sin llegar al modelo.

## Antes de la próxima sesión

**Lectura:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

Tu servicio carga `modelo.joblib`, el archivo que exportaste hoy. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

>
> Para saber qué modelo produjo una predicción, guardaría un **identificador de versión del modelo** junto con cada resultado, además de registrar la fecha y los datos de la corrida en MLflow.
>
> Si el modelo nuevo resulta peor, podría recuperar la versión anterior guardada en MLflow y volver a desplegarla, sin necesidad de entrenarla nuevamente.
>
> Esto permite mantener la **trazabilidad de las predicciones** y realizar un *rollback* (volver a una versión anterior) cuando sea necesario, evitando perder los modelos anteriores al reemplazar `modelo.joblib`.
