# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

>
> No es suficiente monitorear la salud y el volumen de peticiones porque un servicio puede funcionar correctamente, pero producir predicciones cada vez menos precisas.
>
> Además del rendimiento técnico, debemos medir la calidad de las predicciones mediante métricas como MAE o RMSE, detectar cambios en los datos de entrada (data drift) y en las predicciones (prediction drift), y monitorear posibles problemas en el procesamiento de datos.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

>
> Cuando la verdad real (ground truth) tarda en llegar o no está disponible, el artículo propone utilizar métricas indirectas (proxy), principalmente:
>
> - **Data drift:** detectar cambios en la distribución de los datos de entrada respecto a los utilizados durante el entrenamiento.
> - **Prediction drift:** detectar cambios en la distribución de las predicciones del modelo.
>
> Estas métricas permiten identificar señales tempranas de posibles problemas, aunque no confirman por sí solas que el modelo esté perdiendo precisión.

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

>
> Aunque el servicio responda rápidamente y `/salud` indique que funciona correctamente, el modelo puede perder precisión con el tiempo debido a cambios en los datos o en la relación entre las variables.
>
> Para detectarlo, compararía las tarifas estimadas con las reales utilizando el MAE y monitorearía el data drift y el prediction drift. Si observo un aumento del error o cambios importantes, generaría alertas para evaluar si es necesario reentrenar el modelo o volver a una versión anterior.

## Ejercicio 1: la tarifa, instrumentada

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?

>
> Antes de completar los TODO, `/metricas` no proporcionaba métricas útiles y `desempeno.py` no podía evaluar el modelo porque faltaban los registros de predicciones.
>
> Por tanto, aunque los 1156 viajes recibieron una tarifa estimada, solamente podía afirmar que el servicio generaba predicciones, pero no que estas fueran precisas ni que su desempeño se mantuviera estable.

**Respuesta 2 (TODO 1 y 2):** antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?

>
> Antes de la simulación, esperaba una latencia p95 baja, de pocos milisegundos, y tres errores de validación debido a las peticiones incompletas.
>
> Después de ejecutar la simulación, obtuve una latencia p95 de 13.89 ms, 1159 peticiones en total, 3 errores de validación y ningún error del servidor.

**Respuesta 3 (TODO 3):** el servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?

>
> El sistema de cobros necesita `id_prediccion` para relacionar cada tarifa estimada con el cobro real correspondiente. Esto permite identificar qué predicción produjo cada tarifa y calcular posteriormente el error del modelo.
>
> Si solo guardáramos la fecha y la tarifa estimada, sería difícil identificar qué cobro corresponde a cada predicción, especialmente cuando existen varios viajes en el mismo momento. Esto podría generar asociaciones incorrectas y afectar el cálculo del MAE.

**Respuesta 4 (TODO 4):** el MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?

>
> Como el MAE de referencia de la versión 1 fue 1.17, esperaba que el error de cada semana de noviembre se mantuviera cercano a ese valor, siempre que los datos fueran similares a los utilizados durante el entrenamiento.
>
> No esperaba aumentos importantes entre semanas. Si el MAE aumentaba considerablemente, podría indicar cambios en los datos o en los patrones de las tarifas, lo que requeriría investigar el desempeño del modelo.

**Lo que mostró el monitoreo:**

>
> **Métricas del servicio:**
>
> - Peticiones totales: 1159.
> - Latencia p95: 13.89 ms.
> - Latencia p50: 10.75 ms.
> - Errores de validación (422): 3.
> - Errores del servidor (500): 0.
>
> **MAE por semana:**
>
> | Semana | Viajes | MAE | Veces el MAE de referencia |
> |---|---:|---:|---:|
> | 2026-11-02 | 291 | 1.1792 | 1.01 |
> | 2026-11-09 | 318 | 1.3403 | 1.15 |
> | 2026-11-16 | 308 | 4.2916 | 3.67 |
> | 2026-11-23 | 239 | 4.3042 | 3.68 |
>
> **Interpretación:**
>
> El servicio procesó correctamente las 1156 solicitudes válidas, con una latencia p95 de 13.89 ms y sin errores internos.
>
> Sin embargo, el MAE aumentó considerablemente a partir de la tercera semana, alcanzando aproximadamente 3.68 veces el valor de referencia.
>
> Esto demuestra que el servicio puede funcionar correctamente desde el punto de vista técnico, mientras la calidad de las predicciones se deteriora. Por eso es necesario monitorear tanto las métricas del sistema como el desempeño del modelo.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1:** el reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?

>
> El monitoreo generó tres tipos de alertas:
>
> - **Sistema:** el 10 de noviembre la latencia p95 alcanzó 78.2 ms, indicando una respuesta más lenta de lo habitual.
> - **Modelo (indirecta):** las semanas del 16 y 23 de noviembre la tasa de alertas disminuyó a 5.03% y 4.56%, respectivamente.
> - **Modelo:** la semana del 16 de noviembre el recall cayó a 0.276, lo que significa que solamente se detectó el 27.6% de los fraudes confirmados.
>
> Esto demuestra que debemos monitorear tanto el funcionamiento técnico del servicio como la calidad de sus predicciones.


**Respuesta 2:** la tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?

>
> La tasa de alertas comenzó a disminuir notablemente la semana del 16 de noviembre, pasando de 6.85% a 5.03%.
>
> Esta fue una señal indirecta de que el modelo podría estar detectando menos operaciones sospechosas, pero no era suficiente para confirmar una pérdida de desempeño.
>
> Cuando estuvieron disponibles los fraudes confirmados, el recall de esa semana fue de 27.6%, frente al 73.6% de la semana anterior.
>
> Esto confirmó que el modelo estaba dejando de detectar una proporción mucho mayor de fraudes.

**Respuesta 3:** ¿por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?
>
> No se calcula el recall de la semana del 23 de noviembre porque todavía no se considera una semana madura según el criterio de disponibilidad de los contracargos.
>
> Los fraudes reales pueden confirmarse días o semanas después de que ocurre el pago. Si calculáramos el recall antes de contar con esas confirmaciones completas, podríamos obtener una métrica incorrecta.
>
> Mientras tanto, podemos utilizar indicadores indirectos, como la tasa de alertas, para identificar posibles cambios en el comportamiento del modelo.

**Si terminas antes:** cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?

_(tu respuesta)_

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

_(tu respuesta)_

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

_(tu respuesta)_

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

>
> Lo que probablemente cambió fue la relación entre las características del viaje y la tarifa real, fenómeno conocido como *concept drift*. Aunque las zonas, distancias y horas siguen siendo similares, una misma combinación de características puede corresponder ahora a una tarifa diferente.
>
> No lo habría detectado observando únicamente los viajes que llegan, porque sus características no presentan cambios importantes (*data drift*).
>
> Para identificar el problema, necesitaría comparar las tarifas estimadas con las tarifas reales y monitorear el MAE, que aumentó aproximadamente cuatro veces desde el 16 de noviembre. Esto evidencia una pérdida de precisión y sugiere investigar un posible *concept drift*.
