# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

>
> El artículo divide el ciclo de vida de un modelo en cinco fases:
>
> 1. Desarrollo y entrenamiento.
> 2. Evaluación y pruebas.
> 3. Despliegue y monitoreo.
> 4. Mantenimiento y mejora continua.
> 5. Retiro y desactivación.
>
> El modelo debe retirarse cuando queda obsoleto o deja de cumplir las regulaciones aplicables.
>
> Al retirarlo, se deben documentar las razones, gestionar adecuadamente la conservación o eliminación de los datos y mantener los registros necesarios para futuras auditorías.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

>
> No, esos criterios son generales y no son suficientes para decidir cuándo apagar un modelo durante su operación.
>
> También necesitamos definir condiciones medibles, como un deterioro sostenido del desempeño, errores que superen un umbral establecido o riesgos importantes para el negocio.
>
> Estas condiciones deben permitir decidir cuándo investigar, actualizar o suspender temporalmente el modelo, sin esperar a que quede definitivamente obsoleto.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

>
> Apagaría temporalmente el modelo si el monitoreo muestra un deterioro sostenido de su desempeño y sus predicciones generan errores importantes que afectan las decisiones del negocio.
>
> En ese caso, utilizaría una versión anterior confiable o el método tradicional mientras investigamos y corregimos el problema.
>
> Deberían ser informados el equipo de Ciencia de Datos, los responsables de operaciones y la gerencia, porque la suspensión tiene consecuencias técnicas y económicas.
>

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

>
> Según el criterio establecido, no apagaría el modelo inmediatamente el 16 de noviembre, sino que primero intentaría ajustarlo. Esa semana, el 47.1% de los pasajeros pagó más de un 20% sobre la tarifa estimada, superando el umbral del 25%.
>
> Apagarlo inmediatamente permitiría evitar más estimaciones incorrectas, pero también podría interrumpir el servicio por un deterioro temporal.
>
> Esperar hasta la siguiente semana permite comprobar si el problema persiste, aunque implica que más pasajeros podrían recibir estimaciones incorrectas. Como el 23 de noviembre el porcentaje continuó elevado (46.4%), el criterio indica retirar el modelo.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

>
> No necesariamente. Aunque antes del 16 de noviembre solo el 4.4% de los pasajeros pagaba más de un 20% sobre lo estimado, este promedio podía ocultar diferencias entre zonas.
>
> Esperaría que las zonas con menos representación en el entrenamiento o con características particulares de sus viajes presentaran mayores errores.
>
> Los resultados mostraron que Harlem tenía un 10.3% de pasajeros afectados en 39 viajes, más del doble del promedio general (4.4%). Por eso, esta zona requiere una revisión específica, aunque el desempeño general del modelo pareciera aceptable.


**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

>
> Cuando el script indica `retirar` en la semana del 23 de noviembre, el equipo debe desactivar el modelo de producción para evitar que continúe generando estimaciones poco confiables.
>
> Se debe informar al equipo de Ciencia de Datos, a operaciones y a los responsables del servicio, además de investigar las causas del deterioro.
>
> A partir de ese momento, el pasajero debería recibir una estimación calculada mediante una versión anterior validada o un método alternativo confiable. Si no existe una alternativa segura, la aplicación debería indicar que la estimación no está disponible temporalmente, en lugar de mostrar una tarifa potencialmente incorrecta.
>
> El modelo solo debería regresar a producción después de corregir el problema y verificar que cumple nuevamente los criterios de desempeño establecidos.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

>
> En la semana del 23 de noviembre, el script indicó `esperar`, aunque el recall fue de 0.394 y el costo estimado alcanzó los $1,717.
>
> Esto ocurre porque, al 14 de diciembre, esa semana todavía no se considera madura debido al retraso en la confirmación de los contracargos.
>
> Aunque existen señales de deterioro, todavía no hay información suficientemente completa para tomar una decisión definitiva de ajuste o retirada.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

>
> El grupo que requiere revisión es el de las tarjetas extranjeras.
>
> Antes del 16 de noviembre, de cada 100 compras legítimas realizadas con tarjetas extranjeras, aproximadamente 10 eran enviadas a revisión incorrectamente (9.8%).
>
> En comparación, en el total de pagos legítimos, aproximadamente 3 o 4 de cada 100 eran enviados a revisión incorrectamente (3.5%).
>
> Esto significa que las tarjetas extranjeras presentan una tasa de falsas alarmas aproximadamente 2.8 veces mayor que el promedio general, por lo que requieren una investigación específica.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

>
> Recomendaría investigar y ajustar el modelo para reducir las falsas alarmas en las tarjetas extranjeras, pero no retirarlo inmediatamente.
>
> Aunque el recall general era relativamente bueno (0.767 y 0.736), este resultado ocultaba que las tarjetas extranjeras recibían más revisiones incorrectas que el promedio.
>
> La decisión debería involucrar al equipo de Ciencia de Datos, operaciones y los responsables de riesgos.
>
> Para decidir, necesitarían conocer la cantidad de clientes afectados, el costo de las revisiones innecesarias y cómo un posible ajuste afectaría la capacidad del modelo para detectar fraudes.
>
> Antes de aplicar cambios, verificaría que la reducción de falsas alarmas no provoque un aumento importante de los fraudes no detectados.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

_(tu respuesta)_

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

_(tu respuesta)_

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

_(tu respuesta)_

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
