# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

>
> La **deriva de datos (data drift)** ocurre cuando cambia la distribución de las características que recibe el modelo respecto a los datos utilizados durante el entrenamiento.
>
> Por ejemplo, si un modelo de tarifas fue entrenado principalmente con viajes cortos y comienza a recibir muchos viajes largos, existe data drift.
>
> La **deriva conceptual (concept drift)** ocurre cuando cambia la relación entre las características de entrada y la variable que queremos predecir.
>
> Por ejemplo, si un viaje de 10 km que antes costaba $20 ahora cuesta $25 debido a un cambio tarifario, aunque la distancia, zona y hora sean iguales.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

>
> Es importante monitorear ambas derivas porque pueden afectar la confiabilidad del modelo de distintas maneras.
>
> El data drift permite detectar cambios en los datos que recibe el modelo, incluso antes de observar una pérdida de precisión. El concept drift permite identificar cambios en la relación entre las variables que pueden deteriorar las predicciones, aunque los datos de entrada sigan siendo similares.
>
> Monitorear únicamente el desempeño permite detectar que el modelo está fallando, pero no necesariamente identificar qué cambió. Analizar ambas derivas ayuda a investigar las causas y decidir si es necesario actualizar o reentrenar el modelo.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

>
> Lo que probablemente cambió fue la relación entre las características del viaje y la tarifa real, es decir, un posible **concept drift**.
>
> Aunque los viajes mantienen las mismas zonas, distancias y horarios, las tarifas reales podrían haber cambiado, haciendo que el modelo se equivoque más.
>
> No lo habría detectado observando únicamente los datos de entrada, porque estos siguen siendo similares a los de entrenamiento. Para identificarlo, necesitaría comparar las tarifas estimadas con las reales mediante el MAE, que aumentó de aproximadamente 1.17 a 4.30 desde el 16 de noviembre.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

>
> Antes de medir las semanas normales, esperaba un PSI cercano a cero, porque los viajes mantienen características similares a los datos de entrenamiento. Sin embargo, no esperaba un valor exactamente igual a cero debido a la variabilidad aleatoria.
>
> Después de simular 200 semanas normales, obtuve un PSI máximo de 0.1214 para distancia y 0.1091 para zona. Esto demuestra que existe variación natural incluso cuando no hay deriva real.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

>
> En la semana de feriado esperaba que aumentara el PSI, porque habría más viajes relacionados con el aeropuerto, pero no necesariamente que aumentara el MAE.
>
> Los resultados mostraron un PSI de 0.1887 en distancia y 0.1964 en zona, mientras que el MAE fue 0.9694.
>
> En la semana del aumento tarifario del 20%, esperaba que el PSI se mantuviera bajo porque las características de los viajes no cambiaban, pero que el MAE aumentara.
>
> Esto se confirmó: el PSI fue de 0.0767 en distancia y 0.0615 en zona, mientras que el MAE aumentó a 4.1638. Esto es consistente con una deriva conceptual.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

>
> No, el modelo no empeoró durante el feriado con peso 8, aunque el PSI aumentó considerablemente.
>
> El PSI promedio fue de 0.5422 para distancia y 0.4193 para zona, mientras que el MAE disminuyó de 1.1919 en semanas sin aumento de peso a 0.9440.
>
> Esto demuestra que una deriva de datos no necesariamente reduce la precisión del modelo. Aunque cambie la distribución de los viajes, el modelo puede seguir realizando buenas predicciones.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

>
> Elegiría un umbral de PSI de 0.15 para activar la alerta cuando cualquiera de las dos características supere ese valor.
>
> Según la simulación, este umbral produce un 0% de falsas alarmas en las 200 semanas normales y detecta el 97.5% de las semanas de feriado con peso 4.
>
> Considero que representa un buen equilibrio entre evitar alertas innecesarias y detectar cambios importantes en los datos.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---:|---:|---:|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 | 0.1887 | 0.1964 | 0.9694 |
| Aumento de 20% | 0.0767 | 0.0615 | 4.1638 |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

>
> Después de la semana normal, `/deriva` mostró un PSI de 0.0534 para distancia y 0.0546 para zona, sin activar ninguna alerta.
>
> En la semana de feriado, el PSI aumentó a 0.2580 para distancia y 0.2211 para zona, activando la alerta porque ambos valores superaron el umbral de 0.15.
>
> En la semana del aumento tarifario, el PSI fue de 0.0578 y 0.0477, por lo que no se activó ninguna alerta.
>
> La alerta que faltó fue la del aumento tarifario, ya que el modelo puede empeorar aunque los datos de entrada permanezcan similares.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

>
> La alerta que habría detectado el problema es la del MAE, implementada en la sesión anterior.
>
> Esta compara las tarifas estimadas con las tarifas reales para identificar si el modelo está perdiendo precisión.
>
> Sin embargo, tarda más porque necesita conocer los cobros reales, mientras que el PSI puede calcularse inmediatamente con las características de los viajes.


**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

>
> El equipo combinaría las alertas de PSI y MAE para identificar el tipo de problema:
>
> - **PSI alto y MAE estable:** existe deriva de datos, pero no necesariamente afecta la precisión. Revisaría los cambios en las características de los viajes y continuaría monitoreando.
>
> - **PSI bajo y MAE alto:** es una señal de posible deriva conceptual. Investigaría si cambió la relación entre las características y las tarifas reales, y evaluaría reentrenar el modelo.
>
> - **PSI alto y MAE alto:** existe deriva de datos acompañada de pérdida de precisión. Investigaría las causas y evaluaría actualizar el modelo.
>
> - **PSI bajo y MAE estable:** no hay señales importantes de deriva ni deterioro del desempeño, por lo que mantendría el monitoreo habitual.
>
> Estas reglas permiten detectar posibles problemas y orientar su investigación, aunque las métricas por sí solas no confirman definitivamente la causa.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

_(tu respuesta)_

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

_(tu respuesta)_

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

_(tu respuesta)_

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

>
> **A otro científico de datos:** "Implementamos un servicio de predicción con modelos versionados y monitoreo mediante PSI, MAE y p95 para detectar cambios en los datos, deterioro del modelo y problemas de rendimiento".
>
> **A quien paga la factura:** "Nuestro sistema permite identificar cuándo las predicciones de tarifas dejan de ser confiables, para tomar medidas a tiempo y reducir el riesgo de decisiones basadas en estimaciones incorrectas".
>
> La diferencia es que al científico de datos le explicaría cómo funciona el sistema y cómo evaluamos su desempeño, mientras que a quien financia el proyecto le explicaría qué problema resuelve, qué beneficios ofrece y por qué vale la pena mantenerlo.
