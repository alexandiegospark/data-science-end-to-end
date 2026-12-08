# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [SI] Corrí `cargar.py` sin resolver y leí el período provisional.
- [SI] TODO 1: el período sale de `arrival_date`.
- [SI] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [SI] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

> Con el período provisional, la validación comenzaba el 1 de julio de 2015. El entrenamiento incluía reservas con fechas de llegada hasta el 30 de abril de 2017. Si el modelo se utiliza por primera vez en enero de 2017, estaría aprendiendo de reservas futuras y de sus resultados de cancelación, información que todavía no estaría completamente disponible. Esto genera una fuga de información temporal y puede producir una evaluación poco realista del modelo.

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [SI] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [SI] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [SI] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [SI] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [SI] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

> La columna reservation_status explica los resultados perfectos de ambos modelos, debido a que contiene el estado final de la reserva. Su valor definitivo se conoce cuando se cancela la reserva, cuando el huésped no se presenta o cuando termina su estancia. Por tanto, utilizar esta variable para predecir cancelaciones genera una fuga de información, ya que el modelo accede a información que no necesariamente estaría disponible al momento de tomar la decisión de sobrevender.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

> El modelo ganador es Random Forest, con un umbral de 0,50 y un costo de validación de 421.900 euros. Frente a no sobrevender ninguna habitación, cuyo costo es de 673.600 euros, el modelo genera un ahorro estimado de 251.700 euros, equivalente al 37,37 %. Aunque presenta una precisión ligeramente inferior a la regresión logística, consigue un mayor recall y un menor costo económico, por lo que resulta más conveniente para el negocio.

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [SI] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [SI] TODO 7: la versión nueva tiene el alias `produccion`.
- [SI] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [SI] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

> registrar.py no eligió las corridas con costo cero porque únicamente considera las corridas de la última ejecución de entrenar.py, en la que se eliminó la variable que generaba fuga de información. Luego, selecciona la corrida con el menor costo de validación. Las columnas utilizadas durante el entrenamiento pueden consultarse en MLflow, accediendo a la versión asociada al alias produccion, siguiendo su corrida de origen y revisando el parámetro columnas.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [SI] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [SI] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [SI] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [SI] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

> La semana del 7 de agosto tiene 1.089 reservas de llegada, de las cuales el modelo recomienda sobrevender 236, equivalentes al 21,67 %. Sería necesario puntuar cada reserva en línea si el hotel necesitara tomar decisiones de sobreventa inmediatamente al recibir nuevas reservas, en lugar de esperar al procesamiento semanal del lunes.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

> Antes de incorporar los assert, pytest indicaba que la prueba había pasado (PASSED). Sin embargo, la prueba únicamente ejecutaba la función sin verificar si las decisiones de sobreventa respetaban el umbral. Por tanto, podía aprobar incluso si los resultados eran incorrectos. Al incorporar los assert, se comprueba que con un umbral de 0,30 se sobrevenden las tres reservas y con un umbral de 0,40 no se sobrevende ninguna.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [SI] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [SI] `con_decision`, sin `TODO`: sigue el docstring.
- [SI] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [SI] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

> Julio requiere un ajuste porque su PSI de 0,308 supera el límite de 0,25 y su recall de 47,3 % es inferior al mínimo permitido de 49,351 %. Agosto requiere un ajuste únicamente por la disminución del recall al 43,6 %. Ningún mes requiere retirar el modelo, porque en todos genera un ahorro económico frente a no utilizarlo. Durante los cuatro meses de producción, el ahorro estimado acumulado es de 274.100 euros, equivalente al 30,46 %.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

> El PSI de julio detecta un cambio en la distribución de lead_time, pero no permite distinguir si corresponde a una deriva inesperada o a un comportamiento estacional propio del verano. Compararía julio de 2017 contra los datos históricos de julio de 2015 y julio de 2016, utilizando los mismos intervalos para ambas distribuciones. De esta manera, reduciría el efecto de la estacionalidad y podría identificar cambios más relevantes en el comportamiento de las reservas.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

> Julio y agosto requieren revisión. En julio, por cada 100 reservas no canceladas de Portugal, aproximadamente 12,6 resultarían en reubicación, frente a 8,8 del resto. No eliminaría inmediatamente la variable country, sino que evaluaría modelos con y sin ella para determinar su impacto en el desempeño económico y en las diferencias entre grupos. También investigaría las posibles causas de estas diferencias. La decisión final debería tomarse conjuntamente entre el equipo de Ciencia de Datos, la gerencia y los responsables de ética y cumplimiento.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

> El modelo reduce los costos de sobreventa, pero requiere ajustes para mantener su desempeño y garantizar un trato equitativo a los huéspedes.

**El número que la sostiene, en euros, con su supuesto:**

> Entre mayo y agosto de 2017, el modelo generó un ahorro estimado de 274.100 euros, equivalente a una reducción del 30,46 % frente a no sobrevender ninguna habitación. Este resultado supone un costo de 200 euros por huésped reubicado y de 100 euros por habitación que queda vacía.

**La limitación que tienen que conocer:**

> Los ahorros corresponden a una simulación retrospectiva y no a beneficios financieros comprobados. Además, el modelo presenta una disminución del desempeño en julio y agosto, junto con mayores tasas de reubicación para los huéspedes de Portugal. Estas diferencias requieren investigación antes de atribuirlas a deriva conceptual o discriminación algorítmica.

**El pedido (qué decisión necesitas de ellos):**

> Solicito autorización para mantener el modelo de manera condicionada, revisar su umbral de decisión, evaluar su reentrenamiento con datos recientes e investigar las diferencias en las tasas de reubicación entre grupos antes de ampliar su utilización.

## Checklist final

- [ ] `python comprobar.py` dice `OK` en las cinco etapas.
- [ ] `pytest -v` pasa.
- [ ] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [ ] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

_(tu respuesta)_
