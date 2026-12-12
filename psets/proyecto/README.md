# [Nombre de tu proyecto]

> Este es el README de tu proyecto: reemplaza cada sección entre corchetes a medida que avanzas. Escríbelo para alguien que clona tu fork sin haber estado en clase y necesita entender qué hace el proyecto y correrlo, no como una nota para ti.

[Un párrafo: qué problema de negocio resuelve, para quién, y qué predice el modelo. Sale de tu propuesta del PSet 1, que está completa en `docs/`.]

**Métrica de éxito:** [la métrica de negocio y el umbral de decisión del PSet 1]

## Datos

| Fuente | Qué contiene | Cómo se obtiene | Dónde queda |
|---|---|---|---|
| OBT del pipeline del PSet 2 ([repo](https://github.com/Dmt-155lbs/PSet2-Ecobici-Pipeline)) | `ECOBICI.OBT.OBT_ESTACION_VENTANA` en Snowflake: estación × día × franja de 15 min, 682 estaciones, 1-sep-2025 a 31-oct-2026 (27,9 M filas, 36 columnas: calendario, flujo, rezagos, inventario GBFS y objetivos `y_*`) | `warehouse/exportar_obt.py` exporta el 5 % de las filas de cada día (~1,4 M filas) | `data/processed/obt_muestra.parquet` (+ `obt_muestra.json` con la fuente) |

Los datos no están en el repositorio. Para regenerar la muestra, desde `psets/proyecto/warehouse/`:

```
# Opción A: desde Snowflake (credenciales SNOWFLAKE_* en psets/proyecto/.env, que no se sube)
pip install "snowflake-connector-python[pandas]" python-dotenv
python exportar_obt.py

# Opción B: desde el cache data/obt.parquet del repo del PSet 3, sin tocar Snowflake
python exportar_obt.py --desde-parquet <ruta>/PSet3-Ecobici-MLflow/data/obt.parquet
```



## Cómo correr el pipeline de datos

[Los comandos, en orden y desde qué carpeta, para ir de la fuente al warehouse: levantar la infraestructura, construir la imagen, subir el flow a Kestra, limpiar, cargar y correr dbt. Cada paso dice qué archivo deja y dónde. Se completa con el PSet 2.]

## Cómo entrenar y evaluar el modelo

[Qué notebook corre cada etapa del modelado, en qué orden, y qué necesita levantado (MLflow). Se completa con el PSet 3.]

## Modelo final

[El modelo elegido, su `run_id` en MLflow y la métrica que lo sostiene. El razonamiento completo está en `docs/decision_modelo.md`. Se completa con el PSet 3.]

## Cómo correr el servicio

El modelo final (gradient boosting con el perfil estacional fuera de pliegue, `run_id` `e346287150e340eab48bbd6fc2940c8e` en el experimento `ecobici-rebalanceo` de MLflow) se sirve con una API de FastAPI en `servicio/`. El patrón de uso es por lotes (ver `docs/despliegue.md`): al cierre de cada franja de 15 minutos, un proceso programado llama a `/predecir/lote` con las 682 estaciones; `/predecir` responde una sola estación.

Todo se corre desde `psets/proyecto/`, con el servidor de MLflow del Codespace levantado (`bash .devcontainer/mlflow-server.sh` desde la raíz del repositorio).

**1. Exportar el modelo desde MLflow.** Deja `servicio/modelo.joblib` y `servicio/modelo_version.txt` (con el `run_id`), que no se suben a git:

```bash
cd psets/proyecto
python servicio/exportar_modelo.py
```

**2. Construir y levantar el contenedor.** La imagen se construye desde `psets/proyecto/` porque necesita `modelado/pipeline_proyecto.py` (las features) además de `servicio/`:

```bash
docker build -f servicio/Dockerfile -t servicio-ecobici .
docker run -d --name servicio-ecobici -p 8000:8000 servicio-ecobici
curl -s localhost:8000/salud
```

Para correrlo sin contenedor: `uvicorn servicio.api:app --port 8000`. La documentación interactiva queda en el puerto 8000, ruta `/docs`.

**3. Pedir una predicción.** Quien llama manda lo que conoce al cierre de la franja: la estación, la hora de cierre, los datos del catálogo y los conteos de salidas y llegadas que ya ocurrieron. El servicio arma el calendario, el tamaño de la estación y la franja en el círculo con `filas_para_predecir` y `agregar_features` de `modelado/pipeline_proyecto.py`.

```bash
curl -s -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{
  "estacion_codigo": "271-272", "cierre_franja": "2026-10-08T08:15:00",
  "latitud": 19.42, "longitud": -99.17, "capacidad_actual": 47, "es_estacion_doble": true,
  "salidas": 6, "llegadas": 2, "salidas_ultima_hora": 30, "llegadas_ultima_hora": 9,
  "salidas_lag_15m": 9, "llegadas_lag_15m": 3, "salidas_mismo_momento_ayer": 7,
  "salidas_mismo_momento_semana_pasada": 5, "llegadas_mismo_momento_semana_pasada": 1
}'
```

Respuesta del contenedor:

```json
{"estacion_codigo":"271-272","franja":"08:00","salidas_predichas_prox_60m":23.37,"version_modelo":"e346287150e340eab48bbd6fc2940c8e"}
```

La estación 271-272, una de las más concurridas, al cierre de la franja de 08:00 a 08:15 de un jueves: el modelo espera unas 23 salidas en la hora siguiente. `version_modelo` es el `run_id` de MLflow del modelo que respondió.

Una entrada sin un dato obligatorio, con un conteo negativo o con una hora que no cierra una franja (por ejemplo 08:07) recibe **422**, sin llegar al modelo; sin `modelo.joblib`, el servicio responde **503**.

**4. Pruebas.** Desde la raíz del repositorio, `pytest psets/proyecto -v` corre las pruebas del pipeline y del servicio, con datos escritos a mano y un modelo de prueba; GitHub Actions las corre en cada push. Con los datos en `data/processed/`, `python servicio/verificar_features.py` comprueba que el servicio arma las mismas columnas que la OBT y da la misma predicción.
