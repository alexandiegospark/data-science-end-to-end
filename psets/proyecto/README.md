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

[Cómo se construye y se levanta el contenedor de `servicio/`, qué versión del modelo carga desde el registro, y un ejemplo de petición con su respuesta. Se completa con el PSet 4.]
