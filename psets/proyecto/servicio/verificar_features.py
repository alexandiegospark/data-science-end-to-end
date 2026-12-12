"""Comprueba que el servicio arma las features igual que la OBT con que se entreno.

Toma filas reales de data/processed/obt_muestra.parquet, se queda solo con lo que
mandaria quien llama al servicio (estacion, cierre de la franja, datos del catalogo y
conteos), vuelve a armar las columnas con filas_para_predecir (la misma funcion que usa
servicio/api.py) y compara: columna por columna contra la OBT, y la prediccion del
modelo con las columnas de la OBT contra la prediccion con las columnas armadas.
Desde psets/proyecto/, despues de python servicio/exportar_modelo.py:

    python servicio/verificar_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from servicio import api  # noqa: E402  (carga el modelo y registra pipeline_proyecto)
from modelado.pipeline_proyecto import RUTA_DATOS, agregar_features, filas_para_predecir  # noqa: E402

CALENDARIO = ["franja_key", "hora", "dia_semana", "es_fin_de_semana", "es_feriado",
              "es_dia_laboral", "periodo_del_dia", "es_hora_pico", "tamano"]
LO_QUE_MANDA_QUIEN_LLAMA = ["estacion_codigo", "latitud", "longitud", "capacidad_actual",
                            "es_estacion_doble", "salidas", "llegadas", "salidas_lag_15m",
                            "llegadas_lag_15m", "salidas_ultima_hora", "llegadas_ultima_hora",
                            "salidas_mismo_momento_ayer", "salidas_mismo_momento_semana_pasada",
                            "llegadas_mismo_momento_semana_pasada"]

obt = pd.read_parquet(RUTA_DATOS).sample(20_000, random_state=1)
entrada = obt[LO_QUE_MANDA_QUIEN_LLAMA].copy()
# Como llegan por la API: numeros de Python (float64), no los float32 de la OBT.
numericas = entrada.select_dtypes(include="number").columns
entrada[numericas] = entrada[numericas].astype("float64")
# La franja t empieza en fecha + 15 * franja_key minutos y cierra 15 minutos despues.
entrada["cierre_franja"] = obt["fecha"] + pd.to_timedelta((obt["franja_key"] + 1) * 15, unit="min")
armadas = filas_para_predecir(entrada)

print(f"{len(obt):,} filas de la OBT, rearmadas desde lo que mandaria quien llama:")
diferencias = 0
for col in CALENDARIO + ["fecha"]:
    a, b = obt[col].astype(str).to_numpy(), armadas[col].astype(str).to_numpy()
    if col != "fecha" and col not in ("periodo_del_dia", "tamano"):
        a = obt[col].astype(float).to_numpy().astype(str)
        b = armadas[col].astype(float).to_numpy().astype(str)
    distintas = int((a != b).sum())
    diferencias += distintas
    print(f"  {col:20s} filas distintas: {distintas}")

if api.modelo is None:
    print("No hay servicio/modelo.joblib: corre python servicio/exportar_modelo.py para comparar predicciones.")
else:
    obt_con_features = agregar_features(obt)
    p_obt = api.modelo.predict(obt_con_features[api.COLUMNAS_MODELO])
    p_armada = api.modelo.predict(armadas[api.COLUMNAS_MODELO])
    distintas = int((p_obt != p_armada).sum())
    diferencias += distintas
    print(f"Prediccion con las columnas de la OBT vs. armadas por el servicio: {distintas} filas distintas, "
          f"diferencia maxima {np.abs(p_obt - p_armada).max():.2e} bicis")
print("RESULTADO:", "iguales" if diferencias == 0 else f"{diferencias} valores distintos")
