"""Servicio de prediccion del rebalanceo de Ecobici: el modelo final detras de una API.

El modelo se despliega por lotes (docs/despliegue.md): al cierre de cada franja de
15 minutos, un proceso programado llama a /predecir/lote con las 682 estaciones.
/predecir responde una sola estacion, para una consulta puntual. Desde psets/proyecto/,
despues de python servicio/exportar_modelo.py:

    uvicorn servicio.api:app --port 8000

La documentacion interactiva queda en el puerto 8000, ruta /docs.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

import modelado.pipeline_proyecto as pipeline_proyecto
from modelado.pipeline_proyecto import CATEGORICAS, COLUMNAS_PERFIL, NUMERICAS, YA_LISTAS, filas_para_predecir

# El modelo se entreno desde modelado/, donde el modulo se llamaba "pipeline_proyecto" a
# secas, y joblib lo busca con ese nombre al cargarlo. Se registra el mismo modulo bajo
# los dos nombres: el servicio usa exactamente el codigo de modelado/, no una copia.
sys.modules.setdefault("pipeline_proyecto", pipeline_proyecto)

AQUI = Path(__file__).resolve().parent
RUTA_MODELO = Path(os.environ.get("RUTA_MODELO", AQUI / "modelo.joblib"))
RUTA_VERSION = RUTA_MODELO.with_name("modelo_version.txt")
COLUMNAS_MODELO = list(dict.fromkeys(NUMERICAS + CATEGORICAS + YA_LISTAS + COLUMNAS_PERFIL))

# Se carga una sola vez, al arrancar: leer el archivo tarda mucho mas que predecir.
modelo = joblib.load(RUTA_MODELO) if RUTA_MODELO.exists() else None
version_modelo = RUTA_VERSION.read_text().strip() if RUTA_VERSION.exists() else "desconocida"

app = FastAPI(title="Salidas de Ecobici en la hora siguiente")

class Estacion(BaseModel):
    """Lo que sabe quien pide la prediccion, al cierre de una franja de 15 minutos."""

    estacion_codigo: str = Field(min_length=1, examples=["271-272"])
    cierre_franja: datetime = Field(
        description="Fecha y hora de Ciudad de Mexico en que cierra la franja: 08:15 cierra la de 08:00 a 08:15",
        examples=["2026-10-08T08:15:00"])
    # Del catalogo de estaciones (dim_estacion). Pueden faltar: la preparacion imputa.
    latitud: float | None = Field(default=None, ge=19.0, le=20.0)
    longitud: float | None = Field(default=None, ge=-99.5, le=-98.8)
    capacidad_actual: float | None = Field(default=None, gt=0)
    es_estacion_doble: bool = False
    # Lo que ya ocurrio: la franja que acaba de cerrar y la hora previa son obligatorias.
    salidas: int = Field(ge=0, description="salidas en la franja que acaba de cerrar")
    llegadas: int = Field(ge=0, description="llegadas en la franja que acaba de cerrar")
    salidas_ultima_hora: int = Field(ge=0, description="salidas de las 4 franjas anteriores a la que cierra")
    llegadas_ultima_hora: int = Field(ge=0, description="llegadas de las 4 franjas anteriores a la que cierra")
    # Rezagos que pueden faltar (al inicio de la serie, o si se cayo la captura).
    salidas_lag_15m: int | None = Field(default=None, ge=0)
    llegadas_lag_15m: int | None = Field(default=None, ge=0)
    salidas_mismo_momento_ayer: int | None = Field(default=None, ge=0)
    salidas_mismo_momento_semana_pasada: int | None = Field(default=None, ge=0)
    llegadas_mismo_momento_semana_pasada: int | None = Field(default=None, ge=0)

    @field_validator("cierre_franja")
    @classmethod
    def cierre_en_un_cuarto_de_hora(cls, valor):
        if valor.minute % 15 or valor.second or valor.microsecond:
            raise ValueError("las franjas cierran en :00, :15, :30 o :45 exactos")
        return valor


class Lote(BaseModel):
    estaciones: list[Estacion] = Field(min_length=1, max_length=1000)


def predecir_filas(estaciones):
    """Arma las features con modelado/pipeline_proyecto.py y predice."""
    if modelo is None:
        raise HTTPException(status_code=503, detail="No hay modelo cargado: corre servicio/exportar_modelo.py")
    entrada = pd.DataFrame([e.model_dump() for e in estaciones])
    datos = filas_para_predecir(entrada)
    # Un conteo no puede ser negativo: el modelo a veces da -0.1 en la madrugada.
    prediccion = np.clip(modelo.predict(datos[COLUMNAS_MODELO]), 0, None)
    return [
        {
            "estacion_codigo": fila.estacion_codigo,
            "franja": f"{int(fila.franja_key) // 4:02d}:{15 * (int(fila.franja_key) % 4):02d}",
            "salidas_predichas_prox_60m": round(float(p), 2),
            "version_modelo": version_modelo,
        }
        for fila, p in zip(datos.itertuples(), prediccion)
    ]


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None, "version_modelo": version_modelo}


@app.post("/predecir")
def predecir(estacion: Estacion):
    return predecir_filas([estacion])[0]


@app.post("/predecir/lote")
def predecir_lote(lote: Lote):
    return {"predicciones": predecir_filas(lote.estaciones)}
