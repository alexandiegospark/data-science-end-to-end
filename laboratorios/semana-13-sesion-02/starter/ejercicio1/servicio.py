"""Servicio de prediccion de la tarifa, instrumentado.

Ademas de responder la tarifa, mide cuanto tarda cada prediccion y con
que codigo responde (las metricas del sistema, en /metricas), y guarda
cada prediccion en predicciones.jsonl, para medir despues cuanto se
equivoco el modelo cuando llegue la tarifa cobrada (desempeno.py).

    uvicorn servicio:app --port 8000
"""

import json
import os
import time
import uuid
from datetime import datetime
from threading import Lock

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel

from features_taxis import agregar_features
from preparacion_taxis import CATEGORICAS, NUMERICAS, YA_LISTAS

RUTA_MODELO = "modelo_tarifa.joblib"
RUTA_VERSION = "modelo_version.txt"
RUTA_REGISTRO = os.environ.get("RUTA_REGISTRO", "predicciones.jsonl")

modelo = None
version_modelo = None
if os.path.exists(RUTA_MODELO):
    modelo = joblib.load(RUTA_MODELO)
    with open(RUTA_VERSION) as archivo:
        version_modelo = archivo.read().strip()


class Metricas:
    """Las metricas del sistema, en memoria: una latencia y un codigo por
    cada peticion a /predecir."""

    def __init__(self):
        # PROTEGER LA CONCURRENCIA OJO. TRANSPORTE EN TIEMPO REAL
        self._lock = Lock()
        self.latencias_ms = []
        self.codigos = []

    def registrar(self, latencia_ms, codigo):
        with self._lock:
            self.latencias_ms.append(latencia_ms)
            self.codigos.append(codigo)

    def resumen(self):
        # TODO 2: devuelve un diccionario con "peticiones" (cuantas hubo),
        # "errores_validacion" (cuantas respondieron 422), "errores_servidor"
        # (cuantas respondieron 500 o mas), y "latencia_p50_ms" y
        # "latencia_p95_ms" (np.percentile, redondeadas a 2 decimales).
        # Sin peticiones, las dos latencias son None.
        with self._lock:
            latencias = self.latencias_ms.copy()
            codigos = self.codigos.copy()
        p50 = p95 = None
        if latencias:
            p50 = round(float(np.percentile(latencias, 50)), 2)
            p95 = round(float(np.percentile(latencias, 95)), 2)
        errores_validacion = sum(codigo == 422 for codigo in codigos)
        errores_servidor = sum(codigo >= 500 for codigo in codigos)

        # CAPA DE METRICAS DE MONITOREO
        return {
            "peticiones": len(codigos),
            "errores_validacion": errores_validacion,
            "errores_servidor": errores_servidor,
            "latencia_p50_ms": p50,
            "latencia_p95_ms": p95,
        }


metricas = Metricas()
app = FastAPI(title="Tarifa estimada de taxis")


# TODA PETICION VA A CAPTURAR ESTA FUNCION SE EJECUTA APARTE EJECUCION DE PROCESO, UN PROCESOS PUEDE TENER MULTI HILOS
# UNI PROCESO MULTI HILO (FASTAPI)
# DECORADOR RAPER
# QUE RUTA VOY A CAPTURAR LA DATA QUE YO NECESITO. EL END POINT ME IMPORTA AQUI PREDECIR
@app.middleware("http")
async def medir(request: Request, call_next):
    """Corre alrededor de cada peticion: lo que esta antes de call_next
    pasa antes de la ruta, y lo que esta despues, cuando ya hay respuesta."""
    # QUE ES EL HEADER EL REQUEST
    # LO QUE CONTINUE ADELANTE
    # LANZZA EL HILO Y LO ESPERO QUE TERMINE
    if request.url.path != "/predecir":
        return await call_next(request)
    # TODO 1: toma el tiempo antes y despues de call_next con time.perf_counter(),
    # y registra en metricas la latencia en milisegundos y el codigo de la
    # respuesta (respuesta.status_code).

    # TIEMPO DE RESPUESTA DE LA RUTA, NO EL TIEMPO QUE ESTA VIAJANDO POR RED

    inicio = time.perf_counter()

    # DEBO ESPERAR QUE EL HILO TERMINE
    codigo = 500
    try:
        resultado = await call_next(request)
        codigo = resultado.status_code
        return resultado
    finally:
        tiempo_respuesta = (time.perf_counter() - inicio) * 1000
        # Guarde en tiempo real, lo que ya hice lo mando
        metricas.registrar(tiempo_respuesta, codigo)


class Viaje(BaseModel):
    """Lo que la app sabe de un viaje antes de que empiece."""
    fecha_hora_inicio: datetime
    zona_origen: str
    zona_destino: str
    distancia_km: float | None = None
    pasajeros: float | None = None
    metodo_pago: str | None = None


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None, "version_modelo": version_modelo}


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()


@app.post("/predecir")
def predecir(viaje: Viaje):
    datos = agregar_features(pd.DataFrame([viaje.model_dump()]))
    tarifa = round(float(modelo.predict(datos[NUMERICAS + YA_LISTAS + CATEGORICAS])[0]), 2)
    id_prediccion = uuid.uuid4().hex
    # TODO 3: agrega una linea a RUTA_REGISTRO (abre el archivo con "a") con
    # json.dumps de un diccionario con id_prediccion, "momento"
    # (datetime.now().isoformat()), version_modelo, los campos del viaje
    # (viaje.model_dump(mode="json")) y "tarifa_estimada".

    #TENER TRASAVILIDAD DE LA PREDICCION Y LUEGO CONECTARLO CON LA VERDAD

    registro_prediccion = {
        # Lo propago por la respuesta y algo pasa con la verdad
        "id_prediccion": id_prediccion,
        "momento": datetime.now().isoformat(),
        "version_modelo": version_modelo,
        # Contrato de datos. Me regresa en string. Lo guardo en una base de dato
        **viaje.model_dump(mode="json"),
        "tarifa_estimada": tarifa,
    }

    with open(RUTA_REGISTRO, "a") as archivo:
        archivo.write(json.dumps(registro_prediccion) + "\n")

    return {"id_prediccion": id_prediccion, "tarifa_estimada": tarifa, "version_modelo": version_modelo}
