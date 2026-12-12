"""Pruebas del servicio. Desde la raiz del repositorio:

    pytest psets/proyecto -v

No usan servicio/modelo.joblib (en GitHub Actions no existe): cada prueba pone en
el servicio un modelo de prueba, la preparacion real con un DummyRegressor que
siempre predice 4 bicis, entrenado con 6 filas escritas a mano (el perfil fuera
de pliegue necesita al menos 5).
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import construir_preparacion, filas_para_predecir
from servicio import api

# Lo que manda quien llama: la estacion 271-272 al cierre de la franja de 08:00 a 08:15
# de un jueves de octubre.
ESTACION = {
    "estacion_codigo": "271-272",
    "cierre_franja": "2026-10-08T08:15:00",
    "latitud": 19.42, "longitud": -99.17, "capacidad_actual": 47, "es_estacion_doble": True,
    "salidas": 6, "llegadas": 2, "salidas_ultima_hora": 30, "llegadas_ultima_hora": 9,
    "salidas_lag_15m": 9, "llegadas_lag_15m": 3,
    "salidas_mismo_momento_ayer": 7, "salidas_mismo_momento_semana_pasada": 5,
    "llegadas_mismo_momento_semana_pasada": 1,
}


@pytest.fixture
def cliente(monkeypatch):
    entrenamiento = filas_para_predecir(pd.DataFrame([
        {**ESTACION, "estacion_codigo": codigo, "cierre_franja": cierre}
        for codigo in ["001", "002", "003"] for cierre in ["2026-03-02T07:15:00", "2026-03-07T13:00:00"]
    ]))
    modelo_de_prueba = Pipeline([
        ("preparar", construir_preparacion(perfil_fuera_de_pliegue=True)),
        ("modelo", DummyRegressor(strategy="constant", constant=4.0)),
    ]).fit(entrenamiento[api.COLUMNAS_MODELO], [3.0, 1.0, 5.0, 2.0, 0.0, 4.0])
    monkeypatch.setattr(api, "modelo", modelo_de_prueba)
    monkeypatch.setattr(api, "version_modelo", "modelo-de-prueba")
    return TestClient(api.app)


def test_salud_dice_si_hay_modelo(cliente, monkeypatch):
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "modelo-de-prueba"}

    monkeypatch.setattr(api, "modelo", None)
    assert cliente.get("/salud").json()["modelo_cargado"] is False
    # Sin modelo no hay prediccion, pero tampoco una excepcion: 503.
    assert cliente.post("/predecir", json=ESTACION).status_code == 503


def test_una_prediccion_valida(cliente):
    respuesta = cliente.post("/predecir", json=ESTACION)
    assert respuesta.status_code == 200
    assert respuesta.json() == {
        "estacion_codigo": "271-272",
        "franja": "08:00",                      # la franja que cerro a las 08:15
        "salidas_predichas_prox_60m": 4.0,
        "version_modelo": "modelo-de-prueba",
    }


def test_un_lote_con_una_estacion_nueva_y_rezagos_faltantes(cliente):
    nueva = {**ESTACION, "estacion_codigo": "999", "capacidad_actual": None,
             "salidas_mismo_momento_ayer": None, "salidas_lag_15m": None}
    respuesta = cliente.post("/predecir/lote", json={"estaciones": [ESTACION, nueva]})
    assert respuesta.status_code == 200
    predicciones = respuesta.json()["predicciones"]
    assert [p["estacion_codigo"] for p in predicciones] == ["271-272", "999"]
    assert all(p["salidas_predichas_prox_60m"] == 4.0 for p in predicciones)


SIN_SALIDAS = {k: v for k, v in ESTACION.items() if k != "salidas"}


@pytest.mark.parametrize("estacion", [
    SIN_SALIDAS,                                             # falta un dato obligatorio
    {**ESTACION, "salidas": -3},                             # un conteo negativo
    {**ESTACION, "cierre_franja": "2026-10-08T08:07:00"},    # una franja no cierra a las 08:07
    {**ESTACION, "cierre_franja": "ayer en la manana"},      # no es una fecha
], ids=["falta_salidas", "conteo_negativo", "cierre_fuera_de_cuarto", "fecha_invalida"])
def test_una_entrada_invalida_recibe_422(cliente, estacion):
    respuesta = cliente.post("/predecir", json=estacion)
    assert respuesta.status_code == 422
    assert "detail" in respuesta.json()   # FastAPI dice que campo esta mal, sin llegar al modelo


def test_el_servicio_arma_el_calendario_igual_que_la_obt():
    # Valores de la OBT del PSet 2 para estas franjas (dim_fecha y dim_franja).
    filas = filas_para_predecir(pd.DataFrame([
        {**ESTACION, "cierre_franja": "2026-10-08T08:15:00"},   # jueves 08:00, hora pico
        {**ESTACION, "cierre_franja": "2025-10-25T20:15:00"},   # sabado 20:00
        {**ESTACION, "cierre_franja": "2026-09-16T13:00:00"},   # feriado (Independencia), 12:45
        {**ESTACION, "cierre_franja": "2026-10-09T00:00:00"},   # cierra la ultima franja del jueves
    ]))
    assert filas["dia_semana"].tolist() == [4, 6, 3, 4]
    assert filas["franja_key"].tolist() == [32, 80, 51, 95]
    assert filas["es_dia_laboral"].tolist() == [1, 0, 0, 1]
    assert filas["es_feriado"].tolist() == [0, 0, 1, 0]
    assert filas["periodo_del_dia"].tolist() == ["Manana", "Noche", "Mediodia", "Noche"]
    assert filas["es_hora_pico"].tolist() == [1, 0, 0, 0]
    assert str(filas["fecha"].iloc[3].date()) == "2026-10-08"
    assert filas["tamano"].iloc[0] == "Grande (35+)"
    # Los numeros en float32, como en la OBT: con float64 el modelo puede predecir distinto.
    assert (filas[["salidas", "latitud", "hora", "franja_sin"]].dtypes == "float32").all()
