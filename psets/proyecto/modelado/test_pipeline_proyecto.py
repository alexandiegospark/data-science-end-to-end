"""Pruebas de pipeline_proyecto.py. Desde la raiz del repositorio:

    pytest psets/proyecto -v

No leen data/processed/obt_muestra.parquet (en GitHub Actions no existe): cada
prueba arma sus propias filas, escritas a mano, y cuando hace falta un modelo usa
uno de prueba (DummyRegressor). Asi prueban el codigo y no los datos.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from pipeline_proyecto import (CATEGORICAS, COLUMNAS_PERFIL, NUMERICAS, OBJETIVO, YA_LISTAS,
                               PerfilEstacional, PerfilFueraDePliegue, agregar_features,
                               cargar_y_dividir, construir_preparacion)

COLUMNAS_MODELO = list(dict.fromkeys(NUMERICAS + CATEGORICAS + YA_LISTAS + COLUMNAS_PERFIL))


def filas_obt(n, **columnas):
    """n filas con la forma de la OBT: valores fijos razonables, y las columnas que se pasan."""
    base = {
        "estacion_codigo": ["001"] * n, "fecha": pd.to_datetime(["2026-03-02"] * n),
        "franja_key": [32.0] * n, "hora": [8.0] * n, "dia_semana": [1.0] * n,
        "latitud": [19.43] * n, "longitud": [-99.16] * n, "capacidad_actual": [27.0] * n,
        "tamano": ["Mediana (20-34)"] * n, "es_estacion_doble": [0.0] * n,
        "es_fin_de_semana": [0.0] * n, "es_feriado": [0.0] * n, "es_dia_laboral": [1.0] * n,
        "periodo_del_dia": ["Manana"] * n, "es_hora_pico": [1.0] * n,
        "salidas": [1.0] * n, "llegadas": [1.0] * n,
        "salidas_lag_15m": [1.0] * n, "llegadas_lag_15m": [1.0] * n,
        "salidas_ultima_hora": [4.0] * n, "llegadas_ultima_hora": [4.0] * n,
        "salidas_mismo_momento_ayer": [1.0] * n,
        "salidas_mismo_momento_semana_pasada": [1.0] * n,
        "llegadas_mismo_momento_semana_pasada": [1.0] * n,
        OBJETIVO: [3.0] * n,
    }
    base.update(columnas)
    return pd.DataFrame(base)


def test_el_objetivo_y_el_futuro_no_entran_al_modelo():
    assert OBJETIVO not in COLUMNAS_MODELO
    # Ninguna columna del futuro (t+1 ... t+4) ni del inventario GBFS (solo 6 dias).
    assert not [c for c in COLUMNAS_MODELO if c.startswith("y_")]
    gbfs = {"bicis_al_cierre", "anclajes_al_cierre", "n_snapshots", "tuvo_estado_critico",
            "pct_tiempo_vacia", "pct_tiempo_llena", "salidas_censuradas", "llegadas_censuradas"}
    assert not gbfs & set(COLUMNAS_MODELO)


def test_la_franja_queda_en_un_circulo():
    datos = agregar_features(filas_obt(4, franja_key=[0.0, 24.0, 48.0, 95.0]))
    # 00:00 -> (0, 1); 06:00 -> (1, 0); 12:00 -> (0, -1)
    assert datos["franja_sin"].tolist()[:3] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    assert datos["franja_cos"].tolist()[:3] == pytest.approx([1.0, 0.0, -1.0], abs=1e-12)
    # 23:45 queda tan cerca de 00:00 como 00:00 de 00:15.
    punto = datos[["franja_sin", "franja_cos"]].to_numpy()
    a_las_0015 = np.array([np.sin(2 * np.pi / 96), np.cos(2 * np.pi / 96)])
    assert np.linalg.norm(punto[3] - punto[0]) == pytest.approx(np.linalg.norm(a_las_0015 - punto[0]))


def test_el_perfil_da_lo_que_se_calcula_a_mano():
    # Dos estaciones a las 8 de un lunes: la A con 10 salidas en cada fila, la B con 0.
    # Media global = 5. Con m = 1 cada nivel promedia sus filas con 1 fila "prestada" del
    # nivel de arriba: (estacion, hora) -> (estacion, laboral, hora) -> (estacion, dia, hora).
    #   A: (20 + 5) / 3 = 25/3;  (20 + 25/3) / 3 = 85/9;  (20 + 85/9) / 3 = 265/27
    #   B: (0 + 5) / 3 = 5/3;    (0 + 5/3) / 3 = 5/9;     (0 + 5/9) / 3 = 5/27
    entrenamiento = filas_obt(4, estacion_codigo=["A", "A", "B", "B"])
    perfil = PerfilEstacional(m=1.0).fit(entrenamiento[COLUMNAS_PERFIL], [10.0, 10.0, 0.0, 0.0])
    nuevas = filas_obt(3, estacion_codigo=["A", "B", "C"])  # C nunca se vio: media global
    assert perfil.transform(nuevas[COLUMNAS_PERFIL]).ravel() == pytest.approx([265 / 27, 5 / 27, 5.0])


def test_el_perfil_fuera_de_pliegue_no_usa_el_objetivo_de_la_propia_fila():
    # Diez estaciones con una fila cada una: si una fila usara su propio objetivo,
    # cambiarlo cambiaria su perfil.
    entrenamiento = filas_obt(10, estacion_codigo=[f"E{i}" for i in range(10)])[COLUMNAS_PERFIL]
    y = np.arange(10, dtype=float)
    y_cambiado = y.copy()
    y_cambiado[0] = 1000.0

    antes = PerfilFueraDePliegue().fit_transform(entrenamiento, y).ravel()
    despues = PerfilFueraDePliegue().fit_transform(entrenamiento, y_cambiado).ravel()
    assert despues[0] == pytest.approx(antes[0])

    # El perfil normal (el que se usa al predecir) si lo usa: por eso es otro paso.
    normal_antes = PerfilEstacional().fit(entrenamiento, y).transform(entrenamiento).ravel()
    normal_despues = PerfilEstacional().fit(entrenamiento, y_cambiado).transform(entrenamiento).ravel()
    assert normal_despues[0] > normal_antes[0]


def test_la_division_es_por_fecha_y_purga_el_30_de_septiembre(tmp_path):
    fechas = ["2026-09-28", "2026-09-29", "2026-09-30", "2026-10-01", "2026-10-31", "2026-10-02"]
    datos = filas_obt(6, fecha=pd.to_datetime(fechas), **{OBJETIVO: [1.0, 2.0, 3.0, 4.0, 5.0, np.nan]})
    ruta = tmp_path / "obt_de_prueba.parquet"
    datos.to_parquet(ruta, index=False)

    X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir(ruta)
    assert y_ent.tolist() == [1.0, 2.0, 3.0]            # solo antes del 30 de septiembre
    assert y_prueba.tolist() == [4.0, 5.0]         # octubre, sin la fila sin objetivo
    assert 3.0 not in y_ent.tolist() + y_prueba.tolist()  # el 30-sep no esta en ninguno
    assert list(X_ent.columns) == COLUMNAS_MODELO and OBJETIVO not in X_prueba.columns


@pytest.mark.parametrize("fuera_de_pliegue", [False, True])
def test_la_preparacion_acepta_lo_que_no_vio_al_entrenar(fuera_de_pliegue):
    entrenamiento = agregar_features(filas_obt(
        6, estacion_codigo=["001", "001", "002", "002", "003", "003"],
        hora=[7.0, 8.0, 7.0, 8.0, 7.0, 8.0], salidas=[0.0, 2.0, 1.0, 3.0, 0.0, 5.0]))
    y = [1.0, 4.0, 2.0, 6.0, 0.0, 9.0]
    modelo = Pipeline([
        ("preparar", construir_preparacion(perfil_fuera_de_pliegue=fuera_de_pliegue)),
        ("modelo", DummyRegressor(strategy="mean")),
    ]).fit(entrenamiento[COLUMNAS_MODELO], y)

    # Una estacion nueva, un tamano y un periodo que no estaban, y un rezago faltante.
    nuevas = agregar_features(filas_obt(
        2, estacion_codigo=["999", "001"], tamano=["Grande (35+)", "Sin dato"],
        periodo_del_dia=["Noche", "Manana"], salidas_mismo_momento_semana_pasada=[np.nan, 2.0]))
    preparadas = modelo.named_steps["preparar"].transform(nuevas[COLUMNAS_MODELO])
    columnas_entrenamiento = modelo.named_steps["preparar"].transform(entrenamiento[COLUMNAS_MODELO]).shape[1]

    assert preparadas.shape == (2, columnas_entrenamiento)
    assert not np.isnan(preparadas).any()
    assert np.isfinite(modelo.predict(nuevas[COLUMNAS_MODELO])).all()
