"""Preparacion de los datos del proyecto Ecobici, lista para produccion.

Las features que decidi en features_proyecto.ipynb viven aqui, dentro de
funciones. Desde la Semana 10, los notebooks de experimentos importan este
archivo en vez de copiar el codigo:

    from pipeline_proyecto import cargar_y_dividir, construir_preparacion

Para comprobar que corre de principio a fin, sin notebook (desde
psets/proyecto/modelado/):

    python3 pipeline_proyecto.py

Momento de la prediccion: al cierre de cada franja de 15 minutos t se
predicen las salidas de la estacion en las franjas t+1 ... t+4 (la hora
siguiente). Todas las columnas de entrada existen al cierre de t.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# La misma muestra de la OBT que usan los notebooks de exploracion y features.
# La ruta se arma desde la carpeta de este archivo, asi funciona igual desde
# una terminal que desde un notebook que lo importa.
RUTA_DATOS = Path(__file__).resolve().parent / "../data/processed/obt_muestra.parquet"

OBJETIVO = "y_salidas_prox_60m"

# Numericas: se imputan con la mediana (los rezagos faltan en la primera
# semana de la serie) y se escalan (lo necesitan Ridge y la red neuronal).
NUMERICAS = [
    "latitud", "longitud", "capacidad_actual", "hora", "dia_semana",
    "salidas", "llegadas",
    "salidas_lag_15m", "llegadas_lag_15m",
    "salidas_ultima_hora", "llegadas_ultima_hora",
    "salidas_mismo_momento_ayer",
    "salidas_mismo_momento_semana_pasada", "llegadas_mismo_momento_semana_pasada",
    "franja_sin", "franja_cos",          # feature 2: la hora como circulo
]
# Categoricas de pocas categorias: one-hot.
CATEGORICAS = ["periodo_del_dia", "tamano"]
# Binarias 0/1 sin faltantes: entran tal cual.
YA_LISTAS = ["es_fin_de_semana", "es_feriado", "es_dia_laboral", "es_hora_pico",
             "es_estacion_doble"]
# Feature 1: perfil_estacional. Se calcula con estas columnas DENTRO de la
# preparacion, porque aprende del objetivo y solo puede ajustarse con el train.
COLUMNAS_PERFIL = ["estacion_codigo", "dia_semana", "es_dia_laboral", "hora"]

# Columnas de la OBT que NO entran, y por que (ver explorar_proyecto.ipynb):
#   y_llegadas_prox_60m, y_critica_prox_60m: describen t+1 ... t+4 (futuro).
#   bicis_al_cierre, anclajes_al_cierre, capacidad_en_snapshot, n_snapshots,
#   tuvo_estado_critico, pct_tiempo_vacia, pct_tiempo_llena,
#   salidas_censuradas, llegadas_censuradas: inventario GBFS, solo 6 dias.
#   estacion_codigo: 682 categorias; entra a traves de perfil_estacional.
#   fecha, franja_key: identificadores; su informacion ya esta en el
#   calendario y en franja_sin / franja_cos.
#   salidas_recientes_75m: probada y descartada en features_proyecto.ipynb.

INICIO_PRUEBA = "2026-10-01"   # prueba = octubre de 2026
FIN_ENTRENAMIENTO = "2026-09-30"  # el 30-sep se purga: su objetivo suma viajes del 1-oct


def agregar_features(datos):
    """Features que salen solo de la propia fila (no aprenden de los datos)."""
    datos = datos.copy()
    angulo = 2 * np.pi * datos["franja_key"] / 96
    datos["franja_sin"] = np.sin(angulo)
    datos["franja_cos"] = np.cos(angulo)
    return datos


# --- Del dato que conoce quien llama al servicio, a las columnas de la OBT ---------
# Las mismas reglas que dim_fecha, dim_franja y dim_estacion del pipeline del PSet 2
# (dbt), para que el servicio arme cada fila igual que la tabla con que se entreno.

# dbt/seeds/feriados_mx.csv del PSet 2 (feriados oficiales de Mexico).
FERIADOS = {
    "2025-01-01", "2025-02-03", "2025-03-17", "2025-05-01", "2025-09-16", "2025-11-17", "2025-12-25",
    "2026-01-01", "2026-02-02", "2026-03-16", "2026-05-01", "2026-09-16", "2026-11-16", "2026-12-25",
    "2027-01-01", "2027-02-01", "2027-03-15", "2027-05-01", "2027-09-16", "2027-11-15", "2027-12-25",
}


def tamano_desde_capacidad(capacidad):
    """dim_estacion: Chica (<20), Mediana (20-34), Grande (35+) o Sin dato."""
    capacidad = pd.Series(capacidad, dtype="float64")
    return pd.Series(np.select([capacidad.isna(), capacidad < 20, capacidad < 35],
                               ["Sin dato", "Chica (<20)", "Mediana (20-34)"], "Grande (35+)"),
                     index=capacidad.index)


def filas_para_predecir(entrada):
    """Arma las columnas del modelo a partir de lo que sabe quien pide la prediccion.

    entrada: un DataFrame con estacion_codigo, cierre_franja (la fecha y hora, en la
    hora de Ciudad de Mexico, en que cierra la franja t: 08:15 cierra la franja de
    08:00 a 08:15), latitud, longitud, capacidad_actual, es_estacion_doble y los
    conteos de salidas y llegadas que ya ocurrieron. Devuelve las mismas columnas
    que la OBT: calendario de la franja (dim_fecha y dim_franja), tamano de la
    estacion (dim_estacion) y franja_sin / franja_cos (agregar_features).
    """
    d = entrada.copy()
    cierre = pd.to_datetime(d["cierre_franja"])
    if cierre.dt.tz is not None:
        cierre = cierre.dt.tz_convert("America/Mexico_City").dt.tz_localize(None)
    inicio = cierre - pd.Timedelta(minutes=15)
    d["fecha"] = inicio.dt.normalize()
    d["franja_key"] = (inicio.dt.hour * 4 + inicio.dt.minute // 15).astype("float64")
    hora = inicio.dt.hour
    d["hora"] = hora.astype("float64")
    dia = inicio.dt.dayofweek + 1                      # dayofweekiso: 1 = lunes
    d["dia_semana"] = dia.astype("float64")
    fin_de_semana = dia >= 6
    feriado = inicio.dt.strftime("%Y-%m-%d").isin(FERIADOS)
    d["es_fin_de_semana"] = fin_de_semana.astype("float64")
    d["es_feriado"] = feriado.astype("float64")
    d["es_dia_laboral"] = (~fin_de_semana & ~feriado).astype("float64")
    d["periodo_del_dia"] = np.select([hora < 6, hora < 12, hora < 15, hora < 20],
                                     ["Madrugada", "Manana", "Mediodia", "Tarde"], "Noche")
    d["es_hora_pico"] = (hora.between(7, 9) | hora.between(17, 19)).astype("float64")
    d["tamano"] = tamano_desde_capacidad(d["capacidad_actual"]).to_numpy()
    d["es_estacion_doble"] = d["es_estacion_doble"].astype("float64")
    d["estacion_codigo"] = d["estacion_codigo"].astype(str)
    # La OBT guarda los numeros en float32 (exportar_obt.py) y el modelo se entreno asi.
    # Con float64, el escalado da valores que difieren en la septima cifra, y si uno cae
    # justo en un corte del gradient boosting la prediccion cambia (verificar_features.py
    # encontro hasta 5,8 bicis de diferencia). Por eso el servicio usa el mismo tipo.
    numericas = d.select_dtypes(include="number").columns
    d[numericas] = d[numericas].astype("float32")
    return agregar_features(d)


class PerfilEstacional(BaseEstimator, TransformerMixin):
    """Feature 1: demanda tipica de la estacion a esa hora (codificacion por objetivo).

    Se ajusta con el objetivo del conjunto con el que se llama a fit (el train),
    nunca con el de prueba. Del nivel mas especifico al mas general; cuando una
    combinacion tiene pocas filas se apoya en el nivel de arriba con m filas
    "prestadas":
        (estacion, dia_semana, hora) -> (estacion, es_dia_laboral, hora)
        -> (estacion, hora) -> media global
    """

    NIVELES = [["estacion_codigo", "dia_semana", "hora"],
               ["estacion_codigo", "es_dia_laboral", "hora"],
               ["estacion_codigo", "hora"]]

    def __init__(self, m=10.0):
        self.m = m

    @staticmethod
    def _claves(X, nivel):
        k = X[nivel].copy()
        k["estacion_codigo"] = k["estacion_codigo"].astype(str)
        return k

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, dtype="float64"), index=X.index)
        self.media_ = float(y.mean())
        self.tablas_ = [y.groupby([self._claves(X, n)[c] for c in n]).agg(["sum", "count"])
                        for n in self.NIVELES]
        return self

    def transform(self, X):
        previo = np.full(len(X), self.media_)
        for nivel, t in zip(reversed(self.NIVELES), reversed(self.tablas_)):
            idx = pd.MultiIndex.from_frame(self._claves(X, nivel))
            s = np.nan_to_num(t["sum"].reindex(idx).to_numpy())
            n = np.nan_to_num(t["count"].reindex(idx).to_numpy())
            previo = (s + self.m * previo) / (n + self.m)
        return previo.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["perfil_estacional"], dtype=object)


class PerfilFueraDePliegue(PerfilEstacional):
    """El mismo perfil, calculado fuera de pliegue al entrenar (Semana 11, Sesion 2).

    Con PerfilEstacional, cada fila del entrenamiento recibe un perfil calculado
    con su propio objetivo (unas 11 filas por estacion x dia x hora), y el modelo
    aprende a confiar en el mas de la cuenta. Aqui, al entrenar (fit_transform),
    cada fila recibe un perfil ajustado sin ella, con las otras 4 de 5 partes del
    entrenamiento. Al predecir (transform) se usa el perfil de todo el
    entrenamiento, igual que antes. En la validacion temporal bajo el MAE del
    gradient boosting de 1,4636 a 1,4320 y mejoro en los 5 pliegues.
    """

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)  # perfil completo: el que se usa al predecir
        salida = np.empty((len(X), 1))
        y = np.asarray(y, dtype="float64")
        for idx_resto, idx_parte in KFold(n_splits=5, shuffle=True, random_state=42).split(X):
            parcial = PerfilEstacional(m=self.m).fit(X.iloc[idx_resto], y[idx_resto])
            salida[idx_parte] = parcial.transform(X.iloc[idx_parte])
        return salida


def cargar_y_dividir(ruta=RUTA_DATOS):
    """Lee la muestra, agrega las features y divide POR FECHA.

    El modelo predice el futuro: se entrena con el pasado (sep-2025 a
    29-sep-2026) y se prueba con octubre de 2026, como en el PSet 3. Dividir
    al azar pondria franjas posteriores de la misma estacion y el mismo dia
    en el entrenamiento, y como los rezagos de una fila son el objetivo de
    otra, el error de prueba saldria optimista.
    """
    datos = agregar_features(pd.read_parquet(ruta))
    datos = datos[datos[OBJETIVO].notna()]
    columnas = list(dict.fromkeys(NUMERICAS + CATEGORICAS + YA_LISTAS + COLUMNAS_PERFIL))
    entrenamiento = datos[datos["fecha"] < FIN_ENTRENAMIENTO]
    prueba = datos[datos["fecha"] >= INICIO_PRUEBA]
    return (entrenamiento[columnas], prueba[columnas],
            entrenamiento[OBJETIVO], prueba[OBJETIVO])


def construir_preparacion(perfil_fuera_de_pliegue=False):
    """Todo lo que aprende de los datos, para ajustarse solo con el train.

    Se ajusta con preparacion.fit(X_ent, y_ent): el perfil necesita el objetivo.
    Con perfil_fuera_de_pliegue=True usa PerfilFueraDePliegue (el modelo final,
    desde la Semana 11, Sesion 2). Por defecto es False, para que los notebooks de
    las Semanas 9 a 11 sigan dando los mismos numeros.
    """
    perfil = PerfilFueraDePliegue() if perfil_fuera_de_pliegue else PerfilEstacional()
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
        ("perfil", Pipeline([
            ("calcular", perfil),
            ("escalar", StandardScaler()),
        ]), COLUMNAS_PERFIL),
        ("ya_listas", "passthrough", YA_LISTAS),
    ])


# Esto corre con "python3 pipeline_proyecto.py", pero no cuando un
# notebook hace "from pipeline_proyecto import ...".
if __name__ == "__main__":
    X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir()
    print(f"Filas -> entrenamiento: {len(X_ent):,} | prueba: {len(X_prueba):,}")
    preparacion = construir_preparacion()
    # Se ajusta solo con el entrenamiento, y con su objetivo (lo usa el perfil).
    X_ent_listo = preparacion.fit_transform(X_ent, y_ent)
    X_prueba_listo = preparacion.transform(X_prueba)
    print("Entrenamiento:", X_ent_listo.shape, "Prueba:", X_prueba_listo.shape)
    print("Faltantes despues de preparar:", int(np.isnan(X_ent_listo).sum() + np.isnan(X_prueba_listo).sum()))
    print(list(preparacion.get_feature_names_out()))
