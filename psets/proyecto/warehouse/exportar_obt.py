"""Exporta una muestra de la OBT de Ecobici para explorarla y modelarla en el Codespace.

La tabla que deja el pipeline del PSet 2 es ECOBICI.OBT.OBT_ESTACION_VENTANA en Snowflake:
682 estaciones x 426 dias x 96 franjas de 15 min = 27,9 M filas, ~4 GB en memoria. No cabe
comoda en un Codespace de 2 nucleos, asi que este script deja en data/processed/ una muestra
del 5 % de las filas de cada dia (~1,4 M filas, unas decenas de MB en Parquet) con las mismas
columnas que usa el PSet 3.

Muestrear filas sueltas no rompe ninguna variable: los rezagos (salidas de la ultima hora,
mismo momento ayer, ...) y el objetivo ya vienen calculados en la OBT sobre la serie completa,
asi que cada fila es autosuficiente. Muestrear por dia garantiza que todos los dias, meses,
feriados, estaciones y horas sigan representados.

Dos fuentes, el mismo archivo de salida (data/processed/obt_muestra.parquet):

    cd psets/proyecto/warehouse

    # A) Desde Snowflake. Credenciales en psets/proyecto/.env (no se sube):
    #    SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD, SNOWFLAKE_ROLE, SNOWFLAKE_WAREHOUSE
    pip install "snowflake-connector-python[pandas]" python-dotenv
    python exportar_obt.py

    # B) Desde el cache que ya dejo el repo del PSet 3 (data/obt.parquet de PSet3-Ecobici-MLflow),
    #    sin tocar Snowflake. Se corre en la laptop donde esta ese archivo y se sube la muestra al
    #    Codespace arrastrandola a psets/proyecto/data/processed/.
    python exportar_obt.py --desde-parquet ../../../../PSet3-Ecobici-MLflow/data/obt.parquet

Las dos fuentes leen la misma tabla, pero no eligen exactamente las mismas filas (Snowflake
muestrea con HASH de la llave; pandas con una semilla). Las cifras de la exploracion coinciden
en las primeras cifras decimales; el archivo obt_muestra.json dice de cual salio la muestra.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
PROYECTO = AQUI.parent
SALIDA = PROYECTO / "data" / "processed" / "obt_muestra.parquet"

TABLA_OBT = "ECOBICI.OBT.OBT_ESTACION_VENTANA"
INICIO, FIN = "2025-09-01", "2026-10-31"
FRACCION = 0.05
SEMILLA = 42

# Las mismas columnas que lee el PSet 3 (src/datos.py), en el mismo orden.
COLUMNAS = [
    "estacion_codigo", "fecha", "franja_key", "hora",
    "latitud", "longitud", "capacidad_actual", "tamano", "es_estacion_doble",
    "dia_semana", "es_fin_de_semana", "es_feriado", "es_dia_laboral",
    "periodo_del_dia", "es_hora_pico",
    "salidas", "llegadas",
    "salidas_lag_15m", "llegadas_lag_15m",
    "salidas_ultima_hora", "llegadas_ultima_hora",
    "salidas_mismo_momento_ayer",
    "salidas_mismo_momento_semana_pasada", "llegadas_mismo_momento_semana_pasada",
    "bicis_al_cierre", "anclajes_al_cierre", "capacidad_en_snapshot",
    "tuvo_estado_critico", "n_snapshots", "pct_tiempo_vacia", "pct_tiempo_llena",
    "salidas_censuradas", "llegadas_censuradas",
    "y_salidas_prox_60m", "y_llegadas_prox_60m", "y_critica_prox_60m",
]
CATEGORICAS = ("estacion_codigo", "tamano", "periodo_del_dia")


def compactar(df: pd.DataFrame) -> pd.DataFrame:
    """float32 y category; los booleanos de Snowflake (object con nulos) pasan a 0/1/NaN."""
    df.columns = [c.lower() for c in df.columns]
    for c in df.columns:
        s = df[c]
        if c == "fecha":
            df[c] = pd.to_datetime(s)
        elif c in CATEGORICAS:
            df[c] = s.astype(str).astype("category")
        elif pd.api.types.is_bool_dtype(s):
            df[c] = s.astype("float32")
        elif pd.api.types.is_numeric_dtype(s):
            df[c] = s.astype("float32")
        else:
            df[c] = pd.to_numeric(s.map({True: 1, False: 0}).where(s.notna()),
                                  errors="coerce").astype("float32")
    return df


def desde_snowflake(fraccion: float) -> pd.DataFrame:
    import snowflake.connector
    from dotenv import load_dotenv

    load_dotenv(PROYECTO / ".env", override=False)
    cn = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        role=os.environ.get("SNOWFLAKE_ROLE"),
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"),
        database=os.environ.get("SNOWFLAKE_DATABASE", "ECOBICI"),
        schema="OBT",
        login_timeout=60,
        network_timeout=600,
    )
    # HASH de la llave: la misma muestra cada vez que se corre, sin depender de una semilla.
    umbral = int(round(fraccion * 10_000))
    sql = f"""
        SELECT {", ".join(COLUMNAS)}
        FROM {TABLA_OBT}
        WHERE fecha BETWEEN '{INICIO}' AND '{FIN}'
          AND MOD(ABS(HASH(estacion_codigo, fecha, franja_key)), 10000) < {umbral}
    """
    try:
        cur = cn.cursor()
        cur.execute(sql)
        partes = [compactar(lote) for lote in cur.fetch_pandas_batches()]
    finally:
        cn.close()
    return pd.concat(partes, ignore_index=True)


def desde_parquet(ruta: Path, fraccion: float) -> pd.DataFrame:
    df = pd.read_parquet(ruta, columns=COLUMNAS)
    df = df[(df["fecha"] >= INICIO) & (df["fecha"] <= FIN)]
    df = (df.groupby("fecha", group_keys=False, observed=True)
            .sample(frac=fraccion, random_state=SEMILLA))
    return compactar(df.reset_index(drop=True))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--desde-parquet", type=Path,
                   help="ruta al data/obt.parquet del repo del PSet 3 (si no, lee de Snowflake)")
    p.add_argument("--fraccion", type=float, default=FRACCION,
                   help=f"fraccion de filas de cada dia (por defecto {FRACCION})")
    args = p.parse_args()

    if args.desde_parquet:
        df = desde_parquet(args.desde_parquet, args.fraccion)
        fuente = f"parquet:{args.desde_parquet.name} (muestra por dia, semilla {SEMILLA})"
    else:
        df = desde_snowflake(args.fraccion)
        fuente = f"snowflake:{TABLA_OBT} (MOD(HASH(llave), 10000) < {args.fraccion:.4f})"

    df = df[COLUMNAS].sort_values(["fecha", "franja_key", "estacion_codigo"]).reset_index(drop=True)
    for c in CATEGORICAS:
        df[c] = df[c].astype(str).astype("category")

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SALIDA, index=False)
    meta = {
        "tabla_origen": TABLA_OBT,
        "fuente": fuente,
        "fraccion": args.fraccion,
        "periodo": [INICIO, FIN],
        "filas": int(len(df)),
        "estaciones": int(df["estacion_codigo"].nunique()),
        "dias": int(df["fecha"].nunique()),
        "exportado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    SALIDA.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    mb = SALIDA.stat().st_size / 1e6
    print(f"{len(df):,} filas x {df.shape[1]} columnas -> {SALIDA.relative_to(PROYECTO)} ({mb:.0f} MB)")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
