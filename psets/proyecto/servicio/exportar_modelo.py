"""Exporta el modelo final desde MLflow a servicio/modelo.joblib.

El modelo final es la corrida marcada con candidato = final en el experimento
ecobici-rebalanceo (Semana 11): gradient boosting con el perfil estacional
calculado fuera de pliegue. El archivo .joblib no se sube a git (*.joblib esta
en .gitignore): se regenera con este script, con el servidor de MLflow del
Codespace levantado (bash .devcontainer/mlflow-server.sh). Desde psets/proyecto/:

    python servicio/exportar_modelo.py

Deja dos archivos al lado de este script:
    modelo.joblib        el pipeline entrenado (preparacion + modelo)
    modelo_version.txt   el run_id de MLflow del que salio, que el servicio
                         devuelve en cada prediccion
"""

import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

# El modelo final de la Semana 11. Para exportar otra corrida (por ejemplo, para volver a
# una version anterior): RUN_ID_MODELO=<run_id> python servicio/exportar_modelo.py
RUN_ID = os.environ.get("RUN_ID_MODELO", "e346287150e340eab48bbd6fc2940c8e")
AQUI = Path(__file__).resolve().parent


def main():
    # La direccion del servidor viene de MLFLOW_TRACKING_URI, como en los notebooks.
    print("Registro de MLflow:", mlflow.get_tracking_uri())
    corrida = mlflow.get_run(RUN_ID)
    print(f"Corrida {RUN_ID}: {corrida.data.tags.get('mlflow.runName')} | "
          f"candidato = {corrida.data.tags.get('candidato')} | "
          f"MAE en prueba = {corrida.data.metrics['mae_prueba']:.6f}")

    # MLflow guardo pipeline_proyecto.py junto al modelo (code_paths) y lo pone en la
    # ruta de importacion al cargarlo, asi que esto funciona desde cualquier carpeta.
    modelo = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/modelo")
    joblib.dump(modelo, AQUI / "modelo.joblib")
    (AQUI / "modelo_version.txt").write_text(RUN_ID + "\n", encoding="utf-8")
    print(f"Escrito {AQUI / 'modelo.joblib'} ({(AQUI / 'modelo.joblib').stat().st_size / 1e6:.1f} MB) "
          f"y modelo_version.txt")


if __name__ == "__main__":
    main()
