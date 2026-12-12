# La imagen del servicio de rebalanceo. Se construye desde psets/proyecto/, porque
# necesita modelado/ (las features) ademas de servicio/. Antes, exporta el modelo:
#
#     python servicio/exportar_modelo.py
#     docker build -f servicio/Dockerfile -t servicio-ecobici .
#     docker run -p 8000:8000 servicio-ecobici
FROM python:3.11-slim
WORKDIR /app

# Dependencias antes que el codigo: si solo cambia el codigo, esta capa se reutiliza.
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir -r servicio/requirements.txt

# Las features salen de modelado/pipeline_proyecto.py, el mismo archivo del entrenamiento.
COPY modelado/pipeline_proyecto.py modelado/pipeline_proyecto.py
COPY servicio/api.py servicio/modelo.joblib servicio/modelo_version.txt servicio/

EXPOSE 8000
# 0.0.0.0: acepta conexiones desde fuera del contenedor. uvicorn agrega /app a la ruta
# de importacion, asi que "modelado" y "servicio" se encuentran como en psets/proyecto/.
CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
