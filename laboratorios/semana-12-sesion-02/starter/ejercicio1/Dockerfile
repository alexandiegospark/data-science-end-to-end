# La imagen del servicio: el mismo patron de la Semana 3 (dependencias antes
# que codigo), con el modelo ya entrenado adentro. Antes de construirla,
# corre python entrenar.py para que exista modelo_tarifa.joblib.
#
#     docker build -t servicio-tarifa .
#     docker run -p 8000:8000 servicio-tarifa
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

#Copio el modelo serializado, es un joblib
COPY preparacion_taxis.py features_taxis.py servicio.py modelo_tarifa.joblib ./
EXPOSE 8000

# TODO 5: el comando que levanta el servicio con uvicorn en el puerto 8000,
# escuchando en todas las interfaces del contenedor (host 0.0.0.0).
# QUIEN PUEDE HACER PETICIONES AL SERVICIO
#Configurar enginex "--host", "0.0.0.0" o desde el contenedor

# uvicorn: servidor que ejecuta FastAPI.
# servicio:app: busca la variable app dentro de servicio.py.
# --host 0.0.0.0: permite que el servidor acepte conexiones desde fuera del contenedor.
# --port 8000: indica el puerto donde escuchará.
CMD ["uvicorn", "servicio:app","--host", "0.0.0.0", "--port", "8000"]

#Construir y hacer docker run OJO docker build -t servicio-tarifa
#docker run -p 8000:8000 servicio_tarifario (Puente son esos numeros)
#Postman, peticion para hacer post
#Probar su backend /docs
