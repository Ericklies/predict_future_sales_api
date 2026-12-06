# API de predicción - imagen para docker compose y Hugging Face Spaces.
FROM python:3.11.9-slim

# LightGBM necesita OpenMP en tiempo de ejecución.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces ejecuta el contenedor con el usuario 1000.
RUN useradd --create-home --uid 1000 usuario
WORKDIR /home/usuario/app

COPY --chown=usuario:usuario requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=usuario:usuario . .
USER usuario

# Usa el .pkl local si viene en el contexto; si no, lo descarga del
# GitHub Release y verifica su SHA-256.
RUN python scripts/download_model.py && mkdir -p logs

ENV PYTHONUNBUFFERED=1 PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
