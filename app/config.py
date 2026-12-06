"""Configuración del API: rutas, versión, límites y umbrales de negocio.

Los valores se pueden sobrescribir con variables de entorno para Docker o
Hugging Face Spaces sin tocar el código.
"""

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent

API_TITLE: str = "API de predicción - Predict Future Sales"
API_VERSION: str = "1.0.0"
API_DESCRIPTION: str = (
    "Predice las ventas mensuales (`item_cnt_month`) de un par "
    "tienda-producto con el pipeline entrenado en la Fase 2 "
    "(LightGBM). Los lags se calculan dentro del pipeline a partir del "
    "histórico embebido (meses 0 a 33)."
)

MODEL_PATH: Path = Path(
    os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "full_pipeline.pkl"))
)
LOG_DIR: Path = Path(os.getenv("LOG_DIR", str(BASE_DIR / "logs")))
LOG_FILE: Path = LOG_DIR / "api.log"
LOG_MAX_BYTES: int = 5 * 1024 * 1024
LOG_BACKUP_COUNT: int = 5

# Columnas que espera el pipeline (``feature_names_in_`` del .pkl).
INPUT_COLUMNS: tuple[str, ...] = ("date_block_num", "shop_id", "item_id")

# Límites del lote en /predict_multiple_rows.
MIN_BATCH_SIZE: int = 1
MAX_BATCH_SIZE: int = 1000

# Mes 34 = noviembre 2015 (horizonte de Kaggle). El histórico embebido
# llega hasta el mes 33.
MIN_BLOCK: int = 0
MAX_BLOCK: int = 34
LAST_HISTORY_BLOCK: int = 33

# Límites técnicos de la llave interna del LagFeatureBuilder:
# (mes * 100 + tienda) * 100_000 + producto. IDs mayores colisionarían con
# otros pares y producirían lags incorrectos sin error visible.
MAX_SHOP_ID: int = 99
MAX_ITEM_ID: int = 99_999

# Clip de predicciones acordado en la Fase 2 (el pipeline no lo aplica).
PREDICTION_CLIP: tuple[float, float] = (0.0, 20.0)

# Percentil 99 de item_cnt_month (recortado a [0, 20]) en train, meses
# 0-26 del grid de la Fase 2. Predicciones mayores generan advertencia.
PREDICTION_P99_TRAIN: float = 5.0

# Formato del timestamp de respuesta.
TIMESTAMP_FORMAT: str = "%Y-%m-%d %H:%M:%S"
