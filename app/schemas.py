"""Modelos Pydantic de entrada y salida del API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from app import config

EJEMPLO_FILA: dict[str, int] = {
    "date_block_num": 34,
    "shop_id": 31,
    "item_id": 20949,
}


class SalesInput(BaseModel):
    """Una fila de entrada: el par tienda-producto y el mes a predecir.

    Las tres columnas son obligatorias y no admiten ``null`` (ver
    ``docs/decisions.md``). Las columnas adicionales se ignoran.
    """

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={"examples": [EJEMPLO_FILA]},
    )

    date_block_num: StrictInt = Field(
        ...,
        ge=config.MIN_BLOCK,
        le=config.MAX_BLOCK,
        description=(
            "Mes consecutivo desde enero 2013 (0). 34 = noviembre 2015."
        ),
    )
    shop_id: StrictInt = Field(
        ...,
        ge=0,
        le=config.MAX_SHOP_ID,
        description="ID de la tienda (shops.csv).",
    )
    item_id: StrictInt = Field(
        ...,
        ge=0,
        le=config.MAX_ITEM_ID,
        description="ID del producto (items.csv).",
    )


class PredictionResponse(BaseModel):
    """Respuesta de ``/predict_one_row``."""

    uuid: str = Field(..., description="Identificador de la solicitud.")
    item_cnt_month: float = Field(
        ..., description="Unidades estimadas del mes, recortadas a [0, 20]."
    )
    timestamp: str = Field(
        ..., description="Fecha y hora de la solicitud (YYYY-MM-DD HH:MM:SS)."
    )


class BatchPredictionItem(BaseModel):
    """Resultado de una fila de ``/predict_multiple_rows``."""

    uuid: str
    item_cnt_month: float | None
    timestamp: str
    error: str | None = None


class HealthResponse(BaseModel):
    """Respuesta de ``/health``."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    version: str
    detail: str | None = None
