"""Carga única del pipeline y predicción con advertencias de negocio.

El pipeline se ejecuta en dos tramos para poder inspeccionar las variables
intermedias sin calcularlas dos veces:

1. ``preproc[:2]`` (Mapper + LagFeatureBuilder) genera ciudad, categoría y
   lags; ahí se detectan los valores que el pipeline va a imputar.
2. ``preproc['columns']`` + el modelo producen la predicción cruda.

El resultado es idéntico a ``pipeline.predict`` (verificado contra las
214 200 filas de ``test.csv``).
"""

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app import config
from app.services.logging import get_logger

# El .pkl referencia ``eda_predict_future_sales.features``; la raíz del repo
# debe estar en sys.path aunque el API se lance desde otra carpeta.
if str(config.BASE_DIR) not in sys.path:
    sys.path.insert(0, str(config.BASE_DIR))

logger = get_logger()


@dataclass
class RowPrediction:
    """Resultado de una fila.

    Attributes:
        value: Predicción recortada a ``PREDICTION_CLIP`` o ``None``.
        error: Motivo del fallo o ``None`` si la fila se predijo.
        warnings: Advertencias de negocio detectadas para la fila.
    """

    value: float | None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


class ModelService:
    """Envuelve el pipeline serializado y su estado de carga."""

    def __init__(self) -> None:
        """Crea el servicio sin modelo cargado."""
        self.pipeline: Any = None
        self.ready: bool = False
        self.load_error: str | None = None
        self.known: dict[str, set] = {}
        self._first_pair_index: pd.Index | None = None

    def load(self, path: Path = config.MODEL_PATH) -> bool:
        """Carga el pipeline desde ``path`` una sola vez.

        Si el archivo no existe o falla al cargar, el servicio queda en
        estado degradado y guarda la causa (el API arranca igual).

        Args:
            path: Ruta al archivo ``.pkl`` del pipeline completo.

        Returns:
            ``True`` si el modelo quedó listo para predecir.
        """
        self.pipeline, self.ready, self.load_error = None, False, None
        if not path.exists():
            self.load_error = f"No existe el archivo del modelo: {path.name}"
            logger.error(self.load_error)
            return False
        try:
            pipeline = joblib.load(path)
            self._index_training_values(pipeline)
        except Exception as exc:  # noqa: BLE001 - se reporta en /health
            self.load_error = (
                f"Error al cargar el modelo: {type(exc).__name__}: {exc}"
            )
            logger.exception("Fallo al cargar el modelo")
            return False
        self.pipeline, self.ready = pipeline, True
        logger.info(
            "Modelo cargado (%s, %.1f MB)",
            path.name,
            path.stat().st_size / 1e6,
        )
        return True

    def _index_training_values(self, pipeline: Any) -> None:
        """Extrae los valores vistos en entrenamiento desde los encoders.

        Args:
            pipeline: Pipeline completo cargado con joblib.
        """
        columns = pipeline.named_steps["preproc"].named_steps["columns"]
        ids = columns.named_transformers_["categorical_ids"]
        id_categories = ids.named_steps["encoder"].categories_
        city = columns.named_transformers_["categorical_city"]
        self.known = {
            "shop_id": {int(v) for v in id_categories[0] if v >= 0},
            "item_id": {int(v) for v in id_categories[1] if v >= 0},
            "item_category_id": {int(v) for v in id_categories[2] if v >= 0},
            "city": {
                str(v)
                for v in city.named_steps["encoder"].categories_[0]
                if v != "missing"
            },
        }
        lags = pipeline.named_steps["preproc"].named_steps["lags"]
        self._first_pair_index = lags.first_pair_index_

    def predict(self, rows: list[dict[str, int]]) -> list[RowPrediction]:
        """Predice una lista de filas ya validadas.

        Si el lote completo falla en el pipeline, reintenta fila por fila
        para que una fila problemática no detenga a las demás.

        Args:
            rows: Filas con las columnas de ``config.INPUT_COLUMNS``.

        Returns:
            Una ``RowPrediction`` por fila, en el mismo orden.

        Raises:
            RuntimeError: Si el modelo no está cargado.
        """
        if not self.ready:
            raise RuntimeError(self.load_error or "Modelo no cargado")
        if not rows:
            return []
        try:
            return self._predict_frame(rows)
        except Exception:  # noqa: BLE001 - se aísla fila por fila
            logger.exception("Fallo del lote; se reintenta fila por fila")
        results = []
        for row in rows:
            try:
                results.extend(self._predict_frame([row]))
            except Exception as exc:  # noqa: BLE001
                results.append(
                    RowPrediction(
                        None, f"Error del modelo: {type(exc).__name__}"
                    )
                )
        return results

    def _predict_frame(
        self, rows: list[dict[str, int]]
    ) -> list[RowPrediction]:
        """Ejecuta el pipeline sobre un DataFrame y arma los resultados.

        Args:
            rows: Filas validadas.

        Returns:
            Resultados por fila con advertencias.
        """
        frame = pd.DataFrame(rows, columns=list(config.INPUT_COLUMNS))
        frame = frame.astype(
            {"date_block_num": "int16", "shop_id": "int16", "item_id": "int32"}
        )
        preproc = self.pipeline.named_steps["preproc"]
        features = preproc[:2].transform(frame)
        matrix = preproc.named_steps["columns"].transform(features)
        raw = np.asarray(self.pipeline.named_steps["model"].predict(matrix))

        results = []
        for position in range(len(frame)):
            feature_row = features.iloc[position]
            warnings = self._row_warnings(feature_row)
            results.append(self._finish(float(raw[position]), warnings))
        return results

    def _row_warnings(self, row: pd.Series) -> list[str]:
        """Advertencias de IDs no vistos y valores que se imputarán.

        Args:
            row: Fila con las variables intermedias del pipeline.

        Returns:
            Lista de mensajes de advertencia.
        """
        warnings = []
        for column in ("shop_id", "item_id"):
            if int(row[column]) not in self.known[column]:
                warnings.append(
                    f"{column}={int(row[column])} no visto en entrenamiento"
                )

        category = row["item_category_id"]
        if pd.isna(category):
            warnings.append(
                "item_category_id desconocido para el producto; se imputa -1"
            )
        elif int(category) not in self.known["item_category_id"]:
            warnings.append(
                f"item_category_id={int(category)} no visto en entrenamiento"
            )

        city = row["city"]
        if pd.isna(city):
            warnings.append(
                "ciudad desconocida para la tienda; se imputa 'missing'"
            )
        elif str(city) not in self.known["city"]:
            warnings.append(f"ciudad '{city}' no vista en entrenamiento")

        if pd.isna(row["item_price_lag_1"]):
            warnings.append(
                "item_price_lag_1 sin dato (producto sin ventas en el mes "
                "anterior); se imputa con la mediana"
            )

        block = int(row["date_block_num"])
        if block > config.LAST_HISTORY_BLOCK + 1:
            warnings.append(
                f"date_block_num={block} supera el horizonte del histórico"
            )
        return warnings

    def _finish(self, raw: float, warnings: list[str]) -> RowPrediction:
        """Valida, recorta y anota la predicción cruda de una fila.

        Args:
            raw: Predicción cruda del modelo.
            warnings: Advertencias acumuladas de la fila.

        Returns:
            Resultado final de la fila.
        """
        if not math.isfinite(raw):
            return RowPrediction(
                None, "El modelo generó un valor no numérico o infinito"
            )
        low, high = config.PREDICTION_CLIP
        value = float(min(max(raw, low), high))
        if raw < low or raw > high:
            warnings.append(
                f"predicción cruda {raw:.3f} fuera de [{low:g}, {high:g}]; "
                f"se recorta a {value:g}"
            )
        if value > config.PREDICTION_P99_TRAIN:
            warnings.append(
                f"predicción {value:.3f} mayor al percentil 99 de train "
                f"({config.PREDICTION_P99_TRAIN:g})"
            )
        return RowPrediction(round(value, 4), None, warnings)

    def has_history(self, shop_id: int, item_id: int) -> bool:
        """Indica si el par tuvo alguna venta en el histórico.

        Args:
            shop_id: ID de la tienda.
            item_id: ID del producto.

        Returns:
            ``True`` si el par aparece con ventas positivas.
        """
        if self._first_pair_index is None:
            return False
        return (shop_id * 100_000 + item_id) in self._first_pair_index


model_service = ModelService()
