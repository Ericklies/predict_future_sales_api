"""Transformadores custom de la Fase 2, copiados para poder cargar el .pkl.

``joblib`` guarda las clases por referencia (módulo + nombre), así que el
pipeline serializado busca ``eda_predict_future_sales.features.Mapper``,
``LagFeatureBuilder``, ``Winsorizer`` y ``clip_non_negative``. Este módulo
replica **sin cambios de lógica** esas piezas del repositorio de las fases
1 y 2 (https://github.com/Ericklies/develcd9614709), sin sus dependencias
de entrenamiento (loguru, dotenv, lectura de CSV).

No modificar la lógica de ``transform``: el modelo fue entrenado con ella.
"""

import numpy as np
import pandas as pd
from sklearn.base import (
    BaseEstimator,
    OneToOneFeatureMixin,
    TransformerMixin,
)
from sklearn.utils.validation import check_is_fitted

KEYS = ["date_block_num", "shop_id", "item_id"]
TARGET_CLIP = (0, 20)
FIRST_YEAR = 2013
DEFAULT_LAGS = (1, 2, 3, 6, 12)
DEFAULT_ROLLING_WINDOWS = (3, 6)


class Mapper(BaseEstimator, TransformerMixin):
    """Agrega columnas mapeando una columna existente con un diccionario.

    ``mappings = {"city": ("shop_id", {2: "Адыгея", ...})}`` crea ``city``
    a partir de ``shop_id``. Los valores sin correspondencia quedan como
    NaN y los resuelve el imputador.
    """

    def __init__(self, mappings=None):
        self.mappings = mappings

    def fit(self, X, y=None):
        """Guarda los nombres de las columnas de entrada."""
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        """Agrega las columnas mapeadas a una copia de ``X``."""
        check_is_fitted(self, "feature_names_in_")
        X = X.copy()
        for new_column, (source, mapping) in (self.mappings or {}).items():
            X[new_column] = X[source].map(mapping)
        return X

    def get_feature_names_out(self, input_features=None):
        """Columnas de entrada más las columnas nuevas."""
        new = [
            col
            for col in (self.mappings or {})
            if col not in self.feature_names_in_
        ]
        return np.asarray([*self.feature_names_in_, *new], dtype=object)


def _pair_key(block, shop, item):
    block = np.asarray(block, np.int64)
    shop = np.asarray(shop, np.int64)
    item = np.asarray(item, np.int64)
    return (block * 100 + shop) * 100_000 + item


def _lookup(
    index: pd.Index, values: np.ndarray, keys: np.ndarray, default: float
) -> np.ndarray:
    position = index.get_indexer(keys)
    found = values[np.clip(position, 0, None)]
    return np.where(position >= 0, found, default).astype(np.float32)


class LagFeatureBuilder(BaseEstimator, TransformerMixin):
    """Agrega lags, medias móviles y variables históricas por fila.

    Las variables se buscan en ``history`` (ventas mensuales observadas).
    Para una fila del mes ``m`` solo se consultan meses ``< m``.
    """

    def __init__(
        self,
        history=None,
        item_category_map=None,
        lags=DEFAULT_LAGS,
        rolling_windows=DEFAULT_ROLLING_WINDOWS,
        target_clip=TARGET_CLIP,
    ):
        self.history = history
        self.item_category_map = item_category_map
        self.lags = lags
        self.rolling_windows = rolling_windows
        self.target_clip = target_clip

    def fit(self, X, y=None):
        """Indexa el histórico (el API no reajusta; se conserva igual)."""
        history = self.history[[*KEYS, "item_cnt_month", "item_price"]]
        block = history["date_block_num"].to_numpy(np.int64)
        shop = history["shop_id"].to_numpy(np.int64)
        item = history["item_id"].to_numpy(np.int64)
        count = (
            history["item_cnt_month"]
            .clip(*self.target_clip)
            .to_numpy(np.float32)
        )
        category = (
            history["item_id"]
            .map(self.item_category_map)
            .fillna(-1)
            .to_numpy(np.int64)
        )

        self.pair_index_ = pd.Index(_pair_key(block, shop, item))
        self.pair_count_ = count

        frame = pd.DataFrame(
            {
                "block": block,
                "shop": shop,
                "item": item,
                "cat": category,
                "count": count,
                "price": history["item_price"].to_numpy(np.float32),
            }
        )
        by_item = frame.groupby(["block", "item"]).agg(
            count=("count", "sum"), price=("price", "mean")
        )
        blocks, items = (
            by_item.index.get_level_values(i).to_numpy() for i in (0, 1)
        )
        self.item_index_ = pd.Index(_pair_key(blocks, 0, items))
        self.item_count_ = by_item["count"].to_numpy(np.float32)
        self.item_price_ = by_item["price"].to_numpy(np.float32)

        by_shop = frame.groupby(["block", "shop"])["count"].sum()
        blocks, shops = (
            by_shop.index.get_level_values(i).to_numpy() for i in (0, 1)
        )
        self.shop_index_ = pd.Index(_pair_key(blocks, shops, 0))
        self.shop_count_ = by_shop.to_numpy(np.float32)

        by_category = frame.groupby(["block", "shop", "cat"])["count"].sum()
        blocks, shops, cats = (
            by_category.index.get_level_values(i).to_numpy() for i in (0, 1, 2)
        )
        self.category_index_ = pd.Index(_pair_key(blocks, shops, cats))
        self.category_count_ = by_category.to_numpy(np.float32)

        sold = frame.loc[frame["count"].gt(0)]
        first_pair = sold.groupby(["shop", "item"])["block"].min()
        shops, items = (
            first_pair.index.get_level_values(i).to_numpy() for i in (0, 1)
        )
        self.first_pair_index_ = pd.Index(_pair_key(0, shops, items))
        self.first_pair_block_ = first_pair.to_numpy(np.float32)

        first_item = sold.groupby("item")["block"].min()
        self.first_item_index_ = pd.Index(
            _pair_key(0, 0, first_item.index.to_numpy())
        )
        self.first_item_block_ = first_item.to_numpy(np.float32)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.new_features_ = self._new_feature_names()
        return self

    def _new_feature_names(self):
        return [
            *(f"item_cnt_lag_{k}" for k in self.lags),
            *(f"item_cnt_roll_mean_{w}" for w in self.rolling_windows),
            "item_total_lag_1",
            "shop_total_lag_1",
            "shop_category_total_lag_1",
            "item_price_lag_1",
            "pair_months_since_first_sale",
            "item_months_since_first_sale",
            "month",
            "days_in_month",
        ]

    def transform(self, X):
        """Calcula las variables históricas de cada fila de ``X``."""
        check_is_fitted(self, "pair_index_")
        block = X["date_block_num"].to_numpy(np.int64)
        shop = X["shop_id"].to_numpy(np.int64)
        item = X["item_id"].to_numpy(np.int64)
        if "item_category_id" in X:
            category = X["item_category_id"].fillna(-1).to_numpy(np.int64)
        else:
            category = (
                pd.Series(item)
                .map(self.item_category_map)
                .fillna(-1)
                .to_numpy(np.int64)
            )

        max_window = max(self.rolling_windows, default=0)
        needed = sorted(set(self.lags) | set(range(1, max_window + 1)))
        pair_lags = {
            k: _lookup(
                self.pair_index_,
                self.pair_count_,
                _pair_key(block - k, shop, item),
                0.0,
            )
            for k in needed
        }
        features = {f"item_cnt_lag_{k}": pair_lags[k] for k in self.lags}
        for window in self.rolling_windows:
            features[f"item_cnt_roll_mean_{window}"] = np.mean(
                [pair_lags[k] for k in range(1, window + 1)], axis=0
            ).astype(np.float32)

        previous = block - 1
        features["item_total_lag_1"] = _lookup(
            self.item_index_,
            self.item_count_,
            _pair_key(previous, 0, item),
            0.0,
        )
        features["shop_total_lag_1"] = _lookup(
            self.shop_index_,
            self.shop_count_,
            _pair_key(previous, shop, 0),
            0.0,
        )
        features["shop_category_total_lag_1"] = _lookup(
            self.category_index_,
            self.category_count_,
            _pair_key(previous, shop, category),
            0.0,
        )
        features["item_price_lag_1"] = _lookup(
            self.item_index_,
            self.item_price_,
            _pair_key(previous, 0, item),
            np.nan,
        )

        first_pair = _lookup(
            self.first_pair_index_,
            self.first_pair_block_,
            _pair_key(0, shop, item),
            np.inf,
        )
        first_item = _lookup(
            self.first_item_index_,
            self.first_item_block_,
            _pair_key(0, 0, item),
            np.inf,
        )
        features["pair_months_since_first_sale"] = np.where(
            first_pair < block, block - first_pair, 0
        ).astype(np.float32)
        features["item_months_since_first_sale"] = np.where(
            first_item < block, block - first_item, 0
        ).astype(np.float32)

        month = block % 12 + 1
        features["month"] = month.astype(np.int8)
        features["days_in_month"] = pd.to_datetime(
            {"year": FIRST_YEAR + block // 12, "month": month, "day": 1}
        ).dt.days_in_month.to_numpy(np.int8)

        result = pd.concat(
            [X.reset_index(drop=True), pd.DataFrame(features)], axis=1
        )
        return result.set_axis(X.index)

    def get_feature_names_out(self, input_features=None):
        """Columnas de entrada más las variables generadas."""
        check_is_fitted(self, "new_features_")
        return np.asarray(
            [*self.feature_names_in_, *self.new_features_], dtype=object
        )


class Winsorizer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Recorta cada columna a los percentiles aprendidos en el ajuste."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        """Aprende los percentiles ``lower`` y ``upper`` por columna."""
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        values = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = values.shape[1]
        self.lower_, self.upper_ = np.nanquantile(
            values, [self.lower, self.upper], axis=0
        )
        return self

    def transform(self, X):
        """Recorta ``X`` a los límites aprendidos."""
        check_is_fitted(self, "lower_")
        values = np.asarray(X, dtype=np.float64)
        return np.clip(values, self.lower_, self.upper_)


def clip_non_negative(X):
    """Evita valores negativos antes de ``log1p``."""
    return np.clip(X, 0, None)
