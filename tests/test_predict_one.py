"""Pruebas de /predict_one_row."""

import re
import uuid
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.services.model import model_service
from tests.conftest import requiere_modelo

pytestmark = requiere_modelo

PATRON_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def test_caso_feliz(client: TestClient, fila_valida: dict) -> None:
    """Responde uuid4, predicción en [0, 20] y timestamp con formato."""
    respuesta = client.post("/predict_one_row", json=fila_valida)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert set(cuerpo) == {"uuid", "item_cnt_month", "timestamp"}
    assert uuid.UUID(cuerpo["uuid"]).version == 4
    assert isinstance(cuerpo["item_cnt_month"], float)
    assert 0.0 <= cuerpo["item_cnt_month"] <= 20.0
    assert PATRON_TIMESTAMP.match(cuerpo["timestamp"])


def test_coincide_con_pipeline(client: TestClient, fila_valida: dict) -> None:
    """La predicción es igual a pipeline.predict recortado a [0, 20]."""
    import pandas as pd

    esperado = model_service.pipeline.predict(pd.DataFrame([fila_valida]))
    esperado = float(np.clip(esperado[0], 0, 20))
    cuerpo = client.post("/predict_one_row", json=fila_valida).json()
    assert cuerpo["item_cnt_month"] == pytest.approx(esperado, abs=1e-4)


def test_columnas_extra_se_ignoran(
    client: TestClient, fila_valida: dict
) -> None:
    """Las columnas adicionales no producen error."""
    fila = {**fila_valida, "ID": 7, "item_price": 899.0}
    assert client.post("/predict_one_row", json=fila).status_code == 200


def test_id_no_visto_responde_igual(client: TestClient) -> None:
    """Un producto no visto se advierte en el log pero se predice."""
    fila = {"date_block_num": 34, "shop_id": 5, "item_id": 99_000}
    assert client.post("/predict_one_row", json=fila).status_code == 200


@pytest.mark.parametrize("columna", ["date_block_num", "shop_id", "item_id"])
def test_422_columna_faltante(
    client: TestClient, fila_valida: dict, columna: str
) -> None:
    """Falta una columna obligatoria: 422 con detail estándar."""
    fila = {k: v for k, v in fila_valida.items() if k != columna}
    respuesta = client.post("/predict_one_row", json=fila)
    assert respuesta.status_code == 422
    detalle = respuesta.json()["detail"]
    assert detalle[0]["type"] == "missing"
    assert detalle[0]["loc"] == ["body", columna]


@pytest.mark.parametrize("valor", ["cinco", "5", 5.5, None])
def test_422_numerica_con_texto_o_null(
    client: TestClient, fila_valida: dict, valor: object
) -> None:
    """Texto, número como cadena, decimal o null en shop_id: 422."""
    fila = {**fila_valida, "shop_id": valor}
    assert client.post("/predict_one_row", json=fila).status_code == 422


def test_422_mes_fuera_de_rango(client: TestClient, fila_valida: dict) -> None:
    """El API acepta meses 0 a 34."""
    fila = {**fila_valida, "date_block_num": 35}
    assert client.post("/predict_one_row", json=fila).status_code == 422


def test_500_si_el_modelo_da_nan(
    client: TestClient, fila_valida: dict
) -> None:
    """Una predicción NaN devuelve 500."""
    modelo = model_service.pipeline.named_steps["model"]
    with patch.object(
        type(modelo), "predict", return_value=np.array([np.nan])
    ):
        respuesta = client.post("/predict_one_row", json=fila_valida)
    assert respuesta.status_code == 500
    assert "no numérico" in respuesta.json()["detail"]
