"""Pruebas de /predict_multiple_rows."""

from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.services.model import model_service
from tests.conftest import requiere_modelo

pytestmark = requiere_modelo


def test_lote_mixto(client: TestClient, fila_valida: dict) -> None:
    """Las filas inválidas traen error y las válidas se predicen."""
    lote = [
        fila_valida,
        {"date_block_num": 34, "shop_id": 5},
        {"date_block_num": 34, "shop_id": "cinco", "item_id": 5037},
        "no soy un objeto",
        {"date_block_num": 34, "shop_id": 5, "item_id": 5037},
    ]
    respuesta = client.post("/predict_multiple_rows", json=lote)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert len(cuerpo) == len(lote)

    validas = [cuerpo[0], cuerpo[4]]
    invalidas = cuerpo[1:4]
    for item in validas:
        assert item["error"] is None
        assert 0.0 <= item["item_cnt_month"] <= 20.0
    for item in invalidas:
        assert item["item_cnt_month"] is None
        assert item["error"]
    assert "item_id" in cuerpo[1]["error"]
    assert "shop_id" in cuerpo[2]["error"]

    assert len({item["timestamp"] for item in cuerpo}) == 1
    assert len({item["uuid"] for item in cuerpo}) == len(lote)


def test_mismo_orden_que_la_entrada(client: TestClient) -> None:
    """Cada resultado corresponde a su fila (comparado con /one_row)."""
    lote = [
        {"date_block_num": 34, "shop_id": s, "item_id": i}
        for s, i in [(5, 5037), (31, 20949), (28, 7893), (2, 5320)]
    ]
    multiple = client.post("/predict_multiple_rows", json=lote).json()
    for fila, item in zip(lote, multiple, strict=True):
        uno = client.post("/predict_one_row", json=fila).json()
        assert item["item_cnt_month"] == uno["item_cnt_month"]


def test_422_mas_de_1000(client: TestClient, fila_valida: dict) -> None:
    """Más de 1000 pares: 422 para todo el lote."""
    lote = [fila_valida] * 1001
    assert client.post("/predict_multiple_rows", json=lote).status_code == 422


def test_1000_es_el_limite(client: TestClient, fila_valida: dict) -> None:
    """Exactamente 1000 pares se aceptan."""
    lote = [fila_valida] * 1000
    respuesta = client.post("/predict_multiple_rows", json=lote)
    assert respuesta.status_code == 200
    assert len(respuesta.json()) == 1000


def test_422_lote_vacio(client: TestClient) -> None:
    """Un arreglo vacío: 422."""
    assert client.post("/predict_multiple_rows", json=[]).status_code == 422


def test_422_cuerpo_no_es_arreglo(
    client: TestClient, fila_valida: dict
) -> None:
    """Un objeto (o un arreglo con llave contenedora) no es válido."""
    for cuerpo in (fila_valida, {"filas": [fila_valida]}):
        respuesta = client.post("/predict_multiple_rows", json=cuerpo)
        assert respuesta.status_code == 422


def test_nan_por_fila(client: TestClient, fila_valida: dict) -> None:
    """NaN en una fila: error en esa fila, las demás se predicen."""
    modelo = model_service.pipeline.named_steps["model"]
    with patch.object(
        type(modelo), "predict", return_value=np.array([1.5, np.inf])
    ):
        respuesta = client.post(
            "/predict_multiple_rows", json=[fila_valida, fila_valida]
        )
    cuerpo = respuesta.json()
    assert respuesta.status_code == 200
    assert cuerpo[0]["item_cnt_month"] == 1.5
    assert cuerpo[1]["item_cnt_month"] is None
    assert "no numérico" in cuerpo[1]["error"]
