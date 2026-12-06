"""Pruebas de /health."""

from pathlib import Path

from fastapi.testclient import TestClient

from app import config
from app.services.model import model_service
from tests.conftest import requiere_modelo


@requiere_modelo
def test_health_ok(client: TestClient) -> None:
    """Con el modelo cargado responde 200 y status ok."""
    respuesta = client.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json() == {
        "status": "ok",
        "model_loaded": True,
        "version": config.API_VERSION,
    }


def test_health_degradado_sin_modelo(
    client: TestClient, tmp_path: Path
) -> None:
    """Sin .pkl el API sigue vivo, /health da 503 y predecir da 503."""
    model_service.load(tmp_path / "no_existe.pkl")
    try:
        respuesta = client.get("/health")
        assert respuesta.status_code == 503
        cuerpo = respuesta.json()
        assert cuerpo["status"] == "degraded"
        assert cuerpo["model_loaded"] is False
        assert "no_existe.pkl" in cuerpo["detail"]

        fila = {"date_block_num": 34, "shop_id": 31, "item_id": 20949}
        assert client.post("/predict_one_row", json=fila).status_code == 503
    finally:
        model_service.load()
