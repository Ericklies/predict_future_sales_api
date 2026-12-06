"""Fixtures compartidas de pytest."""

import os
import tempfile
from collections.abc import Iterator

# Los logs de las pruebas van a una carpeta temporal, no a logs/api.log.
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="api_logs_"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import config  # noqa: E402
from app.main import app  # noqa: E402

requiere_modelo = pytest.mark.skipif(
    not config.MODEL_PATH.exists(),
    reason="Falta models/full_pipeline.pkl (ver README).",
)


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    """Cliente HTTP con el ciclo de vida del API (carga el modelo).

    Yields:
        Cliente de pruebas de FastAPI.
    """
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def fila_valida() -> dict[str, int]:
    """Fila de entrada válida (par presente en test.csv).

    Returns:
        Diccionario con las columnas del pipeline.
    """
    return {"date_block_num": 34, "shop_id": 31, "item_id": 20949}
