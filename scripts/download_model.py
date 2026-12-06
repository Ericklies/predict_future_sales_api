"""Descarga ``models/full_pipeline.pkl`` desde el GitHub Release del API.

Uso::

    python scripts/download_model.py            # versión por defecto
    MODEL_URL=<url> python scripts/download_model.py

Verifica el SHA-256 para garantizar que es el mismo pipeline de la Fase 2.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_URL: str = (
    "https://github.com/Ericklies/predict_future_sales_api/releases/"
    "download/v1.0.0/full_pipeline.pkl"
)
EXPECTED_SHA256: str = (
    "7d12c442362ab6ad99e3c13714def50d6c5e8cac6276bb8e69ab42b9fe15a833"
)
DESTINO: Path = (
    Path(__file__).resolve().parent.parent / "models" / "full_pipeline.pkl"
)


def sha256(path: Path) -> str:
    """Calcula el SHA-256 de un archivo.

    Args:
        path: Archivo a resumir.

    Returns:
        Hash hexadecimal.
    """
    digest = hashlib.sha256()
    with path.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            digest.update(bloque)
    return digest.hexdigest()


def main() -> int:
    """Descarga y verifica el modelo si aún no existe.

    Returns:
        Código de salida (0 = éxito).
    """
    if DESTINO.exists() and sha256(DESTINO) == EXPECTED_SHA256:
        print(f"El modelo ya existe y es válido: {DESTINO}")
        return 0

    url = os.getenv("MODEL_URL", DEFAULT_URL)
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    temporal = DESTINO.with_suffix(".part")
    print(f"Descargando {url} ...")
    try:
        urllib.request.urlretrieve(url, temporal)  # noqa: S310
    except OSError as exc:
        print(f"No se pudo descargar el modelo: {exc}", file=sys.stderr)
        return 1

    obtenido = sha256(temporal)
    if obtenido != EXPECTED_SHA256:
        temporal.unlink(missing_ok=True)
        print(
            f"SHA-256 inesperado ({obtenido}); se descarta el archivo.",
            file=sys.stderr,
        )
        return 1
    temporal.replace(DESTINO)
    print(f"Modelo guardado en {DESTINO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
