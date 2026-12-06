"""Aplicación FastAPI: endpoints de predicción, salud y registro.

Arranque local::

    uvicorn app.main:app --reload   # http://127.0.0.1:8000/docs
"""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import ValidationError

from app import config
from app.schemas import (
    EJEMPLO_FILA,
    BatchPredictionItem,
    HealthResponse,
    PredictionResponse,
    SalesInput,
)
from app.services.logging import get_logger
from app.services.model import RowPrediction, model_service

logger = get_logger()

_MENSAJES_VALIDACION: dict[str, str] = {
    "missing": "campo obligatorio ausente",
    "int_type": "debe ser un número entero",
    "int_parsing": "debe ser un número entero",
    "greater_than_equal": "debe ser mayor o igual a {ge}",
    "less_than_equal": "debe ser menor o igual a {le}",
    "model_type": "la fila debe ser un objeto JSON",
    "dict_type": "la fila debe ser un objeto JSON",
}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Carga el pipeline una sola vez al iniciar el API.

    Args:
        _: Aplicación FastAPI (no se usa).

    Yields:
        Control a FastAPI mientras el API está activo.
    """
    model_service.load()
    yield


app = FastAPI(
    title=config.API_TITLE,
    version=config.API_VERSION,
    description=config.API_DESCRIPTION,
    lifespan=lifespan,
)


@app.middleware("http")
async def registrar_solicitud(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Asigna un uuid a cada solicitud y registra su duración.

    Args:
        request: Solicitud entrante.
        call_next: Siguiente manejador de la cadena.

    Returns:
        Respuesta con el encabezado ``X-Request-ID``.
    """
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    inicio = time.perf_counter()
    response = await call_next(request)
    duracion_ms = (time.perf_counter() - inicio) * 1000
    ip = request.client.host if request.client else "desconocida"
    logger.info(
        "uuid=%s endpoint=%s %s ip=%s status=%s duracion_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        ip,
        response.status_code,
        duracion_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


def _ahora() -> str:
    """Fecha y hora actual del servidor en ``YYYY-MM-DD HH:MM:SS``.

    Returns:
        Timestamp formateado.
    """
    return datetime.now().strftime(config.TIMESTAMP_FORMAT)


def _exigir_modelo() -> None:
    """Lanza 503 si el modelo no está cargado.

    Raises:
        HTTPException: 503 con la causa del fallo de carga.
    """
    if not model_service.ready:
        raise HTTPException(
            status_code=503,
            detail=model_service.load_error or "Modelo no cargado",
        )


def _registrar_advertencias(
    request_id: str, fila: dict[str, int], resultado: RowPrediction
) -> None:
    """Escribe en el log las advertencias de negocio de una fila.

    Args:
        request_id: uuid de la fila o de la solicitud.
        fila: Datos de entrada validados.
        resultado: Resultado de la predicción.
    """
    entrada = (
        f"mes={fila['date_block_num']} tienda={fila['shop_id']} "
        f"producto={fila['item_id']}"
    )
    for advertencia in resultado.warnings:
        logger.warning("uuid=%s %s | %s", request_id, entrada, advertencia)
    if not model_service.has_history(fila["shop_id"], fila["item_id"]):
        logger.info(
            "uuid=%s %s | par sin ventas previas (lags en 0)",
            request_id,
            entrada,
        )
    if resultado.error:
        logger.error("uuid=%s %s | %s", request_id, entrada, resultado.error)


def _describir_error(error: ValidationError) -> str:
    """Convierte un error de Pydantic en un motivo legible en español.

    Args:
        error: Excepción de validación de una fila.

    Returns:
        Motivos separados por ``;``.
    """
    motivos = []
    for detalle in error.errors():
        campo = ".".join(str(p) for p in detalle["loc"]) or "fila"
        plantilla = _MENSAJES_VALIDACION.get(detalle["type"], detalle["msg"])
        mensaje = plantilla.format(**detalle.get("ctx", {}))
        motivos.append(f"{campo}: {mensaje}")
    return "; ".join(motivos)


@app.get("/", include_in_schema=False)
def raiz() -> RedirectResponse:
    """Redirige a la documentación interactiva.

    Returns:
        Redirección a ``/docs``.
    """
    return RedirectResponse(url="/docs")


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
    summary="Estado del API y del modelo",
)
def health() -> JSONResponse:
    """Indica si el API está activo y si el modelo se cargó.

    Returns:
        200 con ``status=ok`` o 503 con ``status=degraded`` y la causa.
    """
    cuerpo = HealthResponse(
        status="ok" if model_service.ready else "degraded",
        model_loaded=model_service.ready,
        version=config.API_VERSION,
        detail=None if model_service.ready else model_service.load_error,
    )
    codigo = 200 if model_service.ready else 503
    return JSONResponse(
        status_code=codigo, content=cuerpo.model_dump(exclude_none=True)
    )


@app.post(
    "/predict_one_row",
    response_model=PredictionResponse,
    summary="Predice un par tienda-producto",
    responses={
        500: {"description": "El modelo generó NaN o infinito"},
        503: {"description": "Modelo no cargado"},
    },
)
def predict_one_row(fila: SalesInput, request: Request) -> PredictionResponse:
    """Predice las ventas mensuales de un par tienda-producto.

    Args:
        fila: Columnas de entrada del pipeline.
        request: Solicitud (para recuperar su uuid).

    Returns:
        uuid de la solicitud, predicción y timestamp.

    Raises:
        HTTPException: 500 si la predicción no es finita; 503 si el
            modelo no está cargado.
    """
    _exigir_modelo()
    request_id: str = request.state.request_id
    datos = fila.model_dump()
    resultado = model_service.predict([datos])[0]
    _registrar_advertencias(request_id, datos, resultado)
    if resultado.error or resultado.value is None:
        raise HTTPException(status_code=500, detail=resultado.error)
    return PredictionResponse(
        uuid=request_id,
        item_cnt_month=float(resultado.value),
        timestamp=_ahora(),
    )


@app.post(
    "/predict_multiple_rows",
    response_model=list[BatchPredictionItem],
    summary="Predice de 1 a 1000 pares tienda-producto",
    responses={503: {"description": "Modelo no cargado"}},
)
def predict_multiple_rows(
    filas: Annotated[
        list[Any],
        Body(
            min_length=config.MIN_BATCH_SIZE,
            max_length=config.MAX_BATCH_SIZE,
            openapi_examples={
                "lote_mixto": {
                    "summary": "Lote con una fila inválida",
                    "value": [
                        EJEMPLO_FILA,
                        {"date_block_num": 34, "shop_id": 5},
                        {"date_block_num": 34, "shop_id": 5, "item_id": 5037},
                    ],
                }
            },
        ),
    ],
    request: Request,
) -> list[BatchPredictionItem]:
    """Predice un arreglo JSON de pares, sin detenerse por filas inválidas.

    Args:
        filas: Arreglo JSON (sin llave contenedora) de 1 a 1000 objetos.
        request: Solicitud (para recuperar su uuid).

    Returns:
        Un resultado por fila, en el mismo orden de entrada.

    Raises:
        HTTPException: 503 si el modelo no está cargado.
    """
    _exigir_modelo()
    request_id: str = request.state.request_id
    timestamp = _ahora()
    uuids = [str(uuid.uuid4()) for _ in filas]
    errores: dict[int, str] = {}
    validas: dict[int, dict[str, int]] = {}
    for posicion, fila in enumerate(filas):
        try:
            validas[posicion] = SalesInput.model_validate(fila).model_dump()
        except ValidationError as exc:
            errores[posicion] = _describir_error(exc)

    posiciones = list(validas)
    predicciones = model_service.predict([validas[p] for p in posiciones])
    resultados = dict(zip(posiciones, predicciones, strict=True))

    salida = []
    for posicion in range(len(filas)):
        resultado = resultados.get(posicion)
        if resultado is not None:
            _registrar_advertencias(
                uuids[posicion], validas[posicion], resultado
            )
            error = resultado.error
            valor = resultado.value
        else:
            error, valor = errores[posicion], None
            logger.warning(
                "uuid=%s fila %d inválida | %s",
                uuids[posicion],
                posicion,
                error,
            )
        salida.append(
            BatchPredictionItem(
                uuid=uuids[posicion],
                item_cnt_month=None if valor is None else float(valor),
                timestamp=timestamp,
                error=error,
            )
        )
    logger.info(
        "uuid=%s lote de %d filas: %d válidas, %d con error",
        request_id,
        len(filas),
        sum(item.error is None for item in salida),
        sum(item.error is not None for item in salida),
    )
    return salida
