"""Logger del API hacia ``logs/api.log`` con rotación de archivos."""

import logging
from logging.handlers import RotatingFileHandler

from app import config

LOGGER_NAME: str = "sales_api"
_FORMAT: str = "%(asctime)s | %(levelname)-7s | %(message)s"


def get_logger() -> logging.Logger:
    """Devuelve el logger del API, configurándolo la primera vez.

    Escribe en ``logs/api.log`` (5 MB x 5 respaldos) y en consola.

    Returns:
        Logger configurado y reutilizable entre módulos.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_FORMAT)

    file_handler = RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=config.LOG_MAX_BYTES,
        backupCount=config.LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
