.PHONY: install modelo dev test lint docker

install:  ## Instala dependencias (incluye pruebas y ruff)
	python -m pip install -r requirements-dev.txt

modelo:  ## Descarga el .pkl del GitHub Release
	python scripts/download_model.py

dev:  ## Levanta el API en http://127.0.0.1:8000/docs
	python -m uvicorn app.main:app --reload --port 8000

test:  ## Ejecuta las pruebas
	python -m pytest -q

lint:  ## Revisa PEP 8 (79 caracteres) y docstrings
	python -m ruff check . && python -m ruff format --check .

docker:  ## Construye y levanta el contenedor
	docker compose up --build
