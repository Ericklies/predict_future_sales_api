---
title: Predict Future Sales API
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
---

# API de predicción — Predict Future Sales

API REST (FastAPI + Uvicorn + Pydantic) que expone el pipeline entrenado en
la Fase 2 del proyecto (LightGBM) para estimar las **ventas mensuales
(`item_cnt_month`) de un producto en una tienda**.

- Repo de las fases 1 y 2 (EDA y pipeline):
  <https://github.com/Ericklies/develcd9614709>
- Web app que consume este API:
  <https://github.com/Ericklies/predict_future_sales_webapp>
- Decisiones de diseño: [docs/decisions.md](docs/decisions.md)

## Arranque rápido (local)

Requiere **Python 3.11**.

```bash
cd predict_future_sales_api
python -m venv .venv
source .venv/Scripts/activate        # Windows (Git Bash)
# source .venv/bin/activate          # Linux / macOS
pip install -r requirements.txt
python scripts/download_model.py     # descarga models/full_pipeline.pkl
uvicorn app.main:app --reload        # http://127.0.0.1:8000/docs
```

Atajos: `make dev`, `make test`, `make lint` o `bash scripts/dev.sh`.

### Con Docker

```bash
docker compose up --build            # http://127.0.0.1:8000/docs
```

## Cómo obtener el modelo (`.pkl`)

El archivo `models/full_pipeline.pkl` (15,7 MB) **no se versiona**. Se
publica como asset del GitHub Release
[`v1.0.0`](https://github.com/Ericklies/predict_future_sales_api/releases/tag/v1.0.0).

- Automático: `python scripts/download_model.py` (verifica SHA-256
  `7d12c442…a833`). Otra URL: variable `MODEL_URL`.
- Manual: descargar el asset y guardarlo en `models/full_pipeline.pkl`.
- Regenerarlo: ejecutar el notebook `05` del repo de la Fase 2, que
  escribe `models/full_pipeline.pkl`, y copiarlo aquí.

Si el archivo falta o no carga, el API arranca igual y `/health` responde
**503 `degraded`** con la causa.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/predict_one_row` | Predice un par tienda-producto |
| `POST` | `/predict_multiple_rows` | Predice de 1 a 1000 pares (arreglo JSON sin llave contenedora) |
| `GET` | `/health` | Estado del API y del modelo |

## Columnas de entrada

El pipeline solo necesita **3 columnas**. Los lags, medias móviles,
precio del mes anterior, ciudad y categoría se calculan **dentro del
pipeline** a partir del histórico embebido (meses 0–33).

| Columna | Descripción | Tipo | Valores válidos | Nullable |
|---|---|---|---|---|
| `date_block_num` | Mes consecutivo desde enero 2013 (= 0). **34 = noviembre 2015** (mes de Kaggle) | entero | 0 – 34 | No |
| `shop_id` | ID de la tienda (`shops.csv`). Las tiendas 0, 1 y 11 se consolidaron en 57, 58 y 10 en la Fase 1 | entero | 0 – 99 (en entrenamiento: 2–59) | No |
| `item_id` | ID del producto (`items.csv`) | entero | 0 – 99 999 (en entrenamiento: 0–22 169) | No |

- Las tres son **obligatorias** y no admiten `null` (ver ADR-02). Los
  valores deben ser enteros JSON: `"5"` o `5.5` se rechazan.
- Columnas adicionales se ignoran sin error.
- IDs no vistos en entrenamiento **no se rechazan**: se predicen y se
  advierte en `logs/api.log`.
- La predicción se recorta a `[0, 20]`, como en la Fase 2.

## Ejemplos con `curl`

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{"date_block_num": 34, "shop_id": 5, "item_id": 5037}'
```

```json
{"uuid": "c4946d6f-93c5-46bd-bf93-a7b0de6352ee",
 "item_cnt_month": 0.3998,
 "timestamp": "2026-12-06 14:32:16"}
```

```bash
curl -X POST http://127.0.0.1:8000/predict_multiple_rows \
  -H "Content-Type: application/json" \
  -d '[{"date_block_num": 34, "shop_id": 5, "item_id": 5037},
       {"date_block_num": 34, "shop_id": 5}]'
```

```json
[{"uuid": "84cab924-…", "item_cnt_month": 0.3998,
  "timestamp": "2026-12-06 14:32:16", "error": null},
 {"uuid": "4c56eeb9-…", "item_cnt_month": null,
  "timestamp": "2026-12-06 14:32:16",
  "error": "item_id: campo obligatorio ausente"}]
```

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","model_loaded":true,"version":"1.0.0"}
```

## Códigos de respuesta

| Código | Cuándo |
|---|---|
| 200 | Predicción correcta (en el lote, también con filas inválidas: traen `error`) |
| 422 | Falta una columna, tipo inválido o fuera de rango; lote que no es arreglo, vacío o > 1000 |
| 500 | El modelo generó NaN o infinito (`/predict_one_row`); en el lote va en `error` de la fila |
| 503 | Modelo no cargado |

## Logs

`logs/api.log` (rotación 5 MB × 5). Cada solicitud: uuid, endpoint, IP,
código y duración en ms. Advertencias: IDs/categorías/ciudades no vistos,
valores imputados, predicción recortada y predicción mayor al percentil
99 de train (5 unidades). Detalle en ADR-09.

## Pruebas y estilo

```bash
pip install -r requirements-dev.txt
python -m pytest -q          # 22 pruebas (requieren el .pkl)
python -m ruff check .       # PEP 8, 79 caracteres, docstrings Google
```

## Estructura

```
app/
  main.py              # FastAPI, middleware de logs, endpoints
  config.py            # rutas, versión, límites y umbrales
  schemas.py           # modelos Pydantic
  services/model.py    # carga única del pipeline y predict()
  services/logging.py  # logger a logs/api.log
eda_predict_future_sales/features.py  # clases custom de la Fase 2
scripts/download_model.py             # descarga el .pkl del Release
tests/                                # pytest
```

## Notas de versión

Las librerías del pipeline están fijadas a las del entorno de
entrenamiento de la Fase 2: **scikit-learn 1.9.1, joblib 1.6.0, pandas
3.1.1, numpy 2.4.6, scipy 1.17.1, lightgbm 4.7.0** (Python 3.11.9). No
actualizarlas sin re-serializar el modelo.

## Deploy en Hugging Face Spaces

Ver [docs/deploy_hf_spaces.md](docs/deploy_hf_spaces.md). El encabezado
YAML de este README es la configuración que lee el Space.
