# Decisiones de diseño (ADR) — API de predicción

Cada entrada: contexto → decisión → consecuencias.

## ADR-01. Entrada de 3 columnas; los lags se calculan dentro del pipeline

- **Contexto.** El pipeline de la Fase 2 (`models/full_pipeline.pkl`)
  declara `feature_names_in_ = [date_block_num, shop_id, item_id]`. Su paso
  `LagFeatureBuilder` lleva embebido el histórico mensual (1,6 M filas,
  meses 0–33) y genera internamente lags 1/2/3/6/12, medias móviles 3/6,
  totales del mes anterior, precio del mes anterior, antigüedad del par y
  del producto, mes y días del mes. `Mapper` agrega ciudad y categoría.
- **Decisión.** El JSON de entrada tiene solo esas 3 columnas. El cliente
  no envía lags.
- **Consecuencias.** La web app no necesita calcular lags. El API puede
  predecir cualquier mes 0–34 consultando solo meses anteriores (sin fuga).

## ADR-02. Las 3 columnas son obligatorias y NO admiten `null`

- **Contexto.** El PDF sugiere que las columnas obligatorias admitan
  `null` porque el pipeline imputa. En este pipeline las 3 columnas son
  llaves: con `shop_id = NaN` el pipeline no falla, pero convierte NaN a
  entero de forma indefinida y devuelve una predicción sin sentido.
- **Decisión (aprobada por el usuario).** `StrictInt`, sin `null`;
  `date_block_num` en 0–34, `shop_id` en 0–99, `item_id` en 0–99 999.
  Columnas extra se ignoran (`extra="ignore"`).
- **Consecuencias.** `null`, texto, `"5"` o `5.5` → 422 con el `detail`
  estándar de FastAPI.

## ADR-03. Límites superiores de IDs (99 y 99 999)

- **Contexto.** El histórico se indexa con la llave
  `(mes * 100 + tienda) * 100_000 + producto`. Un `shop_id ≥ 100` o un
  `item_id ≥ 100 000` colisionaría con la llave de otro par y el API
  devolvería lags de otro producto **sin error visible**.
- **Decisión.** Rechazar esos valores con 422. Es un límite técnico, no
  de negocio: los IDs reales llegan a 59 (tiendas) y 22 169 (productos).
- **Consecuencias.** Dentro de esos límites, cualquier ID no visto se
  acepta y solo se advierte en el log (política del PDF).

## ADR-04. Clip `[0, 20]` en el API

- **Contexto.** El clip de la Fase 2 se aplicaba en el notebook 05, fuera
  del pipeline. LightGBM puede devolver valores negativos o > 20.
- **Decisión.** El API recorta a `[0, 20]` y registra una advertencia
  cuando la predicción cruda queda fuera de ese rango.

## ADR-05. Ejecución en dos tramos para detectar imputaciones

- **Decisión.** `preproc[:2]` (Mapper + LagFeatureBuilder) →
  `preproc['columns']` → modelo. Las variables intermedias permiten
  advertir lo que el pipeline va a imputar (ciudad o categoría
  desconocidas, `item_price_lag_1` sin dato) sin calcular dos veces.
- **Verificación.** Las 214 200 filas de `test.csv` dan diferencia 0,0
  frente a `pipeline.predict` del entorno de la Fase 2.

## ADR-06. Clases custom copiadas con la misma ruta de módulo

- **Contexto.** joblib guarda las clases por referencia:
  `eda_predict_future_sales.features.{Mapper, LagFeatureBuilder,
  Winsorizer, clip_non_negative}`.
- **Decisión.** El repo incluye `eda_predict_future_sales/features.py`
  con esas piezas sin cambios de lógica (solo reformateo a 79 columnas),
  sin dependencias de entrenamiento.
- **Consecuencias.** No se reentrena ni se re-serializa el modelo.
  Cambiar la lógica de `transform` rompería la equivalencia.

## ADR-07. Versiones fijas iguales a la Fase 2

scikit-learn 1.9.1, joblib 1.6.0, pandas 3.1.1, numpy 2.4.6, scipy
1.17.1, lightgbm 4.7.0 y Python 3.11. El `.pkl` no guarda la versión de
sklearn en su estado, así que se tomaron del `.venv` donde se entrenó.

## ADR-08. Manejo de errores

| Caso | Respuesta |
|---|---|
| Falta columna / tipo inválido en `/predict_one_row` | 422 (`detail` de FastAPI) |
| Body de `/predict_multiple_rows` no es arreglo, vacío o > 1000 | 422 para todo el lote |
| Fila inválida dentro del lote | 200; esa fila `item_cnt_month: null` + `error` en español |
| Predicción NaN/inf en `/predict_one_row` | 500 con `detail` |
| Predicción NaN/inf en una fila del lote | 200; `error` en esa fila |
| Modelo no cargado | `/health` 503 `degraded`; predicción 503 |
| Falla del pipeline en el lote completo | Reintento fila por fila |

## ADR-09. Política de logs

- `logs/api.log` con `RotatingFileHandler` (5 MB × 5), UTF-8.
- Por solicitud (middleware): uuid, método + ruta, IP (best-effort,
  `request.client.host`), código HTTP, duración en ms.
- Por fila: uuid de la fila, mes/tienda/producto y advertencias:
  - `shop_id` / `item_id` / categoría / ciudad no vistos (contra
    `categories_` de los `OrdinalEncoder` del pipeline).
  - Valores imputados (detectados en las variables intermedias).
  - Predicción cruda fuera de `[0, 20]` (recortada).
  - Predicción > 5,0 = percentil 99 de `item_cnt_month` recortado en
    train (meses 0–26 del grid de la Fase 2).
  - INFO: par sin ventas previas (sus lags son 0).
- Nunca se registra el `.pkl`, contenido binario ni el body completo.
- El uuid de `/predict_one_row` es el mismo de la solicitud (encabezado
  `X-Request-ID`). En el lote, cada fila tiene su uuid y el resumen del
  lote usa el uuid de la solicitud.

## ADR-10. Distribución del `.pkl`

- **Decisión (usuario).** Asset `full_pipeline.pkl` en el GitHub Release
  `v1.0.0` de este repo. `scripts/download_model.py` lo descarga y
  verifica el SHA-256. No se usa Git LFS ni se commitea.

## ADR-11. Deploy

- Local: `uvicorn` o `docker compose`.
- Nube: Hugging Face Spaces (SDK Docker, `app_port: 8000`). La imagen
  descarga el `.pkl` del Release durante el build.
- El timestamp usa la hora local del servidor. En docker compose se fija
  `TZ=America/Guatemala`; en HF Spaces es UTC salvo que se defina la
  variable `TZ` en la configuración del Space.
