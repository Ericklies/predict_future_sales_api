# Deploy del API en Hugging Face Spaces

Requisitos: cuenta en <https://huggingface.co> y el Release `v1.0.0` con
`full_pipeline.pkl` publicado en GitHub (el build lo descarga).

1. En Hugging Face: **New Space** → nombre `predict_future_sales_api` →
   SDK **Docker** → plantilla *Blank* → visibilidad pública.
2. Crear un token con permiso *write* (Settings → Access Tokens).
3. Desde este repo:

   ```bash
   git remote add hf https://huggingface.co/spaces/<usuario_hf>/predict_future_sales_api
   git push hf main
   ```

   (usuario: tu usuario de HF; contraseña: el token).
4. El Space lee el encabezado YAML del `README.md` (`sdk: docker`,
   `app_port: 8000`), construye el `Dockerfile` y descarga el modelo.
5. Verificar:

   ```bash
   curl https://<usuario_hf>-predict-future-sales-api.hf.space/health
   ```

6. Configurar esa URL como `SALES_API_URL` en la web app
   (Streamlit Community Cloud → *Settings → Secrets*).

Notas:

- El plan gratuito se suspende tras inactividad; la primera llamada puede
  tardar ~30 s mientras despierta. La web app usa `read timeout = 30 s`.
- En HF los logs (`logs/api.log`) viven dentro del contenedor y se
  pierden al reiniciar; la salida también va a la consola del Space.
- Hora del servidor en UTC.
