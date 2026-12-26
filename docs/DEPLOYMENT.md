# Deployment guide

## GitHub

Review dataset/upstream licenses and weight redistribution terms before publishing the bundled model or making the repository public. Prefer a private repository until verified. No raw dataset is included. Keep .env and .streamlit/secrets.toml private. Model file is approximately 28.81 MiB. Remove or redact personal paths from training reports if your data contains sensitive content. 

```bash
git init
git add .
git commit -m "Initial LungVision AI v1.0.0 research application"
git branch -M main
git remote add origin https://github.com/arif-miah-ai/lungvision-ai.git
git push -u origin main
```

Create the GitHub repository before pushing; the URL above is a proposed repository, not a verified existing one.

## Render API (Docker)

Use a Docker web service or import the provided render.yaml blueprint from the repository. Confirm CPU/RAM and image build resource availability; TensorFlow DenseNet inference can exceed small/free instance RAM. Use a service plan with enough memory after measurements. Do not assume free hosting works. Container uses Python 3.13 and pins exported TensorFlow/Keras versions. Configure LUNGVISION_REQUIRE_KEY=true and a strong random LUNGVISION_API_KEY, which must be kept private. The Docker CMD uses the platform PORT environment variable; /health is liveness, and /ready is authenticated model loading.

Verify live URLs:
- https://YOUR-API.onrender.com/health
- https://YOUR-API.onrender.com/docs
- /ready with X-API-Key

Use HTTPS, reverse-proxy request limits, rate limits, authentication and monitoring before any broader use. A public dashboard can still act as an API proxy to an authenticated backend; do not use it to process clinical data. Do not publish your API key in logs or code.

## Streamlit Community Cloud frontend

Deploy only after API readiness/inference succeeds. Select the GitHub repo and main file `streamlit_app.py`. The root requirements.txt contains only frontend dependencies; TensorFlow runs on the API. Add these secrets in the app's settings:

```toml
LUNGVISION_API_URL = "https://YOUR-API.onrender.com"
LUNGVISION_API_KEY = "YOUR-REAL-SECRET"
```

Do not put secrets in the public repository. Test single-image and batch inference using only authorized, de-identified research sample images. Hosted build/runtime compatibility and service memory limits are not verified by the included mock tests.

## Release checklist

- Local bundle checksum passes, mock tests pass, and real CPU smoke test passes.
- API key rejects unauthorized requests; model readiness and inference verified.
- Dashboard handles API errors, results, downloads and Grad-CAM.
- Dataset licensing for weight redistribution reviewed; model limitations documented.
- Create GitHub release v1.0.0 after deployment verification, not before.
