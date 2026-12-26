# LungVision AI
### End-to-end chest X-ray classification research workstation · v1.0.0

A medical-inspired AI research interface using the original trained DenseNet121 model shared by Arif Miah. **Not a diagnostic device or clinical decision tool.** No retraining is required.

## Results (from the provided Colab model bundle)

| Metric | Internal held-out result |
|---|---:|
| Test images | 2,813 |
| Accuracy | 89.94% |
| Macro F1 | 90.70% |
| Balanced accuracy | 91.67% |
| Macro OvR ROC-AUC | 98.53% |
| Macro average precision | 97.09% |

Validation comparison: DenseNet121 90.60%, EfficientNetB0 89.32%, Custom CNN 87.92% (macro F1). Internal metrics are not clinical validation.

![Model comparison](reports/figures/05_model_comparison.png)

## Architecture

```mermaid
flowchart LR
    A[PNG/JPEG research image] --> B[Streamlit workstation]
    B --> C[FastAPI authenticated endpoints]
    C --> D[Image validation and TF resize]
    D --> E[DenseNet121 native Keras]
    E --> F[Temperature scaling]
    E --> G[Optional Grad-CAM]
    F --> B
    G --> B
```

- Single-image analysis, interactive probability display, confidence flag and optional Grad-CAM.
- Sequential batch review and CSV/JSON result export.
- Recorded evaluation dashboard, plots, training curves, class performance, calibration.
- API auth, input validation, health/readiness, model metadata, Docker support.
- Model SHA-256 verification, unit/contract tests and CI. No fake live outputs.
- Lightweight frontend separate from TensorFlow process.

## Quick start (Windows, Anaconda Prompt)

```bat
conda create -n lungvision-ai python=3.13 -y
conda activate lungvision-ai
python -m pip install --upgrade pip
python -m pip install -r requirements-api.txt
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
copy .env.example .env
python scripts/check_bundle.py
python -m unittest discover -v
python -m scripts.smoke_test --gradcam
```

Start backend (one terminal):
```bat
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```
Start dashboard (second terminal, same conda environment):
```bat
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

- Dashboard: http://localhost:8501
- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Readiness: http://127.0.0.1:8000/ready (key if enabled)

See [Windows setup](docs/RUN_WINDOWS.md) for troubleshooting and [deployment guide](docs/DEPLOYMENT.md) for Render/Streamlit configuration. Install the pinned original TF/Keras versions only if compatible wheels are available for your platform. The supplied tests do not substitute for actual local TensorFlow inference.

## Project structure
```text
lungvision-ai/
├── api/                 # FastAPI endpoints and schemas
├── core/                # model, validation, postprocessing, API client
├── models/              # original .keras model, metadata, SHA-256
├── reports/             # original test metrics and evaluation charts
├── notebooks/           # original training notebook
├── assets/              # dashboard styles
├── scripts/             # static / real smoke checks, Windows launchers
├── tests/               # mocked API & deterministic unit tests
├── docs/                # model card, API, run and deployment guide
├── .streamlit/          # frontend theme
├── .github/workflows/    # CI
├── streamlit_app.py
├── requirements.txt    # frontend-only (Streamlit Cloud)
├── requirements-api.txt
├── requirements-dev.txt
├── Dockerfile
├── render.yaml
└── .env.example
```

## Dataset and limitations
[COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database). See [model card](docs/MODEL_CARD.md).
No verified patient-level independence or external validation. Softmax scores can be wrong with high confidence. Normal is only a dataset label, not a clean bill of health. Grad-CAM is not a lesion map. Use authorized de-identified research images only; do not upload real patient records. Verify dataset/upstream license terms before redistributing weights or commercial use.

## Developer
**Arif Miah** · AI Engineering  
[GitHub](https://github.com/arif-miah-ai) · [LinkedIn](https://www.linkedin.com/in/arif-miahai/) · [Kaggle](https://www.kaggle.com/miadul)

## References
- Chowdhury et al., IEEE Access, 2020, https://doi.org/10.1109/ACCESS.2020.3010287
- Rahman et al., Computers in Biology and Medicine, 2021, https://doi.org/10.1016/j.compbiomed.2021.104319
