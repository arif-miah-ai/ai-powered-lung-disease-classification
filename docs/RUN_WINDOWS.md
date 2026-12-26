# Windows local setup — Arif's workflow

## 1. Extract the ZIP and open the project
Extract the outer archive. The actual project root is `lungvision-ai`, where `streamlit_app.py`, `requirements-api.txt` and `models/` are located.

Open Anaconda Prompt (not the ordinary CMD if conda is not recognized). Navigate to the extracted project. Example (adjust path to your actual location):

```bat
cd /d "%USERPROFILE%\Downloads\LungVision_AI_V1.0.0_End_to_End_Project\lungvision-ai"
conda create -n lungvision-ai python=3.13 -y
conda activate lungvision-ai
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-api.txt
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
copy .env.example .env
```

Python 3.13 is selected to match the original Colab export's observed Python cache tag. The original model records TensorFlow 2.22.0 and Keras 3.15.1; these exact pins are preferred. Availability of matching wheels for your Windows/CPU/Python platform must be checked. If installation says "No matching distribution found", send the complete pip error and `python --version`; don't arbitrarily downgrade TensorFlow/Keras and overwrite model files. On Windows, configure a missing Microsoft Visual C++ runtime if the official TensorFlow installation instructions require it.

## 2. Verify model files and run actual CPU smoke check

```bat
python scripts/check_bundle.py
python -m unittest discover -v
python -m scripts.smoke_test --gradcam
```

The first two checks are static and mock-based. The final command actually loads the supplied model and runs a synthetic image to check the inference/Grad-CAM path. Its predicted label is meaningless. For an authorized de-identified real dataset example:

```bat
python -m scripts.smoke_test --image "C:\path\to\research_xray.png" --gradcam
```

## 3. Terminal 1 — FastAPI

```bat
conda activate lungvision-ai
cd /d "YOUR_EXTRACTED_PROJECT_PATH\lungvision-ai"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs. Use /ready to load and verify the model; health only verifies server liveness. The backend loads on first readiness or inference request. Keep this terminal running.

## 4. Terminal 2 — Streamlit

```bat
conda activate lungvision-ai
cd /d "YOUR_EXTRACTED_PROJECT_PATH\lungvision-ai"
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open http://localhost:8501. Click Check connection in the sidebar. Choose Image review and select an authorized, de-identified PNG/JPEG research image. The demo does not store persistent prediction history.

## 5. Troubleshooting

- Conda is not recognized: open Anaconda Prompt, then enter `code .` if VS Code's command is installed, or open the project folder in VS Code and select the conda interpreter.
- Port 8000 already used: stop the previous server or use a different port and set LUNGVISION_API_URL in .env. Restart the dashboard.
- API error 401: both backend .env and Streamlit secret/environment must use the same API key.
- API error 503: check TensorFlow installation, model checksum and server console.
- Low RAM: keep one Uvicorn worker, close unnecessary apps, run single-image first. Batch processing is sequential; Grad-CAM can consume more memory. If 4GB Windows RAM is insufficient, test via Colab/hosted CPU rather than retraining.
- Do not upload real identifiable patient images to hosted demos.

To enable local authentication, edit .env: set LUNGVISION_API_KEY to your own secret and set LUNGVISION_REQUIRE_KEY=true. Restart both processes.
