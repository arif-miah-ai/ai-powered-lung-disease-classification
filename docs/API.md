# API reference

Base URL local: http://127.0.0.1:8000. Swagger: /docs.

Method | Route | Purpose
---|---|---
GET | / | Service information
GET | /health | Liveness; reports loaded state without importing TensorFlow
GET | /ready | Authenticated model load and readiness
GET | /v1/model | Model metadata and recorded internal test metrics
POST | /v1/predict | Multipart field file, optional explain=true
POST | /v1/predict/batch | Repeated multipart field files (1–8)

When configured, send the X-API-Key header on /ready and /v1/* requests.
Limits: each file 10 MiB, 20 megapixels, PNG/JPEG only; batch max 8 and 40 MiB total. The service validates decodeability but does not establish medical modality or health status. Uploaded bytes are not intentionally persisted; framework temporary multipart handling may use disk.

### Local curl example (Windows Command Prompt)
```bat
curl.exe -X POST "http://127.0.0.1:8000/v1/predict" -H "X-API-Key: YOUR_KEY" -F "file=@research_xray.png" -F "explain=true"
```
Omit the key header if local API authentication is disabled. Output includes predicted_dataset_label, confidence, probabilities, review_required, review_threshold, model_version, image dimensions, explanation_status, optional Grad-CAM PNG (base64), latency_ms and research-only notice. Clinical diagnosis is explicitly outside the app's scope. If explanation generation fails, label scores remain available and explanation_status is unavailable.

Status codes: 401 authentication, 413 upload too large, 422 invalid input, 503 model or configuration unavailable, 500 unexpected inference error. The dashboard handles these responses.
