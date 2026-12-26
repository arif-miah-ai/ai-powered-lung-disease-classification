"""API contract tests using an explicitly injected mock model, never fake live inference."""
import unittest
from fastapi.testclient import TestClient
from api.main import create_app
from core.config import read_metadata, NOTICE, MAX_BYTES
from core.model import ModelUnavailable
from core.images import validate_image
from core.probabilities import build_prediction
from tests.test_core import image_bytes

class FakeEngine:
    def __init__(self):
        self.meta=read_metadata(); self.loaded=False; self.calls=0
    def ensure_ready(self): self.loaded=True
    def predict(self, data, explain=False):
        image=validate_image(data)
        self.ensure_ready(); self.calls+=1
        return {**build_prediction([.15,.15,.6,.1],self.meta),"image":image,
                "notice":NOTICE,"gradcam_png_base64":None,
                "explanation_status":"unavailable" if explain else "not_requested","latency_ms":1.0}

class FailingEngine(FakeEngine):
    def ensure_ready(self): raise ModelUnavailable("fake model unavailable")

class APITests(unittest.TestCase):
    def setUp(self):
        self.engine=FakeEngine()
        self.client=TestClient(create_app(self.engine,api_key="test-secret",require_key=True))
        self.headers={"X-API-Key":"test-secret"}
        self.png=image_bytes()
    def post(self,data=None,headers=None):
        return self.client.post("/v1/predict",files={"file":("image.png",self.png if data is None else data,"image/png")},headers=self.headers if headers is None else headers)
    def test_root(self): self.assertEqual(self.client.get("/").status_code,200)
    def test_health(self):
        r=self.client.get("/health")
        self.assertEqual(r.json()["status"],"ok")
        self.assertFalse(r.json()["model_loaded"])
        self.assertEqual(r.headers["Cache-Control"],"no-store")
    def test_auth_missing(self): self.assertEqual(self.post(headers={}).status_code,401)
    def test_auth_before_parsing(self):
        r=self.client.post("/v1/predict",content=b"invalid multipart",headers={"content-type":"multipart/form-data"})
        self.assertEqual(r.status_code,401)
    def test_auth_bad(self): self.assertEqual(self.post(headers={"X-API-Key":"wrong"}).status_code,401)
    def test_success(self):
        r=self.post(); self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["predicted_dataset_label"],"Normal")
        self.assertAlmostEqual(sum(r.json()["probabilities"].values()),1)
    def test_explanation_status(self):
        r=self.client.post("/v1/predict",files={"file":("x.png",self.png,"image/png")},data={"explain":"true"},headers=self.headers)
        self.assertEqual(r.status_code,200); self.assertEqual(r.json()["explanation_status"],"unavailable")
    def test_readiness(self):
        r=self.client.get("/ready",headers=self.headers)
        self.assertEqual(r.status_code,200); self.assertTrue(self.engine.loaded)
    def test_model_info(self):
        r=self.client.get("/v1/model",headers=self.headers)
        self.assertEqual(r.json()["metadata"]["model"],"DenseNet121")
        self.assertEqual(r.json()["test_metrics"]["test_images"],2813)
    def test_bad_image(self): self.assertEqual(self.post(b"corrupt").status_code,422)
    def test_empty_image(self): self.assertEqual(self.post(b"").status_code,422)
    def test_large_file(self): self.assertEqual(self.post(b"x"*(MAX_BYTES+1)).status_code,413)
    def test_batch(self):
        r=self.client.post("/v1/predict/batch",files=[("files",("x.png",self.png,"image/png"))]*2,headers=self.headers)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual([x["index"] for x in r.json()["predictions"]],[1,2])
    def test_invalid_batch_no_partial_inference(self):
        files=[("files",("a.png",self.png,"image/png")),("files",("b.png",b"bad","image/png"))]
        r=self.client.post("/v1/predict/batch",files=files,headers=self.headers)
        self.assertEqual(r.status_code,422); self.assertEqual(self.engine.calls,0)
    def test_batch_limit(self):
        r=self.client.post("/v1/predict/batch",files=[("files",("x.png",self.png,"image/png"))]*9,headers=self.headers)
        self.assertEqual(r.status_code,422)
    def test_required_key_missing_fails_closed(self):
        client=TestClient(create_app(FakeEngine(),api_key="",require_key=True))
        self.assertEqual(client.get("/ready").status_code,503)
    def test_model_unavailable(self):
        client=TestClient(create_app(FailingEngine(),api_key="",require_key=False))
        self.assertEqual(client.get("/ready").status_code,503)
        r=client.post("/v1/predict",files={"file":("x.png",self.png,"image/png")})
        self.assertEqual(r.status_code,503)
