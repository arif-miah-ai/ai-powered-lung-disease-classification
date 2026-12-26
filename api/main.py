"""FastAPI application: local or hosted research inference API."""
import hmac
import logging
import os
from typing import Annotated
from dotenv import load_dotenv
from fastapi import FastAPI, Depends, File, UploadFile, Form, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

from core.config import (ROOT, MAX_BYTES, MAX_BATCH, MAX_BATCH_BYTES, NOTICE,
                         REPORT_DIR, read_json, env_flag)
from core.images import InvalidImage, validate_image
from core.model import ModelService, ModelUnavailable

load_dotenv(ROOT/".env")
log=logging.getLogger("lungvision")

class ImageInfo(BaseModel):
    format:str
    width:int
    height:int

class Prediction(BaseModel):
    predicted_dataset_label:str
    confidence:float
    probabilities:dict[str,float]
    review_required:bool
    review_threshold:float
    model_version:str
    image:ImageInfo
    notice:str
    gradcam_png_base64:str|None=None
    explanation_status:str
    latency_ms:float

class BatchItem(Prediction):
    index:int

class BatchResponse(BaseModel):
    predictions:list[BatchItem]
    notice:str

async def read_upload(file:UploadFile):
    try:
        data=await file.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:
            raise HTTPException(413,"Image exceeds 10 MiB.")
        if not data:
            raise HTTPException(422,"Image is empty.")
        return data
    finally:
        await file.close()

def create_app(engine=None, *, api_key=None, require_key=None):
    service=engine if engine is not None else ModelService()
    key=os.getenv("LUNGVISION_API_KEY","") if api_key is None else api_key
    mandatory=env_flag("LUNGVISION_REQUIRE_KEY") if require_key is None else require_key
    app=FastAPI(title="LungVision AI | Research API",version=service.meta["version"],
        description=NOTICE+" Upload de-identified research images only.")
    app.state.engine=service

    def auth_failure(value):
        if mandatory and not key:
            return 503,"API authentication not configured."
        if key and (not value or not hmac.compare_digest(value.encode("utf-8"),key.encode("utf-8"))):
            return 401,"Valid X-API-Key required."
        return None

    @app.middleware("http")
    async def request_limit(request:Request,call_next):
        # Reject unauthorized inference requests before multipart parsing.
        if request.url.path.rstrip("/") in {"/ready","/v1/model","/v1/predict","/v1/predict/batch"}:
            failure=auth_failure(request.headers.get("X-API-Key"))
            if failure:
                status,detail=failure
                return JSONResponse(status_code=status,content={"detail":detail},
                                    headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"})
        # Early guard for known-size requests. Production proxy should also limit
        # streamed request sizes and rate; multipart parsers may use temp files.
        length=request.headers.get("content-length")
        if length:
            try:
                if int(length)<0 or int(length)>MAX_BATCH_BYTES+2*1024*1024:
                    return JSONResponse(status_code=413,content={"detail":"Request too large."})
            except ValueError:
                return JSONResponse(status_code=400,content={"detail":"Invalid Content-Length."})
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        return response

    def authorize(x_api_key:Annotated[str|None,Header(alias="X-API-Key")]=None):
        failure=auth_failure(x_api_key)
        if failure:
            raise HTTPException(*failure)

    @app.get("/")
    def root():
        return {"project":"LungVision AI","version":service.meta["version"],"docs":"/docs","health":"/health","notice":NOTICE}

    @app.get("/health")
    def health():
        return {"status":"ok","model_loaded":service.loaded,"version":service.meta["version"],
                "authentication_configured":bool(key)}

    @app.get("/ready",dependencies=[Depends(authorize)])
    def ready():
        try:
            service.ensure_ready()
            return {"status":"ready","model_loaded":True}
        except ModelUnavailable as exc:
            log.error("Model initialization failed: %s", type(exc.__cause__).__name__)
            raise HTTPException(503,"Model unavailable; check backend setup.") from exc

    @app.get("/v1/model",dependencies=[Depends(authorize)])
    def model_info():
        return {"metadata":service.meta,"test_metrics":read_json(REPORT_DIR/"test_metrics.json"),"notice":NOTICE}

    def run_prediction(data,explain):
        try:
            return service.predict(data,explain)
        except InvalidImage as exc:
            raise HTTPException(422,str(exc)) from exc
        except ModelUnavailable as exc:
            log.error("Model initialization failed: %s",type(exc.__cause__).__name__)
            raise HTTPException(503,"Model unavailable; check backend setup.") from exc
        except Exception as exc:
            log.error("Inference failed: %s",type(exc).__name__)
            raise HTTPException(500,"Inference failed.") from exc

    @app.post("/v1/predict",response_model=Prediction,dependencies=[Depends(authorize)])
    async def predict(file:Annotated[UploadFile,File(description="PNG/JPEG, max 10 MiB")],
                      explain:Annotated[bool,Form()]=False):
        data=await read_upload(file)
        return await run_in_threadpool(run_prediction,data,explain)

    @app.post("/v1/predict/batch",response_model=BatchResponse,dependencies=[Depends(authorize)])
    async def batch(files:Annotated[list[UploadFile],File(description="1 to 8 PNG/JPEG files")]):
        try:
            if not 1<=len(files)<=MAX_BATCH:
                raise HTTPException(422,f"Upload between 1 and {MAX_BATCH} images.")
            payloads=[]; total=0
            for file in files:
                data=await read_upload(file)
                total+=len(data)
                if total>MAX_BATCH_BYTES:
                    raise HTTPException(413,"Batch exceeds 40 MiB.")
                payloads.append(data)
            # Validate all inputs first. No partial result if a batch contains bad files.
            for i,data in enumerate(payloads,1):
                try: await run_in_threadpool(validate_image,data)
                except InvalidImage as exc:
                    raise HTTPException(422,f"Image {i}: {exc}") from exc
            outputs=[]
            for i,data in enumerate(payloads,1):
                result=await run_in_threadpool(run_prediction,data,False)
                outputs.append({"index":i,**result})
            return {"predictions":outputs,"notice":NOTICE}
        finally:
            for file in files:
                await file.close()
    return app

app=create_app()
