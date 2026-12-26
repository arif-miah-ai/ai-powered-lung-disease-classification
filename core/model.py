"""CPU inference: original native Keras model; no input persistence or fake predictions."""
import os
import logging
import hashlib
import base64
import io
import threading
import time
import numpy as np
from PIL import Image
from .config import MODEL_PATH, MODEL_DIR, NOTICE, read_metadata
from .images import validate_image, InvalidImage
from .probabilities import build_prediction

class ModelUnavailable(RuntimeError):
    pass

class ModelService:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path=model_path
        self.meta=read_metadata()
        self._model=None
        self._tf=None
        self._grad_model=None
        self._lock=threading.RLock()

    @property
    def loaded(self):
        return self._model is not None

    def ensure_ready(self):
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            try:
                if self.model_path == MODEL_PATH:
                    expected=(MODEL_DIR/"model_sha256.txt").read_text().strip()
                    with self.model_path.open("rb") as handle:
                        actual=hashlib.file_digest(handle,"sha256").hexdigest()
                    if actual != expected:
                        raise ValueError("Model checksum mismatch.")
                # TensorFlow is optional for API unit tests and never imported by the dashboard.
                os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
                os.environ.setdefault("TF_NUM_INTRAOP_THREADS","2")
                os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
                import tensorflow as tf
                model=tf.keras.models.load_model(self.model_path,compile=False,safe_mode=True)
                if tuple(model.input_shape[1:]) != tuple(self.meta["input_shape"]):
                    raise ValueError("Model input mismatch.")
                if model.output_shape[-1] != len(self.meta["class_names"]):
                    raise ValueError("Model output mismatch.")
                self._tf=tf
                self._model=model
            except Exception as exc:
                raise ModelUnavailable("Model could not be loaded. Check TensorFlow, model checksum and server logs.") from exc

    def _decode(self,data):
        tf=self._tf
        # Use the identical preprocessing contract as the exported Colab model.
        try:
            x=tf.io.decode_image(data,channels=3,expand_animations=False)
            x.set_shape([None,None,3])
            return tf.image.resize(tf.cast(x,tf.float32),self.meta["input_shape"][:2],method="bilinear",antialias=True)
        except (tf.errors.InvalidArgumentError,ValueError) as exc:
            raise InvalidImage("Image cannot be decoded for inference.") from exc

    def _gradcam(self,x,index):
        tf=self._tf
        if self._grad_model is None:
            self._grad_model=tf.keras.Model(self._model.inputs,
                [self._model.get_layer("feature_map").output,self._model.output])
        with tf.GradientTape() as tape:
            feats,prob=self._grad_model(x[None,...],training=False)
            score=prob[0,index]
        grad=tape.gradient(score,feats)
        if grad is None:
            raise RuntimeError("Grad-CAM gradients unavailable.")
        weights=tf.reduce_mean(tf.cast(grad[0],tf.float32),axis=(0,1))
        cam=tf.nn.relu(tf.reduce_sum(tf.cast(feats[0],tf.float32)*weights,axis=-1))
        cam=cam/tf.maximum(tf.reduce_max(cam),1e-8)
        cam=tf.image.resize(cam[...,None],self.meta["input_shape"][:2])[...,0].numpy()
        cam=np.clip(cam,0,1)
        if not np.isfinite(cam).all():
            raise RuntimeError("Nonfinite Grad-CAM output.")
        # Dark blue to cyan to yellow to red; blend proportionally to activation.
        stops=np.array([[15,35,105],[0,170,210],[255,205,40],[232,60,34]],dtype=np.float32)
        t=np.linspace(0,1,len(stops))
        rgb=np.stack([np.interp(cam,t,stops[:,i]) for i in range(3)],axis=-1)
        base=np.clip(x.numpy(),0,255)
        alpha=(.65*cam)[...,None]
        overlay=np.clip(base*(1-alpha)+rgb*alpha,0,255).astype(np.uint8)
        buf=io.BytesIO()
        Image.fromarray(overlay).save(buf,format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def predict(self,data:bytes, explain:bool=False):
        info=validate_image(data)
        self.ensure_ready()
        start=time.perf_counter()
        with self._lock:
            x=self._decode(data)
            raw=self._model(x[None,...],training=False).numpy()[0]
            result=build_prediction(raw,self.meta)
            result.update(image=info, notice=NOTICE, gradcam_png_base64=None,
                          explanation_status="not_requested")
            if explain:
                try:
                    index=self.meta["class_names"].index(result["predicted_dataset_label"])
                    result["gradcam_png_base64"]=self._gradcam(x,index)
                    result["explanation_status"]="available"
                except Exception as exc:
                    logging.getLogger("lungvision").warning("Grad-CAM failed: %s",type(exc).__name__)
                    # Return the valid classification but clearly indicate explanation failure.
                    result["explanation_status"]="unavailable"
        result["latency_ms"]=round((time.perf_counter()-start)*1000,1)
        return result
