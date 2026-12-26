"""Temperature scaling and output postprocessing. Pure NumPy for testability."""
import numpy as np

def calibrate(raw, temperature: float):
    p=np.asarray(raw,dtype=np.float64)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1,atol=1e-3):
        raise ValueError("Invalid model probability vector.")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid temperature.")
    z=np.log(np.clip(p,1e-12,1))/temperature
    e=np.exp(z-z.max())
    return e/e.sum()

def build_prediction(raw, meta):
    p=calibrate(raw,float(meta["temperature"]))
    labels=meta["class_names"]
    if len(labels)!=len(p):
        raise ValueError("Unexpected number of model classes.")
    index=int(p.argmax())
    return {"predicted_dataset_label":labels[index],
            "confidence":float(p[index]),
            "probabilities":dict(zip(labels,map(float,p))),
            "review_required":bool(p[index] < meta["demo_review_threshold"]),
            "review_threshold":float(meta["demo_review_threshold"]),
            "model_version":meta["version"]}
