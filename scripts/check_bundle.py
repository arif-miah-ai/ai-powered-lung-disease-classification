"""Verify packaged artifacts without importing TensorFlow."""
import hashlib
import json
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    model=ROOT/"models/best_model.keras"
    expected=(ROOT/"models/model_sha256.txt").read_text().strip()
    with model.open("rb") as f:
        actual=hashlib.file_digest(f,"sha256").hexdigest()
    assert actual==expected,"Model checksum does not match."
    with zipfile.ZipFile(model) as z:
        assert z.testzip() is None
        config=json.loads(z.read("config.json"))
        assert config["config"]["name"]=="DenseNet121"
        assert {"metadata.json","config.json","model.weights.h5"}.issubset(z.namelist())
    meta=json.loads((ROOT/"models/metadata.json").read_text())
    labels=json.loads((ROOT/"models/class_labels.json").read_text())
    assert [labels[str(i)] for i in range(len(labels))]==meta["class_names"]
    metrics=json.loads((ROOT/"reports/test_metrics.json").read_text())
    assert metrics["model"]==meta["model"]
    assert sum(r["support"] for r in metrics["per_class"])==metrics["test_images"]
    print("PASS: original model SHA-256, native Keras archive, metadata, class mapping and metrics.")
    print("Model:",meta["model"],"| size:",round(model.stat().st_size/1024**2,2),"MiB")
    print("Recorded test accuracy:",f'{metrics["accuracy"]:.2%}')
    print("Note: static verification is not a TensorFlow inference test.")

if __name__=="__main__": main()
