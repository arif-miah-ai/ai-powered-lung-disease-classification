"""Real local TensorFlow test. Random/generated image checks wiring, not performance."""
import argparse
import io
import json
import sys
from pathlib import Path
from PIL import Image
from core.model import ModelService

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,help="Optional de-identified PNG/JPEG research image.")
    parser.add_argument("--gradcam",action="store_true")
    args=parser.parse_args()
    if args.image:
        data=args.image.read_bytes()
    else:
        im=Image.linear_gradient("L").resize((299,299))
        buf=io.BytesIO(); im.save(buf,format="PNG"); data=buf.getvalue()
        print("Synthetic gradient input: wiring test only; classification is meaningless.")
    service=ModelService()
    service.ensure_ready()
    result=service.predict(data,explain=args.gradcam)
    assert len(result["probabilities"])==4
    assert abs(sum(result["probabilities"].values())-1)<1e-6
    if args.gradcam:
        assert result.get("gradcam_png_base64"),"Grad-CAM not generated"
    print(json.dumps({k:v for k,v in result.items() if k!="gradcam_png_base64"},indent=2))
    print("PASS: real TensorFlow CPU inference"+(" and Grad-CAM" if args.gradcam else ""))

if __name__=="__main__": main()
