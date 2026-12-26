# LungVision AI — Inference bundle

Research demonstration only. Not a diagnostic tool.

Use a Python version compatible with the pinned TensorFlow release. In a clean environment: pip install -r requirements.txt; then python predict.py image.png. Input must be PNG/JPEG chest X-ray; image quality and modality are not clinically validated. The model uses embedded normalization; do not divide inputs by 255 again. The supplied predict.py applies validation-fitted temperature.

The test set is a duplicate-group-aware internal holdout, not external or verified patient-level validation. Review source licensing before publishing weights or commercial use. No raw dataset included.
