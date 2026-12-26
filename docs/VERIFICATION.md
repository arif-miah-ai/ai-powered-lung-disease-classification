# Package verification

During construction, the original model, class mapping, metadata and five recorded evaluation/configuration files were matched byte-for-byte with the supplied model bundle. Native Keras archive CRC and SHA-256 integrity checks passed. Python files compiled successfully. 29 deterministic core and API contract tests passed, including authentication before multipart parsing, image validation, size limits, batch validation, and probability postprocessing.

**Not verified in this environment:** actual TensorFlow model inference and Grad-CAM execution, Streamlit rendering/interaction, dependency installation on Windows, Docker/cloud deployment. The API tests use an injected mock model explicitly and do not measure inference accuracy. Run the real smoke test and dashboard using the Windows guide before publishing.

No dataset images or fake prediction outputs are bundled. The notebook and recorded evaluation figures are preserved for reproducibility, subject to the limitations and license review in the model card.
