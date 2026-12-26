# Model card — LungVision AI v1.0.0

**Developer:** Arif Miah  
**Purpose:** research demonstration and AI engineering portfolio; no clinical diagnosis, treatment, screening, triage, or patient decision-making.  
**Dataset:** [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database), 21,165 reported raw X-rays; four dataset labels. Training used duplicate-group splitting, class-weighted loss, augmentation and validation macro F1 selection. Reliable patient IDs and external clinical validation are unavailable.

## Selected model

DenseNet121 fine-tuned; 7,169,220 total parameters; 224 × 224 × 3 RGB float32 input, range 0–255; normalization included in model; 4 raw softmax probabilities. Temperature 1.0308410717686596 applied at inference. Model checksum is in models/model_sha256.txt.

## Recorded metrics

Internal held-out set 2,813 images. Accuracy 89.94%, macro F1 90.70%, balanced accuracy 91.67%, macro OvR ROC-AUC 98.53%, macro average precision 97.09%. These are recorded from the supplied Colab bundle, not rerun here.

Class | Precision | Sensitivity | F1 | Support
---|---:|---:|---:|---:
COVID-19 | 88.70% | 88.70% | 88.70% | 460
Lung Opacity | 85.71% | 90.07% | 87.84% | 846
Normal | 93.06% | 88.95% | 90.96% | 1312
Viral Pneumonia | 91.90% | 98.97% | 95.31% | 195

At a demo confidence threshold of 0.65, coverage was 89.23% and accepted-only accuracy 94.10%; not overall accuracy. Temperature scaling slightly worsened test ECE (0.00970 to 0.01385). Do not tune using the test set. Grad-CAM is a visualization of model influence, not a medical finding or lesion localization.

## Risks and limitations

- Source-specific artifacts, population differences, labels, duplicates and lack of verified patient-level independence can inflate internal metrics.
- No external validation, out-of-distribution detector, or validated X-ray modality detector. JPEG/PNG validation is a file check, not modality validation.
- A high-confidence or "Normal" prediction does not establish health, correctness or safety.
- Dataset and upstream source licensing must be reviewed before distributing data, model weights or commercial use. No raw medical images are included.
- Upload only de-identified research images with permission. No patient data should be sent to a public demo.
