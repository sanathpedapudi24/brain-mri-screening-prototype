# Dataset guide

## Dataset used for the local run

- **Source:** [Brain Tumor MRI Dataset (Masoud Nickparvar) on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **License:** Attribution 4.0 International (CC BY 4.0), as reported by Kaggle's public dataset metadata. Credit the dataset owner and source when sharing derived results.
- **Classes:** glioma, meningioma, pituitary, and no tumor.
- **Splits:** The archive supplies `Training/` and `Testing/` directories. The trainer holds out 20% of `Training/` for validation and reserves `Testing/` for final dataset evaluation.
- **Local location:** `data/brain-tumor-mri/` (downloaded data is excluded from version control).

This is a collection of 2D images, not complete MRI studies. The dataset does not include the patient identifiers needed to confirm that its supplied training and testing partitions are patient-independent. The resulting scores are only a reproducible dataset experiment, not evidence of clinical accuracy or generalization.

## Expected layout

Training images should be arranged in class-named folders:

```text
data/brain_mri/
├── no_tumor/
└── tumor/
```

Supported inputs are JPEG, PNG, and WebP. The trainer uses directory names as labels and performs an image-level training/validation split. This is a starter workflow, not a substitute for a carefully designed clinical evaluation.

## Evaluation safeguards

- Split data by patient before training when patient identity or multiple slices are available; never allow a patient's scans to occur in both training and validation sets.
- Keep an independent test cohort untouched until final evaluation.
- Record data source, inclusion criteria, scanner/site characteristics, class balance, exclusions, and preprocessing.
- Report per-class sensitivity and specificity, confusion matrix, calibration, confidence intervals, and subgroup results where supported.
- Check for duplicate images and dataset artifacts that can reveal labels.
- Obtain appropriate rights and approvals before using any dataset; do not add identifiable scans to this repository.

No dataset is included. The project cannot establish performance until a suitable dataset and evaluation protocol are supplied.
