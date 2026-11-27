# Model card

## Model details

- **Status:** A local research model is trained and saved as `models/brain_mri.keras`. Its held-out dataset accuracy is 83.56% (1,337/1,600) in the supplied Kaggle split; detailed metrics are in `artifacts/mobilenet/evaluation.json`.
- **Training data:** Public Kaggle Brain Tumor MRI Dataset, four image classes; source/license and split limitations are recorded in `docs/DATASET.md`.
- **Architecture:** ImageNet-initialized MobileNetV2 with a task-specific classification head, defined in `backend/train.py`.
- **Input:** RGB image resized to 224 x 224; values enter the model in `[0, 255]` and are rescaled internally to `[-1, 1]`.
- **Output:** Dataset folder labels with class probabilities.
- **Abstention:** Scores below 60% return `uncertain` without a class label or heatmap. On the supplied test split, this cutoff retained 93.2% of images and accuracy among retained predictions was 86.5%; the cutoff is a development safeguard, not a clinically validated decision threshold.
- **Input appearance filter:** A simple image-shape, border, and brightness heuristic rejects some obvious document-like uploads. It has not been validated as a brain anatomy or MRI modality detector and cannot guarantee that accepted images are brain MRI scans.
- **Explainability:** Grad-CAM visualization where the loaded model exposes a convolutional layer.

## Intended use

Educational and software-development demonstration on appropriately licensed, de-identified data. It is not validated for diagnosis, screening decisions, patient care, or treatment selection.

## Evaluation

The training command reports validation accuracy and writes a confusion matrix and learning curves. In the held-out Kaggle split, per-class recall was 67.50% for glioma, 68.75% for meningioma, 99.50% for no tumor, and 98.50% for pituitary. These results apply only to this image dataset and are not independently verified. Its patient separation is undocumented. No clinical accuracy claim is made.

The initial custom CNN baseline scored 57.19% on the same supplied test split and is not used by the app. Its comparison artifacts are retained under `artifacts/custom_cnn_baseline/`.

## Limitations

Performance may vary with scanner, sequence, acquisition protocol, population, image quality, and labeling practice. A 2D image classifier cannot interpret a complete MRI study or replace radiological review. A Grad-CAM overlay is a coarse model attribution visualization, not a lesion segmentation or proof of reasoning.
