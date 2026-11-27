# Architecture

## Request flow

1. The React client accepts JPEG, PNG, or WebP images and displays a local preview.
2. The FastAPI endpoint enforces a size limit, decodes the image, normalizes it to RGB, and resizes it to 224 x 224.
3. The configured Keras model returns class scores. The API maps the top score to a predicted class and confidence.
4. Grad-CAM uses the last convolutional feature map when one can be identified. The API returns a heatmap overlay as a PNG data URL.
5. A cautious screening summary is shown alongside the result. The API does not prescribe treatment or make a clinical risk assessment.

## Repository responsibilities

- `backend/app/main.py`: API routes, request checks, and response serialization.
- `backend/app/inference.py`: preprocessing, model loading, prediction, and Grad-CAM.
- `backend/train.py`: sample image-folder training workflow.
- `backend/predict.py`: command-line prediction using the same inference functions.
- `frontend/src/App.jsx`: upload, preview, results, and print-to-PDF flow.
- `docs/`: intended use and operational constraints.

## Model contract

The model accepts a batch of 224 x 224 RGB images with float values in `[0, 255]`; its rescaling layer maps values to `[-1, 1]` for MobileNetV2. It returns one score per class. The training script saves class names in `models/labels.json`; set `BRAIN_LABELS_PATH` if the labels file is elsewhere. `BRAIN_MODEL_PATH` selects the `.keras` model file.

## Data handling

Uploaded data is processed in memory and is not intentionally persisted by this application. The frontend preview is local to the browser. Deployments should independently review access logs, reverse proxy buffering, telemetry, backups, retention, and applicable privacy requirements.
