# Brain MRI Screening Prototype

A local research prototype for binary brain MRI image classification, Grad-CAM visualization, and a screening-oriented results page. It is not a medical device and must not be used to diagnose, triage, or select treatment. A qualified clinician must interpret imaging and decide next steps.

## Status

A MobileNetV2 model is trained locally from the four-class Kaggle dataset. Its measured accuracy on the dataset's supplied test split is 83.56% (1,337/1,600); this is a development result only, not a clinical performance claim. Dataset files and model weights are kept locally and are not committed to this repository. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for class-level evaluation and limits.

## Requirements

- Python 3.10 or newer
- Node.js 20 or newer
- A labeled image dataset for training (not included)

## Dataset layout

The included setup uses the public four-class [Brain Tumor MRI Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Download and extract it under `data/brain-tumor-mri/`. Its archive contains `Training/` and `Testing/` directories with class-named subfolders. See [docs/DATASET.md](docs/DATASET.md) for attribution, license, and evaluation limits.

For another dataset, the trainer also accepts class-named folders such as:

```text
data/brain_mri/
├── no_tumor/
└── tumor/
```

The class directory names determine the model's output labels. Keep patient-level splits separate before training if multiple images can come from one patient; the built-in image-level split does not prevent patient leakage. See [docs/DATASET.md](docs/DATASET.md).

## Train a model

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python backend/train.py --data-dir data/brain-tumor-mri/Training --test-dir data/brain-tumor-mri/Testing --output models/brain_mri.keras
```

The script reserves part of the supplied training split for validation and evaluates once on the supplied test split. It writes metrics and plots under `artifacts/`. Treat these as development measurements only; the dataset does not provide patient identifiers to verify separation or enable patient-level grouping.

## Run the backend

Set `BRAIN_MODEL_PATH` to the trained `.keras` file, then:

```powershell
$env:BRAIN_MODEL_PATH = "models/brain_mri.keras"
uvicorn backend.app.main:app --reload
```

For a model saved outside `models/brain_mri.keras`, also set `BRAIN_LABELS_PATH` to the matching `labels.json` written alongside the model. The API requires this mapping so class indices are never guessed.

Health check: `http://127.0.0.1:8000/api/health`. API details are in [docs/API.md](docs/API.md).

## Run the frontend

```powershell
cd frontend
npm install
npm run dev
```

Vite proxies `/api` requests to the local backend. The frontend is a development interface; do not expose it to the public internet or upload identifiable health information.

The first screen is a project landing page. **Start a scan** opens the upload workspace, where one image can be analyzed, replaced, or cleared. The print action uses a single structured report layout for both classified and uncertain results. Obvious document-like images are rejected before inference; this visual heuristic is not a validated brain MRI detector. Model scores below 60% return **uncertain** with no class label. Scores above that cutoff can still be wrong and are not calibrated probabilities.

## Clone and launch on Windows

Install Git, Python 3.12, and Node.js 20 or newer. Clone the repository, then double-click `run.bat` (or run it from Command Prompt). It creates a local Python environment, installs Python and frontend dependencies, starts the API and Vite development server, and opens the app at `http://127.0.0.1:5173`. The first launch downloads TensorFlow and other packages and may take several minutes. Keep both service windows open while using the app.

```powershell
git clone https://github.com/sanathpedapudi24/brain-mri-screening-prototype.git
cd brain-mri-screening-prototype
.\run.bat
```

The model weights are included to make a fresh clone usable without downloading or training the dataset. Dataset images, training artifacts, local virtual environments, and uploaded scans are not included.

## Project map

- `backend/app/` — API, image preprocessing, model inference, Grad-CAM, and conservative result wording.
- `backend/train.py` — example CNN training pipeline.
- `backend/predict.py` — command-line inference entry point.
- `frontend/` — React upload and results UI.
- `docs/` — architecture, dataset, model, API, and safety documentation.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md), and [docs/SAFETY.md](docs/SAFETY.md) before using or extending the prototype.

## Checks

Install development dependencies with `pip install -r requirements-dev.txt`, then run `python -m pytest`. Build the frontend with `cd frontend` and `npm run build`.
