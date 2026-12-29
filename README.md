# PlateVision AI

Intelligent License Plate Detection and Recognition System

PlateVision AI is an end-to-end computer vision
prototype that detects vehicle license plates and
extracts registration text using a custom-trained
YOLO11 Nano model, EasyOCR, and OpenCV.

The application provides an interactive Streamlit
dashboard for image analysis, confidence assessment,
alternative OCR predictions, and result exports.

## Features

- Custom-trained YOLO11 Nano license plate detector
- Single and multiple license plate detection
- Automatic license plate cropping
- Optical character recognition using EasyOCR
- Six image preprocessing variants
- Fast, Balanced, and Thorough OCR modes
- Low-confidence OCR fallback
- Alternative OCR predictions
- Indian license plate format matching
- Detection and OCR confidence scores
- Annotated image visualization
- PNG, CSV, and JSON exports
- Interactive model performance dashboard
- CPU-compatible inference
- Streamlit Community Cloud deployment configuration

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Object Detection | YOLO11 Nano |
| Deep Learning | PyTorch |
| OCR | EasyOCR |
| Image Processing | OpenCV |
| Data Processing | NumPy, Pandas |
| User Interface | Streamlit |
| Model Training | Google Colab |
| Testing | Pytest |
| Deployment | Streamlit Community Cloud |

## System Workflow

1. Upload a vehicle image.
2. Validate and decode the uploaded image.
3. Detect license plates using YOLO11.
4. Extract detected license plate regions.
5. Apply image preprocessing.
6. Extract registration text using EasyOCR.
7. Compare OCR candidates.
8. Evaluate confidence and format patterns.
9. Display and export analysis results.

## Dataset

Car Plate Detection dataset by Andrew MVD.

Source:
https://www.kaggle.com/datasets/andrewmvd/car-plate-detection

The original dataset contained 433 images.

Exact duplicate images and conflicting annotations
were excluded before model training to reduce
data leakage and annotation ambiguity.

### Dataset Distribution

| Split | Images |
|---|---:|
| Training | 153 |
| Validation | 43 |
| Testing | 23 |
| Total | 219 |

## Model Performance

Detection metrics measured on the held-out
test dataset of 23 images.

| Metric | Score |
|---|---:|
| Precision | 83.52% |
| Recall | 75.00% |
| F1 Score | 79.03% |
| mAP50 | 79.57% |
| mAP50-95 | 41.63% |

## OCR Performance

Original Colab OCR pipeline results:

| Metric | Result |
|---|---:|
| Cropped plates | 29 |
| Plates with extracted text | 27 |
| Recognition coverage | 93.10% |
| Average OCR confidence | 52.87% |
| Exact match accuracy | Not evaluated |
| Character Error Rate | Not evaluated |

Recognition coverage measures whether text was
extracted, not whether the extracted text is correct.

The updated six-variant OCR pipeline requires
separate accuracy evaluation.

## Inference Benchmark

### Google Colab GPU

Average end-to-end processing time: 159.39 ms.

This benchmark used the original four-variant OCR pipeline.

### Local CPU Benchmark

Hardware:
- AMD Ryzen 3 7320U
- 8 GB RAM
- Windows
- CPU-only PyTorch

The updated OCR pipeline was benchmarked using one
sample image with three runs per processing mode.

| Mode | Average Time | Average OCR Confidence |
|---|---:|---:|
| Fast | 422.46 ms | 22.51% |
| Balanced | 1810.76 ms | 52.06% |
| Thorough | 2114.35 ms | 52.06% |

Balanced mode is the default processing mode.

These results are specific to the benchmark image
and hardware. OCR confidence does not represent
recognition accuracy.

GPU and CPU results are not directly comparable
because different OCR preprocessing configurations
were used.

## Testing

- Automated tests: 35 passed
- Dependency verification: Passed
- Image preprocessing tests
- License plate format validation tests
- Image decoding and encoding tests
- Pipeline logic tests

Automated software tests do not establish
AI prediction accuracy.

## Local Installation

Clone the repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the application dependencies (includes CPU-only PyTorch and Torchvision):

```bash
pip install -r requirements.txt
```

Ensure that the custom-trained model is available at:

```text
models/best.pt
```

EasyOCR pretrained English weights are downloaded automatically into
`models/easyocr` on first run if they are not already present.

Run the application:

```bash
python -m streamlit run app.py
```

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (including `models/best.pt`, `requirements.txt`, `packages.txt`, and `.streamlit/config.toml`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
3. Select the repository, branch `master`, main file path `app.py`, and **Python 3.13** in Advanced settings.
4. Deploy. Streamlit Community Cloud installs Linux system libraries from `packages.txt` and Python dependencies (with CPU-only PyTorch) from `requirements.txt`.
5. On first analysis after cold start, EasyOCR downloads its English weights into `models/easyocr`.

## Run Tests

```bash
python -m pytest tests -q
```

## Known Limitations

- Small training and testing dataset.
- OCR exact match accuracy has not been evaluated.
- Indian-specific recognition accuracy is unverified.
- Blurry or low-resolution images may fail.
- Confidence scores do not guarantee correctness.
- Indian format matching is heuristic.
- Special registration formats are not fully covered.
- Manual review is recommended for uncertain results.

## Intended Use

This application is an educational computer vision
prototype developed for portfolio demonstration.

It is not intended for automated traffic enforcement,
legal decisions, or government registration verification.

## Third-Party Licensing

This project uses third-party datasets, software,
and pretrained model weights.

Ultralytics YOLO is subject to applicable Ultralytics
licensing terms, including AGPL-3.0 or an appropriate
commercial license.

Dataset and pretrained weight redistribution rights
must be reviewed before public distribution.

## Developer

Praveen K