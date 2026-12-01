# AI-Powered Waste Identification and Classification

A final-year project proof of concept for classifying images into **plastic, metal, glass, and organic** waste. It combines a Flask API, OpenCV image decoding/preprocessing, a trainable TensorFlow/Keras CNN, and a responsive browser interface with upload and webcam capture.

## Current behavior

The app starts without a model. It uses `models/waste_classifier.keras` when present, or a TensorFlow Lite model at `models/waste_classifier.tflite` with a matching `models/labels.json`. If neither model is available, predictions use a simple visual heuristic marked **Demo heuristic**. The heuristic is not a trained AI model and is not suitable for real waste sorting decisions.

The TensorFlow Lite model currently available in the local development folder came from a separate downloaded project archive. Its original training images are not included here, so its reported accuracy cannot be independently reproduced. The model and labels are ignored by Git and are not included in this repository.

Images are processed in memory and are not saved by the server. Uploads are limited to 10 MB.

## Run on Windows

Python 3.11-3.13 is recommended with a current TensorFlow release.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. Allow camera access to capture a frame. Camera access requires `localhost` or HTTPS; image upload works without camera permissions.

## Dataset layout

Collect and label images yourself or use a dataset whose license permits your intended use. Keep the classes balanced and split by source/scene (not near-duplicate frames) to avoid inflated validation results.

```text
data/
  train/
    plastic/
    metal/
    glass/
    organic/
  validation/
    plastic/
    metal/
    glass/
    organic/
```

Supported image formats are those readable by TensorFlow/Keras. Aim for varied lighting, backgrounds, object sizes, and examples of each class. Do not put the same image or near-identical burst frames in both splits.

## Train the CNN

```powershell
python train.py --data data --epochs 25 --batch-size 32
```

The script saves the best validation checkpoint and final model to `models/waste_classifier.keras`. Restart Flask after training; the model is loaded lazily when the app starts serving health or prediction requests. Keras model files take precedence over TensorFlow Lite files. To use a model elsewhere, set `WASTE_MODEL_PATH` before starting Flask:

```powershell
$env:WASTE_MODEL_PATH = "C:\path\to\waste_classifier.keras"
python app.py
```

Check `/api/health` to see whether the server is using `trained-model` or `demo-heuristic` mode.

## API

`GET /api/health` reports model readiness and supported classes.

`POST /api/predict` accepts `multipart/form-data` with an `image` file field and returns the predicted class, confidence values, inference mode, and image dimensions. Example:

```powershell
curl.exe -F "image=@sample.jpg" http://127.0.0.1:5000/api/predict
```

## Project structure

```text
app.py                   Flask routes and API
waste_classifier.py      OpenCV preprocessing and Keras inference
train.py                 CNN training entry point
templates/index.html      Upload, camera, and results interface
static/css/app.css       Responsive visual system
static/js/app.js         Camera and API interactions
data/                    Local dataset (ignored by Git)
models/                  Trained model output (ignored by Git)
```

## Limitations

- A trained model and a properly curated dataset are required for meaningful ML results.
- Performance depends on dataset size, labeling quality, class balance, and the difference between training and real-world images.
- The current four labels do not cover every recyclable or hazardous material and should not be treated as disposal guidance.
- Webcam predictions are made when a frame is captured; this proof of concept does not continuously classify video frames.
