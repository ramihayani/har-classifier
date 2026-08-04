# Human Activity Recognition API

Classifies human activity (walking, walking upstairs/downstairs, sitting, standing, laying) from smartphone accelerometer/gyroscope data, served through a FastAPI prediction endpoint.

Built as a hands-on companion to a [literature review on HAR using smart glasses](#background) — this project trains and serves a real classifier on the well-known [UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

## Results

| Model | Test Accuracy |
|---|---|
| Random Forest | 92.98% |
| **SVM (RBF kernel)** | **96.20%** |

The SVM model is trained on 561 pre-extracted time/frequency-domain features per 2.56s sensor window (7,352 training windows, 2,947 test windows, 30 subjects) and is saved as the default model served by the API.

## Project Structure

```
har-classifier/
├── src/
│   ├── data_loader.py   # loads and labels the UCI HAR feature set
│   └── train.py         # trains + compares models, saves the best one
├── api/
│   └── main.py           # FastAPI service exposing /predict
├── scripts/
│   └── download_data.py  # fetches the dataset
├── tests/
│   ├── test_data_loader.py
│   └── test_api.py
└── models/                # trained model artifacts (generated, gitignored)
```

## Running it

```bash
pip install -r requirements.txt

# 1. Download the dataset
python scripts/download_data.py

# 2. Train models and save the best one to models/
python -m src.train

# 3. Run the API
uvicorn api.main:app --reload
```

Then visit `http://localhost:8000/docs` for interactive API docs, or:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [<561 float values>]}'
```

Response:
```json
{
  "activity": "STANDING",
  "confidence": 0.9975,
  "probabilities": { "STANDING": 0.9975, "SITTING": 0.0018, "...": "..." }
}
```

## Testing

```bash
pytest tests/ -v
```

Covers data integrity (correct shapes, no missing values, valid labels) and API behavior (health check, input validation, prediction shape).

## Background

This project followed a literature review comparing HAR approaches using smart glasses (UCA-EHAR and Aria Everyday Activities datasets) — see `research/` for that paper and poster. Since those datasets require special access, this project builds and serves an actual trained classifier on the publicly available UCI HAR Dataset, applying the same core HAR pipeline (sensor windowing → feature extraction → classification) discussed in that research.
