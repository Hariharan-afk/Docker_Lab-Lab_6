# Wine Classification with SVC

A Docker-containerized machine learning project that classifies wine types using a Support Vector Classifier (SVC) trained on the scikit-learn wine dataset. The project includes automated model training and a Flask REST API for real-time predictions with confidence scores.

## Project Structure

```
docker_lab6/
├── src/
│   ├── main.py          # Model training script
│   └── api.py           # Flask REST API
├── Dockerfile           # Container build instructions
├── docker-compose.yaml  # Docker Compose configuration
├── requirements.txt     # Python dependencies
└── Readme.md           # This file
```


## What This Project Does

This project demonstrates a complete ML workflow with:
- **Automated Model Training**: Trains an SVC classifier on the wine dataset (178 samples, 3 wine classes, 13 chemical features)
- **Model Evaluation**: Provides detailed performance metrics including accuracy, F1 scores, and confusion matrix
- **REST API**: Exposes a Flask API for real-time wine classification predictions
- **Dockerized Deployment**: Everything runs in a containerized environment for easy setup and reproducibility

## Prerequisites

- **Docker** installed on your system ([Install Docker](https://docs.docker.com/get-docker/))
- (Optional) **Docker Compose** for simplified deployment

## Setup and Running

### Option 1: Quick Start with Docker Compose (Recommended)

This is the easiest way to get started:

```bash
# 1. Navigate to the project directory
cd docker_lab6

# 2. Build and start the service
docker-compose up --build
```

The application will:
1. Build the Docker image
2. Train the SVC model on the wine dataset
3. Start the Flask API server
4. Be accessible at `http://localhost:5000`

### Option 2: Manual Docker Build and Run

If you prefer more control:

```bash
# 1. Build the Docker image
docker build -t wine-classifier .

# 2. Run the container (trains model + starts API)
docker run -p 5000:5000 wine-classifier
```

## Exploring All Functionalities

Once the service is running, you can explore the following features:

### 1. Check API Health

Verify that the API and model are loaded:

```bash
curl http://localhost:5000/health
```

**Expected Response:**
```json
{
  "status": "healthy",
  "service": "Wine Classifier API",
  "model_loaded": true,
  "metadata": {
    "n_features": 13,
    "n_classes": 3,
    "target_names": ["class_0", "class_1", "class_2"]
  }
}
```

### 2. View API Documentation

Get information about all available endpoints:

```bash
curl http://localhost:5000/
```

This returns comprehensive API documentation with endpoint descriptions and examples.

### 3. Get Sample Data

Retrieve sample wine instances to test predictions:

```bash
# Get 3 random samples
curl "http://localhost:5000/sample?n=3&random=true"

# Get the first 5 samples
curl "http://localhost:5000/sample?n=5"
```

**What you'll see:** Sample wine features with their actual classifications

### 4. Make Predictions

#### Single Prediction

Use the sample data or provide your own wine features:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [13.0, 2.0, 2.5, 20.0, 100.0, 2.8, 3.0, 0.3, 2.0, 5.5, 1.0, 3.0, 1000.0]
  }'
```

**Expected Response:**
```json
{
  "n_predictions": 1,
  "predictions": [{
    "predicted_class": "class_0",
    "predicted_class_id": 0,
    "confidence": 0.89,
    "class_probabilities": {
      "class_0": 0.89,
      "class_1": 0.08,
      "class_2": 0.03
    }
  }]
}
```

#### Batch Prediction

Classify multiple wine samples at once:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [
      [13.0, 2.0, 2.5, 20.0, 100.0, 2.8, 3.0, 0.3, 2.0, 5.5, 1.0, 3.0, 1000.0],
      [12.5, 1.8, 2.3, 18.0, 95.0, 2.5, 2.8, 0.25, 1.8, 5.0, 0.9, 2.8, 950.0]
    ]
  }'
```

### 5. Test with Python

Use Python to interact with the API programmatically:

```python
import requests

# Get a sample
response = requests.get("http://localhost:5000/sample?n=1&random=true")
sample = response.json()['samples'][0]

print(f"Actual class: {sample['actual_class']}")

# Make prediction
prediction = requests.post(
    "http://localhost:5000/predict",
    json={"features": sample['features']}
)

result = prediction.json()['predictions'][0]
print(f"Predicted class: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"All class probabilities: {result['class_probabilities']}")
```

### 6. View Model Training Results

The model training output is displayed when the container first starts. You'll see:
- Dataset information
- Train/test split details
- Model performance metrics:
  - Overall accuracy
  - F1 scores (macro, weighted, per-class)
  - Detailed classification report
  - Confusion matrix

To view the training output again:

```bash
# If using docker-compose
docker-compose logs wine-classifier

# If using docker run
docker logs <container_id>
```

## Understanding the Features

The model uses 13 chemical features to classify wines:

1. **alcohol** - Alcohol content
2. **malic_acid** - Malic acid content
3. **ash** - Ash content
4. **alcalinity_of_ash** - Alkalinity of ash
5. **magnesium** - Magnesium content
6. **total_phenols** - Total phenols
7. **flavanoids** - Flavanoid content
8. **nonflavanoid_phenols** - Non-flavanoid phenols
9. **proanthocyanins** - Proanthocyanin content
10. **color_intensity** - Color intensity
11. **hue** - Hue
12. **od280/od315_of_diluted_wines** - OD280/OD315 ratio
13. **proline** - Proline content

When making predictions, features must be provided in this exact order.


## Stopping the Service

```bash
# If using docker-compose
docker-compose down

# If using docker run
docker ps                    # Find container ID
docker stop <container_id>   # Stop the container
```

## Technical Stack

- **Language**: Python 3.11
- **ML Framework**: scikit-learn 1.3.2
- **API Framework**: Flask 3.0.0
- **Classifier**: Support Vector Classifier (SVC) with RBF kernel
- **Dataset**: sklearn wine dataset (178 samples, 3 classes, 13 features)
- **Container**: Docker
