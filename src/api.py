"""
Flask API for Wine Classification Inference
"""

from flask import Flask, request, jsonify
from sklearn.datasets import load_wine
import pickle
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)

# Global variables for model, scaler, and metadata
model = None
scaler = None
metadata = None
wine_data = None

def load_model_and_data():
    """Load the trained model, scaler, metadata, and wine dataset"""
    global model, scaler, metadata, wine_data
    
    model_dir = "models"
    
    # Load model
    with open(os.path.join(model_dir, "svc_model.pkl"), "rb") as f:
        model = pickle.load(f)
    
    # Load scaler
    with open(os.path.join(model_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    
    # Load metadata
    with open(os.path.join(model_dir, "metadata.pkl"), "rb") as f:
        metadata = pickle.load(f)
    
    # Load wine dataset for sample data
    wine = load_wine()
    wine_data = {
        'data': wine.data,
        'target': wine.target,
        'feature_names': wine.feature_names,
        'target_names': wine.target_names
    }
    
    print("✓ Model, scaler, and data loaded successfully!")


@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint to verify API and model status
    
    Returns:
        JSON with service status, model info, and timestamp
    """
    try:
        status = {
            'status': 'healthy',
            'service': 'Wine Classifier API',
            'timestamp': datetime.now().isoformat(),
            'model_loaded': model is not None,
            'scaler_loaded': scaler is not None,
            'metadata': {
                'n_features': metadata['n_features'] if metadata else None,
                'n_classes': metadata['n_classes'] if metadata else None,
                'target_names': metadata['target_names'] if metadata else None
            }
        }
        return jsonify(status), 200
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500


@app.route('/sample', methods=['GET'])
def get_sample_data():
    """
    Get sample data instances from the wine dataset
    
    Query Parameters:
        n (int): Number of samples to return (default: 5, max: 20)
        random (bool): Whether to randomly sample (default: false)
    
    Returns:
        JSON with sample instances and their features
    """
    try:
        # Get query parameters
        n_samples = min(int(request.args.get('n', 5)), 20)
        random_sample = request.args.get('random', 'false').lower() == 'true'
        
        if random_sample:
            # Random sampling
            indices = np.random.choice(len(wine_data['data']), size=n_samples, replace=False)
        else:
            # First n samples
            indices = np.arange(min(n_samples, len(wine_data['data'])))
        
        samples = []
        for idx in indices:
            sample = {
                'index': int(idx),
                'features': wine_data['data'][idx].tolist(),
                'feature_names': wine_data['feature_names'],
                'actual_class': wine_data['target_names'][wine_data['target'][idx]],
                'actual_class_id': int(wine_data['target'][idx])
            }
            samples.append(sample)
        
        response = {
            'n_samples': len(samples),
            'total_available': len(wine_data['data']),
            'samples': samples,
            'message': f"Retrieved {len(samples)} sample{'s' if len(samples) != 1 else ''}"
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'message': 'Failed to retrieve sample data'
        }), 400


@app.route('/predict', methods=['POST'])
def predict():
    """
    Make predictions on wine samples with confidence scores
    
    Request Body (JSON):
        {
            "features": [[float, float, ...], ...]  # List of feature vectors
        }
        OR
        {
            "features": [float, float, ...]  # Single feature vector
        }
    
    Returns:
        JSON with predictions, confidence scores, and class probabilities
    """
    try:
        # Get input data
        data = request.get_json()
        
        if 'features' not in data:
            return jsonify({
                'error': 'Missing "features" in request body',
                'expected_format': {
                    'features': 'list of feature values or list of lists'
                }
            }), 400
        
        features = np.array(data['features'])
        
        # Handle single sample vs batch
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        # Validate input shape
        expected_features = metadata['n_features']
        if features.shape[1] != expected_features:
            return jsonify({
                'error': f'Invalid number of features. Expected {expected_features}, got {features.shape[1]}',
                'feature_names': metadata['feature_names']
            }), 400
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make predictions
        predictions = model.predict(features_scaled)
        
        # Get decision function scores (confidence)
        decision_scores = model.decision_function(features_scaled)
        
        # Convert decision scores to confidence-like probabilities
        # Using softmax transformation
        exp_scores = np.exp(decision_scores)
        probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        
        # Prepare results
        results = []
        for i in range(len(features)):
            pred_class_id = int(predictions[i])
            pred_class_name = metadata['target_names'][pred_class_id]
            
            # Get confidence scores for all classes
            class_probabilities = {}
            for j, class_name in enumerate(metadata['target_names']):
                class_probabilities[class_name] = float(probabilities[i][j])
            
            result = {
                'predicted_class': pred_class_name,
                'predicted_class_id': pred_class_id,
                'confidence': float(probabilities[i][pred_class_id]),
                'class_probabilities': class_probabilities,
                'input_features': features[i].tolist()
            }
            results.append(result)
        
        response = {
            'n_predictions': len(results),
            'predictions': results,
            'model_info': {
                'type': 'SVC',
                'kernel': model.kernel,
                'classes': metadata['target_names']
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'message': 'Prediction failed'
        }), 400


@app.route('/', methods=['GET'])
def index():
    """
    API documentation endpoint
    """
    documentation = {
        'service': 'Wine Classifier API',
        'version': '1.0',
        'endpoints': {
            '/health': {
                'method': 'GET',
                'description': 'Check API and model health status'
            },
            '/sample': {
                'method': 'GET',
                'description': 'Get sample data instances',
                'parameters': {
                    'n': 'Number of samples (default: 5, max: 20)',
                    'random': 'Random sampling (true/false, default: false)'
                },
                'example': '/sample?n=3&random=true'
            },
            '/predict': {
                'method': 'POST',
                'description': 'Predict wine class with confidence scores',
                'body': {
                    'features': 'Array of feature values or array of arrays for batch prediction'
                },
                'example_body': {
                    'features': [13.0, 2.0, 2.5, 20.0, 100.0, 2.8, 3.0, 0.3, 2.0, 5.5, 1.0, 3.0, 1000.0]
                }
            }
        },
        'model_info': {
            'n_features': metadata['n_features'] if metadata else None,
            'feature_names': metadata['feature_names'] if metadata else None,
            'classes': metadata['target_names'] if metadata else None
        }
    }
    return jsonify(documentation), 200


if __name__ == '__main__':
    print("=" * 60)
    print("Starting Wine Classifier API...")
    print("=" * 60)
    
    # Load model and data
    load_model_and_data()
    
    print("\nAPI Endpoints:")
    print("  - GET  /          : API documentation")
    print("  - GET  /health    : Health check")
    print("  - GET  /sample    : Get sample data")
    print("  - POST /predict   : Make predictions")
    print("\n" + "=" * 60)
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=False)