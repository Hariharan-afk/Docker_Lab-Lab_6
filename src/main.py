"""
Wine Classification using SVC (Support Vector Classifier)
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import numpy as np
import pickle
import os


def main():
    print("=" * 60)
    print("Wine Classification using SVC")
    print("=" * 60)
    
    # Load the wine dataset
    print("\n[1] Loading wine dataset...")
    wine = load_wine()
    X, y = wine.data, wine.target
    
    print(f"Dataset shape: {X.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Feature names: {wine.feature_names}")
    print(f"Target names: {wine.target_names}")
    
    # Split the dataset into training and testing sets
    print("\n[2] Splitting dataset (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Scale the features (important for SVC)
    print("\n[3] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the SVC classifier
    print("\n[4] Training SVC classifier...")
    svc = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svc.fit(X_train_scaled, y_train)
    print("Training completed!")
    
    # Make predictions
    print("\n[5] Making predictions on test set...")
    y_pred = svc.predict(X_test_scaled)
    
    # Evaluate the model
    print("\n[6] Model Performance:")
    print("-" * 60)
    
    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # F1 Score (macro and weighted averages)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    f1_per_class = f1_score(y_test, y_pred, average=None)
    
    print(f"\nF1 Score (Macro): {f1_macro:.4f}")
    print(f"F1 Score (Weighted): {f1_weighted:.4f}")
    print(f"F1 Score per class:")
    for i, class_name in enumerate(wine.target_names):
        print(f"  - {class_name}: {f1_per_class[i]:.4f}")
    
    # Detailed classification report
    print("\n[7] Detailed Classification Report:")
    print("-" * 60)
    print(classification_report(y_test, y_pred, target_names=wine.target_names))
    
    # Confusion Matrix
    print("\n[8] Confusion Matrix:")
    print("-" * 60)
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print("\nRows: Actual classes")
    print("Columns: Predicted classes")
    
    print("\n" + "=" * 60)
    print("Classification Complete!")
    print("=" * 60)
    
    # Save the model and scaler
    print("\n[9] Saving model and scaler...")
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    
    with open(os.path.join(model_dir, "svc_model.pkl"), "wb") as f:
        pickle.dump(svc, f)
    
    with open(os.path.join(model_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    
    # Save wine dataset metadata
    metadata = {
        'feature_names': wine.feature_names,
        'target_names': wine.target_names.tolist(),
        'n_features': len(wine.feature_names),
        'n_classes': len(wine.target_names)
    }
    
    with open(os.path.join(model_dir, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)
    
    print(f"Model saved to {model_dir}/svc_model.pkl")
    print(f"Scaler saved to {model_dir}/scaler.pkl")
    print(f"Metadata saved to {model_dir}/metadata.pkl")
    print("\nModel is ready for inference!")


if __name__ == "__main__":
    main()