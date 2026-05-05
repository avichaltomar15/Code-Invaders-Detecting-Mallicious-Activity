import os
import glob
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix
from train_model import build_dataset

if __name__ == "__main__":
    test_dir = "data/test"
    model_path = "rf_classifier_v1.pkl"
    
    if not os.path.exists(test_dir):
        print(f"Error: Directory {test_dir} not found.")
        exit(1)
        
    if not os.path.exists(model_path):
        print(f"Error: Model {model_path} not found. Run train_model.py first.")
        exit(1)
        
    print(f"Loading model from {model_path}...")
    rf_clf = joblib.load(model_path)
    
    print(f"Building dataset from {test_dir}...")
    X_test, y_test = build_dataset(test_dir)
    
    if X_test.empty:
        print("No test data extracted. Exiting.")
        exit(1)
        
    X_test = X_test.fillna(0)
    
    # Ensure test features match training features
    # (In a real scenario, we'd save and use the exact feature columns list)
    expected_features = rf_clf.feature_names_in_
    # Add missing columns with 0
    for col in expected_features:
        if col not in X_test.columns:
            X_test[col] = 0
    # Keep only the expected columns in the right order
    X_test = X_test[expected_features]
    
    print("Evaluating model...")
    y_pred = rf_clf.predict(X_test)
    
    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))
    
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Ransomware"]))
    
    print("\n=== Top 10 Feature Importances ===")
    importances = rf_clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    for i in range(min(10, len(expected_features))):
        print(f"{i+1}. {expected_features[indices[i]]}: {importances[indices[i]]:.4f}")
