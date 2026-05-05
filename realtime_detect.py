import time
import sys
import os
import joblib
import pandas as pd
from feature_extract import extract_features_from_window

def simulate_realtime_detection(csv_path, model_path="rf_classifier_v1.pkl", window_size=50):
    if not os.path.exists(model_path):
        print(f"Error: Model {model_path} not found. Run train_model.py first.")
        return
        
    if not os.path.exists(csv_path):
        print(f"Error: Data file {csv_path} not found.")
        return
        
    print(f"Loading model {model_path}...")
    rf_clf = joblib.load(model_path)
    expected_features = rf_clf.feature_names_in_
    
    print(f"Starting real-time simulation using {csv_path}...")
    print("=" * 60)
    
    # Read the full dataset to simulate streaming
    df = pd.read_csv(csv_path)
    
    # Use adaptive sampling: process every 'N' steps
    step_size = window_size  # Non-overlapping windows for real-time
    
    for start in range(0, len(df) - window_size + 1, step_size):
        window = df.iloc[start:start+window_size]
        
        # Simulate processing time
        time.sleep(0.5) 
        
        # Extract features
        features = extract_features_from_window(window)
        X_df = pd.DataFrame([features])
        
        # Ensure exact columns
        for col in expected_features:
            if col not in X_df.columns:
                X_df[col] = 0
        X_df = X_df[expected_features].fillna(0)
        
        # Predict
        prediction = rf_clf.predict(X_df)[0]
        prob = rf_clf.predict_proba(X_df)[0]
        
        timestamp = f"Window {start}-{start+window_size}"
        
        if prediction == 1:
            print(f"[!] ALERT: RANSOMWARE ACTIVITY DETECTED at {timestamp}")
            print(f"    Confidence: {prob[1]*100:.1f}%")
            print(f"    Adaptive Sampling: Triggering deeper analysis/isolation...")
            # In a real scenario, this would trigger actual system defenses
        else:
            print(f"[*] {timestamp}: Normal behavior observed. (Confidence: {prob[0]*100:.1f}%)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python realtime_detect.py <path_to_csv>")
        sys.exit(1)
        
    csv_file = sys.argv[1]
    simulate_realtime_detection(csv_file)
