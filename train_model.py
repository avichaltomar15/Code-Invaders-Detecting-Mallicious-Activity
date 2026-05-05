import os
import glob
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, KFold
from feature_extract import extract_features_from_csv

def build_dataset(data_dir, window_size=50, step_size=25):
    """
    Builds a dataset from all CSVs in the specified directory.
    """
    all_features = []
    all_labels = []
    
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    print(f"Found {len(csv_files)} CSV files in {data_dir}")
    
    for f in csv_files:
        print(f"Processing {f}...")
        try:
            X_df, y = extract_features_from_csv(f, window_size, step_size)
            if not X_df.empty:
                all_features.append(X_df)
                all_labels.extend(y)
        except Exception as e:
            print(f"Error processing {f}: {e}")
            
    if not all_features:
        return pd.DataFrame(), np.array([])
        
    X_full = pd.concat(all_features, ignore_index=True)
    y_full = np.array(all_labels)
    
    return X_full, y_full

if __name__ == "__main__":
    train_dir = "data/train"
    if not os.path.exists(train_dir):
        print(f"Error: Directory {train_dir} not found.")
        exit(1)
        
    print("Building dataset...")
    X, y = build_dataset(train_dir)
    
    if X.empty:
        print("No data extracted. Exiting.")
        exit(1)
        
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution: 0 (Benign) = {np.sum(y==0)}, 1 (Ransomware) = {np.sum(y==1)}")
    
    # Fill missing values if any
    X = X.fillna(0)
    
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    
    print("Evaluating with 5-fold Cross-Validation...")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(rf_clf, X, y, cv=cv, scoring='accuracy')
    print(f"CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    print("Training final model on all data...")
    rf_clf.fit(X, y)
    
    model_path = "rf_classifier_v1.pkl"
    joblib.dump(rf_clf, model_path)
    print(f"Model saved to {model_path}")
