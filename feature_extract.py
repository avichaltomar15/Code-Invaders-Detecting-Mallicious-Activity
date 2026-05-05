import pandas as pd
import numpy as np

def extract_features_from_window(window_df):
    """
    Given a dataframe representing a time window, compute statistical features.
    Excludes the 'type' column if present.
    """
    # Ignore 'type' and force all other columns to numeric
    cols_to_convert = [c for c in window_df.columns if c != 'type']
    numeric_df = window_df[cols_to_convert].apply(pd.to_numeric, errors='coerce').fillna(0)
        
    features = {}
    for col in numeric_df.columns:
        features[f"{col}_mean"] = numeric_df[col].mean()
        features[f"{col}_var"] = numeric_df[col].var()
        features[f"{col}_min"] = numeric_df[col].min()
        features[f"{col}_max"] = numeric_df[col].max()
    
    return features

def extract_features_from_csv(csv_path, window_size=50, step_size=25):
    """
    Reads a CSV and extracts windowed features.
    """
    df = pd.read_csv(csv_path)
    
    # Identify label
    is_ransom = 0
    if 'type' in df.columns:
        if 'ransom' in str(df['type'].iloc[0]).lower() or 'ransom' in csv_path.lower():
            is_ransom = 1
    elif 'ransom' in csv_path.lower():
        is_ransom = 1
        
    features_list = []
    labels = []
    
    for start in range(0, len(df) - window_size + 1, step_size):
        window = df.iloc[start:start+window_size]
        feats = extract_features_from_window(window)
        features_list.append(feats)
        labels.append(is_ransom)
        
    return pd.DataFrame(features_list), labels

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        path = sys.argv[1]
        X, y = extract_features_from_csv(path)
        print(f"Extracted {len(X)} windows from {path}")
        print(X.head())
