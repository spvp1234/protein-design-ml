import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def train_and_predict_phenotype(features_list: list, labels: list):
    """
    features_list: list of feature dictionaries from extract_trajectory_features
    labels: list of integers (0 = Benign/Stable, 1 = Aggressive/Unstable Driver)
    """
    if len(features_list) < 3:
        print("Not enough samples to train ML model effectively. Need at least 3+ variants.")
        return None
        
    df = pd.DataFrame(features_list)
    df['target'] = labels
    
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print("--- Machine Learning Phenotype Classifier Trained ---")
    return model

def log_features_to_dataset(variant_id: str, features: dict, label: int, master_csv: str = "outputs/master_dataset.csv"):
    row_data = {"variant_id": variant_id, **features, "label": label}
    
    if os.path.exists(master_csv):
        df = pd.read_csv(master_csv)
        # Avoid duplicate entries for the same variant
        df = df[df["variant_id"] != variant_id]
        df = pd.concat([df, pd.DataFrame([row_data])], ignore_index=True)
    else:
        df = pd.DataFrame([row_data])
        
    df.to_csv(master_csv, index=False)
    print(f"Logged features for {variant_id} to {master_csv}")