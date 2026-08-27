import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"


def _load_dataset(filename):
    filepath = DATASET_DIR / filename
    if not filepath.exists():
        print(f"File not found: {filepath}. Please run download_datasets.py first.")
        return None

    df = pd.read_csv(filepath)
    print(f"Successfully loaded {filepath} with {df.shape[0]} rows and {df.shape[1]} columns.")

    missing_values = df.isnull().sum().sum()
    if missing_values > 0:
        print(f"Found {missing_values} missing values. Dropping rows...")
        df = df.dropna()
    else:
        print("No missing values found.")
    return df


def _split_features_target(df, target_column):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def preprocess_diabetes_data():
    print("--- Preprocessing Diabetes Dataset ---")
    df = _load_dataset("diabetes.csv")
    if df is None:
        return None, None, None, None
    return _split_features_target(df, "Outcome")


def preprocess_heart_data():
    print("--- Preprocessing Heart Disease Dataset ---")
    df = _load_dataset("heart.csv")
    if df is None:
        return None, None, None, None
    return _split_features_target(df, "target")


def preprocess_parkinsons_data():
    print("--- Preprocessing Parkinson's Disease Dataset ---")
    df = _load_dataset("parkinsons.csv")
    if df is None:
        return None, None, None, None

    if "name" in df.columns:
        print("Dropping unnecessary 'name' column (patient identifier).")
        df = df.drop(columns=["name"])

    return _split_features_target(df, "status")


if __name__ == "__main__":
    print("=========================================")
    print("Running Dataset Preprocessing Subroutines")
    print("=========================================\n")

    preprocess_diabetes_data()
    preprocess_heart_data()
    preprocess_parkinsons_data()
    print("\nAll datasets preprocessed successfully!")
