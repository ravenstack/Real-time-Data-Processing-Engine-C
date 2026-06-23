#!/usr/bin/env python3
"""
Preprocess Kaggle Credit Card Fraud dataset.
- Load data
- Handle missing values
- Scale features
- Handle class imbalance (SMOTE)
- Split train/test
- Save processed data
"""

import sys
import pickle
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from tqdm import tqdm

def load_data(csv_path):
    """Load raw CSV data."""
    print(f"📂 Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"   Class distribution:\n{df['Class'].value_counts()}")
    return df

def analyze_data(df):
    """Print data analysis."""
    print("\n📊 Data Analysis:")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    print(f"   Data types:\n{df.dtypes}")
    print(f"   Amount stats:\n{df['Amount'].describe()}")
    print(f"   Time stats:\n{df['Time'].describe()}")

def preprocess(df, scaler_type='standard'):
    """Preprocess data."""
    print(f"\n🔧 Preprocessing (scaler: {scaler_type})...")

    X = df.drop('Class', axis=1)
    y = df['Class']

    # Choose scaler
    if scaler_type == 'robust':
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    # Fit scaler on full dataset, then apply
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    print(f"   ✅ Features scaled")
    print(f"   Scaler: {scaler.__class__.__name__}")

    return X_scaled, y, scaler, X.columns

def split_data(X, y, test_size=0.3, random_state=42):
    """Split into train/test."""
    print(f"\n✂️  Splitting data (test_size={test_size})...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Maintain class distribution
    )

    print(f"   Train: {X_train.shape} (fraud: {(y_train == 1).sum()})")
    print(f"   Test:  {X_test.shape} (fraud: {(y_test == 1).sum()})")

    return X_train, X_test, y_train, y_test

def handle_imbalance(X_train, y_train, random_state=42):
    """Apply SMOTE to handle class imbalance."""
    print(f"\n⚖️  Handling class imbalance with SMOTE...")
    print(f"   Before: {(y_train == 1).sum()} frauds, {(y_train == 0).sum()} normal")

    smote = SMOTE(random_state=random_state, n_jobs=-1)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    print(f"   After:  {(y_train_balanced == 1).sum()} frauds, {(y_train_balanced == 0).sum()} normal")
    print(f"   New shape: {X_train_balanced.shape}")

    return X_train_balanced, y_train_balanced

def save_data(X_train, X_test, y_train, y_test, scaler, feature_names, output_dir):
    """Save preprocessed data and scaler."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n💾 Saving preprocessed data to {output_dir}...")

    # Save as numpy arrays
    np.save(output_dir / "X_train.npy", X_train.values)
    np.save(output_dir / "X_test.npy", X_test.values)
    np.save(output_dir / "y_train.npy", y_train.values)
    np.save(output_dir / "y_test.npy", y_test.values)

    # Save feature names
    with open(output_dir / "feature_names.pkl", 'wb') as f:
        pickle.dump(feature_names.tolist(), f)

    # Save scaler
    with open(output_dir / "scaler.pkl", 'wb') as f:
        pickle.dump(scaler, f)

    print(f"   ✅ X_train.npy ({X_train.shape})")
    print(f"   ✅ X_test.npy ({X_test.shape})")
    print(f"   ✅ y_train.npy ({y_train.shape})")
    print(f"   ✅ y_test.npy ({y_test.shape})")
    print(f"   ✅ scaler.pkl")
    print(f"   ✅ feature_names.pkl ({len(feature_names)} features)")

def main():
    """Main preprocessing pipeline."""
    project_root = Path(__file__).parent.parent.parent
    csv_path = project_root / "data" / "raw" / "creditcard.csv"
    output_dir = project_root / "data" / "processed"

    if not csv_path.exists():
        print(f"❌ Dataset not found at {csv_path}")
        print(f"   Run: python python/scripts/download_dataset.py")
        return False

    # Load
    df = load_data(csv_path)
    analyze_data(df)

    # Preprocess
    X_scaled, y, scaler, feature_names = preprocess(df, scaler_type='robust')

    # Split
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)

    # Handle imbalance
    X_train_balanced, y_train_balanced = handle_imbalance(X_train, y_train)

    # Save
    save_data(
        X_train_balanced, X_test, y_train_balanced, y_test,
        scaler, feature_names, output_dir
    )

    print("\n✅ Preprocessing complete!")
    print(f"   Ready for model training: python python/training/trainer.py")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
