#!/usr/bin/env python3
"""
Download Kaggle Credit Card Fraud Detection dataset.
Requires: kaggle CLI installed and configured.
"""

import os
import sys
from pathlib import Path

def setup_kaggle_credentials():
    """Check if Kaggle credentials are configured."""
    kaggle_dir = Path.home() / ".kaggle"
    if not (kaggle_dir / "kaggle.json").exists():
        print("❌ Kaggle credentials not found!")
        print("Setup instructions:")
        print("1. Go to https://www.kaggle.com/settings/account")
        print("2. Click 'Create New API Token'")
        print("3. Save to ~/.kaggle/kaggle.json")
        print("4. chmod 600 ~/.kaggle/kaggle.json")
        return False
    return True

def download_dataset():
    """Download Credit Card Fraud Detection dataset from Kaggle."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("❌ kaggle CLI not installed. Run: pip install kaggle")
        sys.exit(1)

    if not setup_kaggle_credentials():
        sys.exit(1)

    # Setup paths
    project_root = Path(__file__).parent.parent.parent
    data_raw_dir = project_root / "data" / "raw"
    data_raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"📥 Downloading Credit Card Fraud Detection dataset...")
    print(f"📂 Destination: {data_raw_dir}")

    try:
        api = KaggleApi()
        api.authenticate()

        # Download competition dataset
        api.competition_download_files(
            "creditcardfraud",
            path=data_raw_dir,
            quiet=False
        )

        # Extract if needed
        import zipfile
        for file in data_raw_dir.glob("*.zip"):
            print(f"📦 Extracting {file.name}...")
            with zipfile.ZipFile(file, 'r') as zip_ref:
                zip_ref.extractall(data_raw_dir)
            file.unlink()

        # Verify
        csv_file = data_raw_dir / "creditcard.csv"
        if csv_file.exists():
            size_mb = csv_file.stat().st_size / (1024 * 1024)
            print(f"✅ Dataset downloaded successfully!")
            print(f"   File: {csv_file}")
            print(f"   Size: {size_mb:.2f} MB")
        else:
            print("❌ CSV file not found after extraction")
            return False

    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        return False

    return True

if __name__ == "__main__":
    success = download_dataset()
    sys.exit(0 if success else 1)
