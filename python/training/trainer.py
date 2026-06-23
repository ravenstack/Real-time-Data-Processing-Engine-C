#!/usr/bin/env python3
"""
Train and compare all fraud detection models.
Exports best models to ONNX/JSON format.
"""

import sys
import time
import pickle
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, f1_score,
    precision_score, recall_score, confusion_matrix
)
from tqdm import tqdm

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))
from models import ModelFactory

def load_data(data_dir):
    """Load preprocessed data."""
    print("📂 Loading preprocessed data...")
    X_train = np.load(data_dir / "X_train.npy")
    X_test = np.load(data_dir / "X_test.npy")
    y_train = np.load(data_dir / "y_train.npy")
    y_test = np.load(data_dir / "y_test.npy")

    with open(data_dir / "feature_names.pkl", 'rb') as f:
        feature_names = pickle.load(f)

    print(f"   X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"   X_test: {X_test.shape}, y_test: {y_test.shape}")
    print(f"   Features: {len(feature_names)}")

    return X_train, X_test, y_train, y_test, feature_names

def train_model(model_name, model, X_train, y_train):
    """Train a single model."""
    print(f"\n🎓 Training {model_name}...")
    start_time = time.time()

    model.fit(X_train, y_train)

    elapsed = time.time() - start_time
    print(f"   ✅ Trained in {elapsed:.2f}s")

    return model, elapsed

def evaluate_model(model_name, model, X_test, y_test):
    """Evaluate model on test set."""
    print(f"\n📊 Evaluating {model_name}...")
    start_time = time.time()

    # Get predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    inference_time = time.time() - start_time

    # Metrics
    auc_roc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Precision-Recall curve
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
    # Calculate AUC-PR
    auc_pr = np.trapz(precision_curve, recall_curve)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    print(f"   AUC-ROC:    {auc_roc:.4f}")
    print(f"   AUC-PR:     {auc_pr:.4f}")
    print(f"   F1-Score:   {f1:.4f}")
    print(f"   Precision:  {precision:.4f}")
    print(f"   Recall:     {recall:.4f}")
    print(f"   Specificity:{specificity:.4f}")
    print(f"   Inference:  {inference_time*1000:.2f}ms for {len(X_test)} samples ({inference_time*1000/len(X_test):.2f}ms/sample)")

    metrics = {
        'auc_roc': float(auc_roc),
        'auc_pr': float(auc_pr),
        'f1_score': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'specificity': float(specificity),
        'inference_time_ms': float(inference_time * 1000),
        'inference_per_sample_ms': float(inference_time * 1000 / len(X_test)),
        'confusion_matrix': {
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn)
        }
    }

    return metrics

def export_onnx(model_name, model, feature_names, output_dir):
    """Export model to ONNX format."""
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        print(f"   Converting to ONNX...")

        # Define input type
        initial_type = [('float_input', FloatTensorType([None, len(feature_names)]))]

        # Convert
        onnx_model = convert_sklearn(model, initial_types=initial_type)

        # Save
        output_path = output_dir / f"{model_name}.onnx"
        with open(output_path, 'wb') as f:
            f.write(onnx_model.SerializeToString())

        print(f"   ✅ Exported to {output_path.name}")
        return output_path

    except Exception as e:
        print(f"   ⚠️  ONNX export failed: {e}")
        return None

def export_json_tree_model(model_name, model, feature_names, output_dir):
    """Export tree-based models to JSON."""
    try:
        import json

        output_path = output_dir / f"{model_name}.json"

        if hasattr(model, 'get_booster'):  # XGBoost
            model_dict = model.get_booster().get_dump(dump_format='json')
            # Convert list to proper JSON structure
            data = {
                'model_type': 'xgboost',
                'feature_names': feature_names,
                'n_classes': len(np.unique(model.classes_)),
                'trees': [json.loads(tree) for tree in model_dict]
            }

        elif hasattr(model, 'booster_'):  # LightGBM
            booster_json = model.booster_.dump_model()
            data = {
                'model_type': 'lightgbm',
                'feature_names': feature_names,
                'n_classes': len(np.unique(model.classes_)),
                'booster': booster_json
            }

        elif hasattr(model, 'estimators_'):  # RandomForest
            from sklearn.tree import tree_to_code
            data = {
                'model_type': 'random_forest',
                'feature_names': feature_names,
                'n_classes': len(np.unique(model.classes_)),
                'n_trees': model.n_estimators,
                'max_depth': model.max_depth,
                'note': 'See exported model file for full tree structure'
            }
        else:
            print(f"   ⚠️  Model type not supported for JSON export")
            return None

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"   ✅ Exported to {output_path.name}")
        return output_path

    except Exception as e:
        print(f"   ⚠️  JSON export failed: {e}")
        return None

def export_model(model_name, model, feature_names, output_dir):
    """Export model based on type."""
    print(f"\n💾 Exporting {model_name}...")

    # LR and SVM -> ONNX
    if model_name in ['logistic_regression', 'svm']:
        return export_onnx(model_name, model, feature_names, output_dir)

    # Tree models -> JSON
    elif model_name in ['random_forest', 'xgboost', 'lightgbm']:
        return export_json_tree_model(model_name, model, feature_names, output_dir)

    return None

def main():
    """Main training pipeline."""
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data" / "processed"
    output_dir = project_root / "data" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🚀 Fraud Detection Model Training Pipeline")
    print("=" * 60)

    # Load data
    if not (data_dir / "X_train.npy").exists():
        print(f"❌ Preprocessed data not found at {data_dir}")
        print(f"   Run: python python/scripts/preprocess_data.py")
        return False

    X_train, X_test, y_train, y_test, feature_names = load_data(data_dir)

    # Create models
    models = ModelFactory.get_all_models()

    # Results storage
    results = {
        'training_date': datetime.now().isoformat(),
        'dataset_info': {
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'n_features': len(feature_names),
            'fraud_rate_train': float((y_train == 1).sum() / len(y_train)),
            'fraud_rate_test': float((y_test == 1).sum() / len(y_test))
        },
        'models': {}
    }

    # Train and evaluate each model
    for model_name, model in models.items():
        print("\n" + "=" * 60)
        print(f"Model: {model_name}")
        print("=" * 60)

        # Train
        trained_model, train_time = train_model(model_name, model, X_train, y_train)

        # Evaluate
        metrics = evaluate_model(model_name, trained_model, X_test, y_test)
        metrics['training_time_s'] = train_time

        # Export
        export_model(model_name, trained_model, feature_names, output_dir)

        # Save trained model
        model_path = output_dir / f"{model_name}_sklearn.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(trained_model, f)
        print(f"   ✅ Sklearn model saved to {model_path.name}")

        results['models'][model_name] = metrics

    # Save results
    results_path = output_dir / "training_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("📊 Training Summary")
    print("=" * 60)

    # Print comparison table
    print("\nModel Comparison (sorted by AUC-ROC):")
    print("-" * 120)
    print(f"{'Model':<20} {'AUC-ROC':<12} {'AUC-PR':<12} {'F1':<12} {'Precision':<12} {'Recall':<12} {'Train Time':<15}")
    print("-" * 120)

    sorted_models = sorted(
        results['models'].items(),
        key=lambda x: x[1]['auc_roc'],
        reverse=True
    )

    for model_name, metrics in sorted_models:
        print(
            f"{model_name:<20} "
            f"{metrics['auc_roc']:<12.4f} "
            f"{metrics['auc_pr']:<12.4f} "
            f"{metrics['f1_score']:<12.4f} "
            f"{metrics['precision']:<12.4f} "
            f"{metrics['recall']:<12.4f} "
            f"{metrics['training_time_s']:<15.2f}s"
        )

    # Select best model
    best_model = sorted_models[0][0]
    best_auc = sorted_models[0][1]['auc_roc']

    print("-" * 120)
    print(f"\n🏆 Best Model: {best_model} (AUC-ROC: {best_auc:.4f})")
    print(f"📁 Results saved to: {results_path}")

    # Save best model name
    with open(output_dir / "best_model.txt", 'w') as f:
        f.write(best_model)

    print("\n✅ Training complete!")
    print(f"\nNext steps:")
    print(f"  1. Review comparison: {results_path}")
    print(f"  2. Build C++ server: mkdir build && cd build && cmake .. && make")
    print(f"  3. Run server: ./realtime_engine")
    print(f"  4. Score transactions: curl -X POST http://localhost:8080/score ...")

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
