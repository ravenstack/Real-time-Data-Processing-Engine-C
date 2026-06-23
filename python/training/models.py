"""
Model definitions for fraud detection.
5 different algorithms for comparison and selection.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
import lightgbm as lgb

class ModelFactory:
    """Factory for creating fraud detection models."""

    @staticmethod
    def create_logistic_regression():
        """
        Logistic Regression - Baseline model.
        Fast, interpretable, good for imbalanced data.
        """
        return LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced',  # Handle imbalance
            solver='lbfgs',
            n_jobs=-1
        )

    @staticmethod
    def create_random_forest():
        """
        Random Forest - Ensemble of decision trees.
        Robust to imbalance, feature importance, but slower inference.
        """
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )

    @staticmethod
    def create_xgboost():
        """
        XGBoost - Gradient boosting, often best for structured data.
        Great for imbalanced data with scale_pos_weight.
        """
        return xgb.XGBClassifier(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            scale_pos_weight=577,  # Ratio of negatives to positives in balanced set
            eval_metric='aucpr',
            tree_method='hist',
            n_jobs=-1
        )

    @staticmethod
    def create_lightgbm():
        """
        LightGBM - Fast gradient boosting, memory efficient.
        Great for large datasets and imbalanced classes.
        """
        return lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.1,
            num_leaves=31,
            min_data_in_leaf=20,
            random_state=42,
            is_unbalance=True,  # Handle imbalance
            n_jobs=-1
        )

    @staticmethod
    def create_svm():
        """
        Support Vector Machine - Kernel-based, good decision boundaries.
        Slower training/inference, but can be very accurate.
        """
        return SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            class_weight='balanced',
            probability=True,  # Enable probability estimates
            random_state=42,
            cache_size=500,  # Larger cache for better performance
            max_iter=-1,  # No iteration limit
            verbose=0
        )

    @staticmethod
    def get_all_models():
        """Return dict of all models with names."""
        return {
            'logistic_regression': ModelFactory.create_logistic_regression(),
            'random_forest': ModelFactory.create_random_forest(),
            'xgboost': ModelFactory.create_xgboost(),
            'lightgbm': ModelFactory.create_lightgbm(),
            'svm': ModelFactory.create_svm(),
        }
