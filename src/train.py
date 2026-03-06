"""
train.py
--------
Trains Logistic Regression, Random Forest, and XGBoost models.
Performs hyperparameter tuning using GridSearchCV.
Saves the best model to disk.
"""

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV

# Use XGBoost if available; fall back to sklearn's GradientBoosting
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] XGBoost not installed. Using GradientBoostingClassifier instead.")


def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    """Train a simple Logistic Regression model (baseline)."""
    print("\n[INFO] Training Logistic Regression...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    print("[INFO] Logistic Regression training complete.")
    return model


def tune_random_forest(X_train, y_train) -> RandomForestClassifier:
    """
    Tune Random Forest using GridSearchCV.
    Searches over n_estimators, max_depth, and min_samples_split.
    """
    print("\n[INFO] Tuning Random Forest with GridSearchCV...")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5]
    }
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    print(f"[INFO] Best RF Params: {grid_search.best_params_}")
    return grid_search.best_estimator_


def tune_xgboost(X_train, y_train):
    """
    Tune XGBoost (or GradientBoosting fallback) using GridSearchCV.
    Searches over learning_rate, n_estimators, and max_depth.
    """
    if XGBOOST_AVAILABLE:
        print("\n[INFO] Tuning XGBoost with GridSearchCV...")
        param_grid = {
            'learning_rate': [0.01, 0.1],
            'n_estimators' : [100, 200],
            'max_depth'    : [3, 6]
        }
        estimator = XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
    else:
        print("\n[INFO] Tuning GradientBoostingClassifier (XGBoost fallback) with GridSearchCV...")
        param_grid = {
            'learning_rate': [0.01, 0.1],
            'n_estimators' : [100, 200],
            'max_depth'    : [3, 6]
        }
        estimator = GradientBoostingClassifier(random_state=42)

    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    label = "XGB" if XGBOOST_AVAILABLE else "GradientBoosting"
    print(f"[INFO] Best {label} Params: {grid_search.best_params_}")
    return grid_search.best_estimator_


def save_model(model, filepath: str):
    """Save the trained model to disk using joblib."""
    joblib.dump(model, filepath)
    print(f"\n[INFO] Best model saved to: {filepath}")


def load_model(filepath: str):
    """Load a saved model from disk."""
    model = joblib.load(filepath)
    print(f"[INFO] Model loaded from: {filepath}")
    return model
