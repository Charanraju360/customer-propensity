"""
main.py
-------
Main pipeline script that runs the full ML workflow:
Step 1: Load & Explore
Step 2: Preprocess
Step 3: Feature Engineering
Step 4: Feature Selection
Step 5: Train Models
Step 6: Hyperparameter Tuning
Step 7: Evaluate & Compare
Step 8: Save Best Model
"""

import os
import sys
import joblib

# ─────────────────────────────────────────────
# Path Setup (so we can import from src/)
# ─────────────────────────────────────────────
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing        import load_data, explore_data, preprocess, split_data
from src.feature_engineering  import (add_engineered_features, plot_correlation_heatmap,plot_feature_importance)
from src.train                import (train_logistic_regression, tune_random_forest,tune_xgboost, save_model)
from src.evaluate             import (evaluate_model, compare_models, plot_roc_curves,plot_confusion_matrix, select_best_model)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
DATA_PATH  = os.path.join('data', 'customer_purchase_data.csv')
MODEL_PATH = os.path.join('models', 'best_model.pkl')
SCALER_PATH = os.path.join('models', 'scaler.pkl')

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

def main():
    # ══════════════════════════════════
    # STEP 1 — Load & Explore Data
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 1: Load and Explore Data")
    print(" "*50)
    df = load_data(DATA_PATH)
    explore_data(df)

    # ══════════════════════════════════
    # STEP 3 — Feature Engineering
    # (done before preprocessing so new features are scaled too)
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 3: Feature Engineering")
    print(" "*50)
    df = add_engineered_features(df)

    # ══════════════════════════════════
    # STEP 2 — Preprocessing
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 2: Preprocessing")
    print(" "*50)
    X, y, scaler, feature_names = preprocess(df, is_train=True)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Save scaler for use in Streamlit app
    joblib.dump(scaler, SCALER_PATH)
    print(f"[INFO] Scaler saved to {SCALER_PATH}")

    # ══════════════════════════════════
    # STEP 4 — Feature Selection
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 4: Feature Selection")
    print(" "*50)
    plot_correlation_heatmap(X_train)
    important_features = plot_feature_importance(X_train, y_train, feature_names)

    # Filter dataset to important features only
    X_train = X_train[important_features]
    X_test  = X_test[important_features]

    # Save feature list for inference
    joblib.dump(important_features, os.path.join('models', 'features.pkl'))
    print(f"[INFO] Feature list saved.")

    # ══════════════════════════════════
    # STEP 5 — Train Baseline Models
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 5: Train Models")
    print(" "*50)
    lr_model = train_logistic_regression(X_train, y_train)

    # ══════════════════════════════════
    # STEP 6 — Hyperparameter Tuning
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 6: Hyperparameter Tuning")
    print(" "*50)
    rf_model   = tune_random_forest(X_train, y_train)
    xgb_model  = tune_xgboost(X_train, y_train)

    # Determine XGBoost label
    try:
        from xgboost import XGBClassifier
        xgb_label = 'XGBoost'
    except ImportError:
        xgb_label = 'GradientBoosting'

    # ══════════════════════════════════
    # STEP 7 — Evaluate All Models
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 7: Model Evaluation")
    print(" "*50)
    models = {
        'Logistic Regression': lr_model,
        'Random Forest'      : rf_model,
        xgb_label            : xgb_model
    }

    results = []
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)

    compare_models(results)
    plot_roc_curves(models, X_test, y_test)

    best_name, best_model = select_best_model(models, X_test, y_test)
    plot_confusion_matrix(best_model, X_test, y_test, best_name)

    # ══════════════════════════════════
    # STEP 8 — Save Best Model
    # ══════════════════════════════════
    print("\n" + " "*50)
    print("  STEP 8: Save Best Model")
    print(" "*50)
    save_model(best_model, MODEL_PATH)
    print(f"\n✅ Pipeline complete. Best model: {best_name}")
    print(f"   Model saved to: {MODEL_PATH}")


if __name__ == '__main__':
    main()
