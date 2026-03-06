"""
evaluate.py
-----------
Evaluates trained models using multiple metrics.
Plots ROC curves, confusion matrix, and feature importance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """
    Evaluate a single model and return a dictionary of metrics.
    Prints a classification report as well.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # Probability of class 1

    metrics = {
        'Model'    : model_name,
        'Accuracy' : round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred), 4),
        'Recall'   : round(recall_score(y_test, y_pred), 4),
        'F1-Score' : round(f1_score(y_test, y_pred), 4),
        'ROC-AUC'  : round(roc_auc_score(y_test, y_prob), 4),
    }

    print(f"\n{'='*40}")
    print(f"  Results: {model_name}")
    print(f"{'='*40}")
    print(classification_report(y_test, y_pred))

    return metrics


def compare_models(results: list) -> pd.DataFrame:
    """
    Build and display a comparison table of all model metrics.

    Parameters:
        results : List of metric dictionaries from evaluate_model()

    Returns:
        DataFrame with model comparison.
    """
    df_results = pd.DataFrame(results).set_index('Model')
    print("\n===== MODEL COMPARISON TABLE =====")
    print(df_results.to_string())
    return df_results


def plot_roc_curves(models: dict, X_test, y_test, save_path: str = None):
    """
    Plot ROC curves for all models on a single figure.

    Parameters:
        models    : dict of {model_name: trained_model}
        X_test    : Test features
        y_test    : True labels
        save_path : Optional file path to save the figure
    """
    plt.figure(figsize=(8, 6))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] ROC curve saved to {save_path}")
    plt.show()


def plot_confusion_matrix(model, X_test, y_test, model_name: str, save_path: str = None):
    """Plot confusion matrix for the best model."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['No Purchase', 'Purchase'],
        yticklabels=['No Purchase', 'Purchase']
    )
    plt.title(f'Confusion Matrix — {model_name}', fontsize=13, fontweight='bold')
    plt.ylabel('Actual', fontsize=11)
    plt.xlabel('Predicted', fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Confusion matrix saved to {save_path}")
    plt.show()


def select_best_model(models: dict, X_test, y_test) -> tuple:
    """
    Select the model with the highest ROC-AUC score.

    Returns:
        (best_model_name, best_model_object)
    """
    best_name = None
    best_auc  = -1
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        auc    = roc_auc_score(y_test, y_prob)
        if auc > best_auc:
            best_auc  = auc
            best_name = name

    print(f"\n[INFO] Best Model: {best_name} with ROC-AUC = {best_auc:.4f}")
    return best_name, models[best_name]
