"""
feature_engineering.py
-----------------------
Creates new meaningful features to improve model performance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add three new engineered features:

    1. EngagementScore     = NumberOfPurchases + TimeSpentOnWebsite
       -> Captures how actively engaged a customer is.

    2. DiscountSensitivity = DiscountsAvailed / (NumberOfPurchases + 1)
       -> Measures how much a customer relies on discounts per purchase.

    3. IncomePerPurchase   = AnnualIncome / (NumberOfPurchases + 1)
       -> Indicates spending power per transaction.
    """
    df = df.copy()

    df['EngagementScore'] = df['NumberOfPurchases'] + df['TimeSpentOnWebsite']

    df['DiscountSensitivity'] = df['DiscountsAvailed'] / (df['NumberOfPurchases'] + 1)

    df['IncomePerPurchase'] = df['AnnualIncome'] / (df['NumberOfPurchases'] + 1)

    print("[INFO] Engineered features added: EngagementScore, DiscountSensitivity, IncomePerPurchase")
    return df


def plot_correlation_heatmap(X: pd.DataFrame, save_path: str = None):
    """Plot and optionally save a correlation heatmap of all features."""
    plt.figure(figsize=(12, 8))
    corr = X.corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Correlation heatmap saved to {save_path}")
    plt.show()


def plot_feature_importance(X_train, y_train, feature_names, save_path: str = None):
    """
    Train a quick Random Forest to extract and plot feature importances.
    Returns list of important feature names (importance > 0.01).
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    importances = pd.Series(rf.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False)

    print("\n[INFO] Feature Importances:")
    print(importances)

    plt.figure(figsize=(10, 6))
    importances.plot(kind='bar', color='steelblue')
    plt.title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
    plt.ylabel('Importance Score')
    plt.xlabel('Features')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Feature importance plot saved to {save_path}")
    plt.show()

    # Keep features with importance > 1%
    important_features = importances[importances > 0.01].index.tolist()
    print(f"\n[INFO] Selected {len(important_features)} important features: {important_features}")
    return important_features
