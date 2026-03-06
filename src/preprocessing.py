"""
preprocessing.py
----------------
Handles loading, cleaning, encoding, scaling, and splitting the dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV dataset and return a DataFrame."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print basic statistics and data overview for understanding the dataset."""
    print("\n===== DATASET OVERVIEW =====")
    print(f"Shape      : {df.shape}")
    print("\nFirst 5 Rows:")
    print(df.head())
    print("\nData Types:")
    print(df.dtypes)
    print("\nSummary Statistics:")
    print(df.describe())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nTarget Class Distribution (PurchaseStatus):")
    print(df['PurchaseStatus'].value_counts())
    print(f"  Class 0 (No Purchase): {(df['PurchaseStatus']==0).sum()}")
    print(f"  Class 1 (Purchase)   : {(df['PurchaseStatus']==1).sum()}")


def preprocess(df: pd.DataFrame, scaler=None, is_train=True):
    """
    Preprocess the dataset:
    - Encode categorical columns
    - Separate features (X) and target (y)
    - Scale numerical features

    Parameters:
        df       : Raw DataFrame
        scaler   : Existing StandardScaler (used during inference)
        is_train : If True, fit a new scaler; else use provided scaler

    Returns:
        X_scaled, y, scaler, feature_names
    """
    df = df.copy()

    # ---- Handle Missing Values ----
    # Fill numeric NaNs with column median
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # ---- Encode Categorical Features ----
    # 'Gender' is already numeric (0/1) in this dataset.
    # 'ProductCategory' is numeric coded; treat as-is.
    # If any object columns exist, label-encode them.
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col].astype(str))

    # ---- Separate Features and Target ----
    target_col = 'PurchaseStatus'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    feature_names = X.columns.tolist()

    # ---- Scale Numerical Features ----
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if is_train:
        scaler = StandardScaler()
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    else:
        X[numerical_cols] = scaler.transform(X[numerical_cols])

    return X, y, scaler, feature_names


def split_data(X, y, test_size=0.30, random_state=42):
    """Split data into 70% train and 30% test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n[INFO] Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test
