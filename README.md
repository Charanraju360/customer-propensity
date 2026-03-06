# Enhanced Customer Purchase Prediction Using Optimized Ensemble Learning

> Academic Machine Learning Project  
> Dataset: Predict Customer Purchase Behavior (Kaggle — rabieelkharoua)

---

## 📁 Project Structure

```
customer_purchase_project/
│
├── data/
│   └── dataset.csv                  ← Raw dataset
│
├── src/
│   ├── preprocessing.py             ← Load, clean, encode, scale, split
│   ├── feature_engineering.py       ← New feature creation + selection
│   ├── train.py                     ← Model training + GridSearchCV tuning
│   └── evaluate.py                  ← Metrics, plots, model comparison
│
├── models/
│   ├── best_model.pkl               ← Saved best model
│   ├── scaler.pkl                   ← Saved StandardScaler
│   └── features.pkl                 ← Saved selected feature list
│
├── main.py                          ← Full ML pipeline (run this first)
├── app.py                           ← Streamlit web app
├── requirements.txt                 ← Python dependencies
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone or download the project folder
# 2. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Step 1 — Train the Model
```bash
python main.py
```
This runs the full pipeline:
- Loads and explores the dataset
- Engineers new features
- Preprocesses and splits data
- Trains Logistic Regression, Random Forest, XGBoost
- Performs hyperparameter tuning with GridSearchCV
- Evaluates and compares all models
- Saves the best model to `models/best_model.pkl`

### Step 2 — Launch the Web App
```bash
streamlit run app.py
```
Opens a browser interface where you can enter customer details and get purchase predictions.

---

## 📊 ML Pipeline Summary

| Step | Description |
|------|-------------|
| 1    | Load & Explore Dataset |
| 2    | Handle missing values, encode categoricals, scale numerics |
| 3    | Engineer 3 new features (EngagementScore, DiscountSensitivity, IncomePerPurchase) |
| 4    | Correlation heatmap + Random Forest feature importance |
| 5    | Train Logistic Regression, Random Forest, XGBoost |
| 6    | GridSearchCV hyperparameter tuning for RF & XGBoost |
| 7    | Evaluate with Accuracy, Precision, Recall, F1, ROC-AUC |
| 8    | Save best model using joblib |
| 9    | Streamlit web app for real-time predictions |

---

## 📈 Engineered Features

| Feature | Formula | Meaning |
|---------|---------|---------|
| EngagementScore | Purchases + TimeSpent | Overall customer engagement |
| DiscountSensitivity | Discounts / (Purchases + 1) | Reliance on discounts |
| IncomePerPurchase | Income / (Purchases + 1) | Spending power per transaction |

---

## 🎯 Target Variable
- `PurchaseStatus = 1` → Customer made a purchase
- `PurchaseStatus = 0` → Customer did not make a purchase

---

## 🛠️ Technologies Used
- Python 3.9+
- scikit-learn (LR, RF, GridSearchCV, metrics)
- XGBoost
- pandas, numpy
- matplotlib, seaborn
- Streamlit
- joblib
