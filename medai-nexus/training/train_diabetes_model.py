# =========================================================
# Diabetes Model Training
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =========================
# LOAD DATASET
# =========================

print("===================================")
print("Loading Diabetes Dataset...")
print("===================================")

df = pd.read_csv(
    "datasets/diabetes.csv"
)

print("\nFirst 5 Rows:\n")

print(df.head())

print("\nDataset Shape:")

print(df.shape)

# =========================
# DATA CLEANING
# =========================

print("\nCleaning Dataset...")

columns = [

    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI'
]

for column in columns:

    median = df[column].median()
    df[column] = df[column].replace(
        0,
        median
    )

print("Missing/Zero Values Handled")

# =========================
# FEATURES & TARGET
# =========================

X = df.drop(
    "Outcome",
    axis=1
)

y = df["Outcome"]

print("\nFeatures Shape:")
print(X.shape)

# =========================
# TRAIN TEST SPLIT
# =========================

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,
    random_state=42
)

print("Train-Test Split Completed")

# =========================
# FEATURE SCALING
# =========================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_test = scaler.transform(
    X_test
)

print("Feature Scaling Completed")

# =========================
# TRAIN MODEL
# =========================

print("\n===================================")
print("Training Random Forest Model...")
print("===================================")

model = RandomForestClassifier(

    n_estimators=100,

    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Model Training Completed")

# =========================
# MODEL PREDICTION
# =========================

print("\nMaking Predictions...")

y_pred = model.predict(
    X_test
)

# =========================
# MODEL EVALUATION
# =========================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n===================================")
print("MODEL EVALUATION")
print("===================================")

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# =========================
# SAVE MODEL
# =========================

print("\nSaving Model Files...")

pickle.dump(

    model,

    open(
        "models/diabetes_model.pkl",
        "wb"
    )
)

pickle.dump(

    scaler,

    open(
        "models/diabetes_scaler.pkl",
        "wb"
    )
)

print("\n===================================")
print("Model Saved Successfully")
print("===================================")

print("\nGenerated Files:")
print("✔ diabetes_model.pkl")
print("✔ diabetes_scaler.pkl")

print("\n===================================")
print("Training Completed Successfully")
print("===================================")