# =========================================================
# MedAI Nexus
# Hepatitis Disease Prediction Model Training
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder
)

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)

from sklearn.svm import SVC

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE

# =========================
# LOAD DATASET
# =========================

print("===================================")
print("Loading Hepatitis Dataset...")
print("===================================")

df = pd.read_csv(
    "datasets/hepatitis.csv"
)

# =========================
# DISPLAY DATASET
# =========================

print("\nFirst 5 Rows:\n")

print(df.head())

print("\nDataset Shape:")

print(df.shape)

# =========================
# CHECK MISSING VALUES
# =========================

print("\nChecking Missing Values:\n")

print(df.isnull().sum())

# =========================
# HANDLE MISSING VALUES
# =========================

print("\nHandling Missing Values...")

for column in df.columns:

    # OBJECT TYPE

    if df[column].dtype == 'object':

        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

    # NUMERIC TYPE

    else:

        df[column] = df[column].fillna(
            df[column].median()
        )

print("Missing Values Handled Successfully")

# =========================
# LABEL ENCODING
# =========================

print("\nApplying Label Encoding...")

label_encoder = LabelEncoder()

for column in df.columns:

    if df[column].dtype == 'object':

        df[column] = label_encoder.fit_transform(
            df[column]
        )

print("Label Encoding Completed")

# =========================
# FEATURES & TARGET
# =========================

print("\nPreparing Features & Target...")

X = df.drop("class", axis=1)

y = df["class"]

print("\nFeature Shape:")

print(X.shape)

print("\nTarget Shape:")

print(y.shape)

# =========================
# TRAIN TEST SPLIT
# =========================

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)

print("Train-Test Split Completed")

# =========================
# APPLY SMOTE
# =========================

print("\nApplying SMOTE...")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(

    X_train,
    y_train
)

print("SMOTE Applied Successfully")

# =========================
# FEATURE SCALING
# =========================

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train_smote
)

X_test_scaled = scaler.transform(
    X_test
)

print("Feature Scaling Completed")

# =========================
# BASE MODELS
# =========================

print("\nInitializing Base Models...")

# RANDOM FOREST

rf_model = RandomForestClassifier(

    n_estimators=100,

    random_state=42
)

# GRADIENT BOOSTING

gb_model = GradientBoostingClassifier(

    n_estimators=100,

    random_state=42
)

# SUPPORT VECTOR MACHINE

svm_model = SVC(

    probability=True,

    random_state=42
)

print("Base Models Initialized")

# =========================
# STACKING CLASSIFIER
# =========================

print("\nBuilding Stacking Classifier...")

stacking_model = StackingClassifier(

    estimators=[

        ('rf', rf_model),

        ('gb', gb_model),

        ('svm', svm_model)

    ],

    final_estimator=LogisticRegression(),

    cv=5
)

print("Stacking Classifier Created")

# =========================
# HYPERPARAMETER TUNING
# =========================

print("\nApplying GridSearchCV...")

param_grid = {

    'final_estimator__C': [0.1, 1, 10]

}

grid_search = GridSearchCV(

    estimator=stacking_model,

    param_grid=param_grid,

    cv=3,

    scoring='accuracy',

    n_jobs=-1
)

# =========================
# TRAIN MODEL
# =========================

print("\n===================================")
print("Training Stacking Classifier...")
print("===================================")

grid_search.fit(

    X_train_scaled,

    y_train_smote
)

# =========================
# BEST MODEL
# =========================

best_model = grid_search.best_estimator_

print("\nBest Parameters:\n")

print(grid_search.best_params_)

# =========================
# MODEL PREDICTION
# =========================

print("\nMaking Predictions...")

y_pred = best_model.predict(
    X_test_scaled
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

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    y_pred
))

print("\nConfusion Matrix:\n")

print(confusion_matrix(
    y_test,
    y_pred
))

# =========================
# SAVE MODEL
# =========================

print("\nSaving Model Files...")

pickle.dump(

    best_model,

    open(
        "models/hepatitis_model.pkl",
        "wb"
    )
)

pickle.dump(

    scaler,

    open(
        "models/hepatitis_scaler.pkl",
        "wb"
    )
)

print("\n===================================")
print("Model Saved Successfully")
print("===================================")

print("\nGenerated Files:")

print("✔ hepatitis_model.pkl")

print("✔ hepatitis_scaler.pkl")

print("\n===================================")
print("Training Completed Successfully")
print("===================================")