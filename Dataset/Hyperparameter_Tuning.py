import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_excel("Hybrid_Transformer_Oil_Dataset.xlsx")

print("Dataset Loaded Successfully!")


# ============================================================
# FEATURES
# ============================================================

features = [
    "Mineral_Oil_%",
    "Olive_Oil_%",
    "Rice_Bran_Oil_%",
    "Breakdown_Voltage_kV",
    "Viscosity_cSt",
    "Flash_Point_C",
    "Fire_Point_C",
    "Tan_Delta",
    "Resistivity_Ohm_m",
    "Partial_Discharge_pC",
    "Dielectric_Strength",
    "Capacitance_pF"
]

X = df[features]


# ============================================================
# TARGET
# ============================================================

y = df["Grade"]


# ============================================================
# LABEL ENCODING
# ============================================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

print("\nEncoded Classes:")
print(encoder.classes_)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))


# ============================================================
# 5-FOLD CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# SVM HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 70)
print("SVM HYPERPARAMETER TUNING")
print("=" * 70)

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(
        probability=True,
        random_state=42
    ))
])


svm_parameters = {
    "model__C": [0.1, 1, 10, 100],
    "model__gamma": ["scale", 0.01, 0.1, 1],
    "model__kernel": ["rbf", "linear"]
}


svm_grid = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=svm_parameters,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)


svm_grid.fit(X_train, y_train)


print("\nBest SVM Parameters:")
print(svm_grid.best_params_)

print("\nBest SVM Cross-Validation Accuracy:")
print(f"{svm_grid.best_score_:.4f}")


# ============================================================
# TUNED SVM TEST PERFORMANCE
# ============================================================

tuned_svm = svm_grid.best_estimator_

svm_prediction = tuned_svm.predict(X_test)

svm_accuracy = accuracy_score(
    y_test,
    svm_prediction
)

svm_precision = precision_score(
    y_test,
    svm_prediction,
    average="weighted"
)

svm_recall = recall_score(
    y_test,
    svm_prediction,
    average="weighted"
)

svm_f1 = f1_score(
    y_test,
    svm_prediction,
    average="weighted"
)


print("\nTUNED SVM TEST PERFORMANCE")
print("-" * 50)

print(f"Accuracy  : {svm_accuracy:.4f}")
print(f"Precision : {svm_precision:.4f}")
print(f"Recall    : {svm_recall:.4f}")
print(f"F1-Score  : {svm_f1:.4f}")


# ============================================================
# RANDOM FOREST HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 70)
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 70)


rf = RandomForestClassifier(
    random_state=42
)


rf_parameters = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}


rf_grid = GridSearchCV(
    estimator=rf,
    param_grid=rf_parameters,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)


rf_grid.fit(X_train, y_train)


print("\nBest Random Forest Parameters:")
print(rf_grid.best_params_)

print("\nBest Random Forest Cross-Validation Accuracy:")
print(f"{rf_grid.best_score_:.4f}")


# ============================================================
# TUNED RANDOM FOREST TEST PERFORMANCE
# ============================================================

tuned_rf = rf_grid.best_estimator_

rf_prediction = tuned_rf.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_prediction
)

rf_precision = precision_score(
    y_test,
    rf_prediction,
    average="weighted"
)

rf_recall = recall_score(
    y_test,
    rf_prediction,
    average="weighted"
)

rf_f1 = f1_score(
    y_test,
    rf_prediction,
    average="weighted"
)


print("\nTUNED RANDOM FOREST TEST PERFORMANCE")
print("-" * 50)

print(f"Accuracy  : {rf_accuracy:.4f}")
print(f"Precision : {rf_precision:.4f}")
print(f"Recall    : {rf_recall:.4f}")
print(f"F1-Score  : {rf_f1:.4f}")


# ============================================================
# FINAL MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame({

    "Model": [
        "Tuned SVM",
        "Tuned Random Forest"
    ],

    "CV Accuracy": [
        svm_grid.best_score_,
        rf_grid.best_score_
    ],

    "Test Accuracy": [
        svm_accuracy,
        rf_accuracy
    ],

    "Precision": [
        svm_precision,
        rf_precision
    ],

    "Recall": [
        svm_recall,
        rf_recall
    ],

    "F1-Score": [
        svm_f1,
        rf_f1
    ]

})


comparison = comparison.round(4)


print("\n" + "=" * 90)
print("TUNED MODEL COMPARISON")
print("=" * 90)

print(comparison.to_string(index=False))


# ============================================================
# SELECT BEST MODEL
# ============================================================

if svm_grid.best_score_ >= rf_grid.best_score_:

    best_model = tuned_svm
    best_model_name = "Tuned SVM"
    best_cv_score = svm_grid.best_score_

else:

    best_model = tuned_rf
    best_model_name = "Tuned Random Forest"
    best_cv_score = rf_grid.best_score_


print("\n" + "=" * 70)
print("FINAL MODEL SELECTION")
print("=" * 70)

print("Best Model         :", best_model_name)
print(f"Best CV Accuracy   : {best_cv_score:.4f}")


# ============================================================
# SAVE TUNED BEST MODEL
# ============================================================

import joblib


joblib.dump(
    best_model,
    "Final_Model.pkl"
)

joblib.dump(
    encoder,
    "Label_Encoder.pkl"
)


print("\n" + "=" * 70)
print("FINAL MODEL SAVING")
print("=" * 70)

print("Final model saved successfully!")
print("File : Final_Model.pkl")

print("\nLabel Encoder saved successfully!")
print("File : Label_Encoder.pkl")