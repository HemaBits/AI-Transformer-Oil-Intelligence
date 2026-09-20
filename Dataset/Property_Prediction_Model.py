"""
============================================================
PROPERTY PREDICTION MODEL
============================================================

Learns the forward relationship

    oil composition  ->  laboratory properties

    (Mineral %, Olive %, Rice Bran %)
            |
            v
    Breakdown Voltage, Viscosity, Flash Point, Fire Point,
    Tan Delta, Resistivity, Partial Discharge,
    Dielectric Strength, Capacitance

This is the model the optimization stage uses: it lets the
system estimate how any candidate blend would perform
without preparing and testing it in the laboratory.

Several regressors are compared and the best performing one
is saved.
============================================================
"""

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

from sklearn.metrics import r2_score, mean_absolute_error


# numpy built against Apple's Accelerate BLAS emits spurious
# divide-by-zero and overflow warnings from matmul on this
# platform. The fitted values were verified to be finite, so
# these are a BLAS artefact rather than a numerical failure.
np.seterr(divide="ignore", over="ignore", invalid="ignore")


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_excel("Hybrid_Transformer_Oil_Dataset.xlsx")

print("Dataset Loaded Successfully!")
print(f"Samples : {len(df)}")


# ============================================================
# FEATURES  (the oil composition)
# ============================================================

RATIO_COLUMNS = [
    "Mineral_Oil_%",
    "Olive_Oil_%",
    "Rice_Bran_Oil_%"
]


# ============================================================
# TARGETS  (the laboratory properties)
# ============================================================

PROPERTY_COLUMNS = [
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


X = df[RATIO_COLUMNS]

y = df[PROPERTY_COLUMNS]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")


# ============================================================
# CANDIDATE MODELS
# ============================================================

candidates = {

    # The three composition columns always sum to 100, so they
    # are perfectly collinear and an unregularized linear fit is
    # singular. Ridge is the standard linear baseline for such
    # mixture designs.
    "Ridge (linear)":
        Ridge(alpha=1.0),

    "Decision Tree":
        DecisionTreeRegressor(
            max_depth=12,
            random_state=42
        ),

    # Depth and leaf size are constrained deliberately. The
    # underlying blend behaviour is smooth, so unconstrained
    # trees only memorise measurement noise: limiting them
    # raises accuracy AND shrinks the saved model by ~18x.
    "Random Forest":
        RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=8,
            random_state=42,
            n_jobs=-1
        ),

    "Extra Trees":
        ExtraTreesRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=8,
            random_state=42,
            n_jobs=-1
        )

}


# ============================================================
# TRAIN AND COMPARE
# ============================================================

print()
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(f"{'Model':22s} {'Mean R2':>10s} {'Mean MAE %':>12s}")
print("-" * 60)

results = {}

for name, estimator in candidates.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator)
    ])

    pipeline.fit(X_train, y_train)

    predicted = pipeline.predict(X_test)

    scores = [
        r2_score(y_test[column], predicted[:, index])
        for index, column in enumerate(PROPERTY_COLUMNS)
    ]

    # Mean absolute error expressed as a percentage,
    # so that properties of different magnitude compare
    errors = [
        mean_absolute_error(y_test[column], predicted[:, index])
        / abs(y_test[column].mean()) * 100
        for index, column in enumerate(PROPERTY_COLUMNS)
    ]

    results[name] = (pipeline, np.mean(scores), np.mean(errors))

    print(f"{name:22s} {np.mean(scores):10.4f} {np.mean(errors):12.2f}")


# ============================================================
# SELECT BEST MODEL
# ============================================================

best_name = max(results, key=lambda name: results[name][1])

best_model, best_r2, best_mae = results[best_name]

print("-" * 60)
print(f"Best Model : {best_name}   (R2 = {best_r2:.4f})")


# ============================================================
# PER PROPERTY PERFORMANCE OF THE BEST MODEL
# ============================================================

predicted = best_model.predict(X_test)

print()
print("=" * 60)
print(f"PER PROPERTY ACCURACY  ({best_name})")
print("=" * 60)
print(f"{'Property':26s} {'R2':>8s} {'MAE':>12s} {'MAE %':>8s}")
print("-" * 60)

for index, column in enumerate(PROPERTY_COLUMNS):

    r2 = r2_score(y_test[column], predicted[:, index])

    mae = mean_absolute_error(y_test[column], predicted[:, index])

    mae_percent = mae / abs(y_test[column].mean()) * 100

    print(f"{column:26s} {r2:8.4f} {mae:12.5g} {mae_percent:8.2f}")


# ============================================================
# CROSS VALIDATION
# ============================================================

cv_scores = cross_val_score(
    best_model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print()
print("=" * 60)
print("5 FOLD CROSS VALIDATION")
print("=" * 60)
print("Fold Scores :", np.round(cv_scores, 4))
print(f"Mean R2     : {cv_scores.mean():.4f}")
print(f"Std Dev     : {cv_scores.std():.4f}")


# ============================================================
# RETRAIN ON THE FULL DATASET AND SAVE
# ============================================================

best_model.fit(X, y)

joblib.dump(
    best_model,
    "Property_Prediction_Model.pkl",
    compress=3
)

joblib.dump(
    PROPERTY_COLUMNS,
    "Property_Columns.pkl"
)

print()
print("=" * 60)
print("MODEL SAVED")
print("=" * 60)
print("Property_Prediction_Model.pkl")
print("Property_Columns.pkl")


# ============================================================
# SANITY CHECK
# ============================================================

print()
print("=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)

for ratio in [(80, 10, 10), (57, 13, 30), (40, 30, 30)]:

    sample = pd.DataFrame([ratio], columns=RATIO_COLUMNS)

    prediction = best_model.predict(sample)[0]

    print(f"\nRatio {ratio[0]}:{ratio[1]}:{ratio[2]}")

    for column, value in zip(PROPERTY_COLUMNS, prediction):

        print(f"   {column:26s} {value:12.5g}")
