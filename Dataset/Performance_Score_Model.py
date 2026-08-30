import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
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

y = df["Performance_Score"]

print("\nTarget: Performance_Score")
print("Minimum Score :", y.min())
print("Maximum Score :", y.max())
print("Average Score :", round(y.mean(), 4))


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))


# ============================================================
# MODEL EVALUATION FUNCTION
# ============================================================

results = []


def evaluate_model(model, model_name):

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    r2 = r2_score(
        y_test,
        prediction
    )

    mae = mean_absolute_error(
        y_test,
        prediction
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            prediction
        )
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print(f"R² Score : {r2:.4f}")
    print(f"MAE      : {mae:.4f}")
    print(f"RMSE     : {rmse:.4f}")

    results.append([
        model_name,
        r2,
        mae,
        rmse
    ])

    return model


# ============================================================
# 1. LINEAR REGRESSION
# ============================================================

linear_model = evaluate_model(
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Linear Regression"
)


# ============================================================
# 2. DECISION TREE REGRESSION
# ============================================================

decision_tree_model = evaluate_model(
    DecisionTreeRegressor(
        random_state=42
    ),
    "Decision Tree Regression"
)


# ============================================================
# 3. RANDOM FOREST REGRESSION
# ============================================================

random_forest_model = evaluate_model(
    RandomForestRegressor(
        n_estimators=300,
        random_state=42
    ),
    "Random Forest Regression"
)


# ============================================================
# 4. SUPPORT VECTOR REGRESSION
# ============================================================

svr_model = evaluate_model(
    Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(
            kernel="rbf"
        ))
    ]),
    "Support Vector Regression (SVR)"
)


# ============================================================
# MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "R2 Score",
        "MAE",
        "RMSE"
    ]
)

comparison = comparison.round(4)


print("\n" + "=" * 80)
print("PERFORMANCE SCORE MODEL COMPARISON")
print("=" * 80)

print(
    comparison.to_string(
        index=False
    )
)


# ============================================================
# SELECT BEST MODEL
# ============================================================

best_index = comparison["R2 Score"].idxmax()

best_model_name = comparison.loc[
    best_index,
    "Model"
]

best_r2 = comparison.loc[
    best_index,
    "R2 Score"
]

print("\n" + "=" * 80)
print("BEST PERFORMANCE SCORE MODEL")
print("=" * 80)

print("Best Model :", best_model_name)
print("R² Score   :", best_r2)


# ============================================================
# SAVE ALL MODELS
# ============================================================

joblib.dump(
    linear_model,
    "Linear_Regression_Performance.pkl"
)

joblib.dump(
    decision_tree_model,
    "Decision_Tree_Performance.pkl"
)

joblib.dump(
    random_forest_model,
    "Random_Forest_Performance.pkl"
)

joblib.dump(
    svr_model,
    "SVR_Performance.pkl"
)


print("\nAll four regression models saved successfully!")


# ============================================================
# SAVE COMPARISON TABLE
# ============================================================

comparison.to_csv(
    "Performance_Model_Comparison.csv",
    index=False
)

print(
    "Performance comparison saved as:"
    " Performance_Model_Comparison.csv"
)


