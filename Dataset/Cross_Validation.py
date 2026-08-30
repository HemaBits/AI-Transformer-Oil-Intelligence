import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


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

y = df["Grade"]


# ============================================================
# LABEL ENCODING
# ============================================================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

print("\nEncoded Classes:")
print(encoder.classes_)


# ============================================================
# STRATIFIED 5-FOLD CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# MODELS
# ============================================================

models = {

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "LDA": LinearDiscriminantAnalysis(),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        random_state=42
    )
}


# ============================================================
# CROSS-VALIDATION
# ============================================================

results = []

print("\n" + "=" * 70)
print("5-FOLD CROSS-VALIDATION")
print("=" * 70)


for name, model in models.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    mean_score = scores.mean()
    std_score = scores.std()

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    print("Fold 1 Accuracy :", round(scores[0], 4))
    print("Fold 2 Accuracy :", round(scores[1], 4))
    print("Fold 3 Accuracy :", round(scores[2], 4))
    print("Fold 4 Accuracy :", round(scores[3], 4))
    print("Fold 5 Accuracy :", round(scores[4], 4))

    print("Mean Accuracy   :", round(mean_score, 4))
    print("Std Deviation   :", round(std_score, 4))

    results.append([
        name,
        mean_score,
        std_score
    ])


# ============================================================
# FINAL COMPARISON
# ============================================================

comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Mean Accuracy",
        "Standard Deviation"
    ]
)

comparison = comparison.sort_values(
    by="Mean Accuracy",
    ascending=False
)

comparison = comparison.round(4)


print("\n" + "=" * 70)
print("CROSS-VALIDATION MODEL COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))


# ============================================================
# BEST MODEL
# ============================================================

best_model = comparison.iloc[0]

print("\n" + "=" * 70)
print("BEST CROSS-VALIDATION MODEL")
print("=" * 70)

print("Model         :", best_model["Model"])
print("Mean Accuracy :", best_model["Mean Accuracy"])
print("Std Deviation :", best_model["Standard Deviation"])