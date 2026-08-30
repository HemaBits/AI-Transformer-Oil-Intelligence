import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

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
# DROP SAMPLE ID
# ============================================================

df = df.drop(columns=["Sample_ID"])


# ============================================================
# FEATURES
# ============================================================

X = df[
    [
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
]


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
# FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Completed Successfully!")


# ============================================================
# MODEL EVALUATION FUNCTION
# ============================================================

results = []


def evaluate_model(model, model_name):

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    precision = precision_score(
        y_test,
        prediction,
        average="weighted"
    )

    recall = recall_score(
        y_test,
        prediction,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        prediction,
        average="weighted"
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")

    results.append([
        model_name,
        accuracy,
        precision,
        recall,
        f1
    ])


# ============================================================
# DECISION TREE
# ============================================================

evaluate_model(
    DecisionTreeClassifier(
        random_state=42
    ),
    "Decision Tree"
)


# ============================================================
# LINEAR DISCRIMINANT ANALYSIS
# ============================================================

evaluate_model(
    LinearDiscriminantAnalysis(),
    "Linear Discriminant Analysis (LDA)"
)


# ============================================================
# RANDOM FOREST
# ============================================================

evaluate_model(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    "Random Forest"
)


# ============================================================
# SUPPORT VECTOR MACHINE
# ============================================================

svm = SVC(
    kernel="rbf",
    probability=True,
    random_state=42
)

svm.fit(X_train, y_train)

svm_prediction = svm.predict(X_test)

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

print("\n" + "=" * 60)
print("Support Vector Machine (SVM)")
print("=" * 60)

print(f"Accuracy  : {svm_accuracy:.4f}")
print(f"Precision : {svm_precision:.4f}")
print(f"Recall    : {svm_recall:.4f}")
print(f"F1-Score  : {svm_f1:.4f}")


# Add SVM to results
results.append([
    "Support Vector Machine (SVM)",
    svm_accuracy,
    svm_precision,
    svm_recall,
    svm_f1
])


# ============================================================
# MODEL COMPARISON TABLE
# ============================================================

comparison = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]
)

comparison = comparison.round(4)

print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

print(comparison)


# ============================================================
# SAVE BEST MODEL
# ============================================================

joblib.dump(
    svm,
    "SVM_Model.pkl"
)

joblib.dump(
    scaler,
    "Scaler.pkl"
)

joblib.dump(
    encoder,
    "Label_Encoder.pkl"
)


print("\n" + "=" * 60)
print("BEST MODEL SAVING")
print("=" * 60)

print("SVM model saved successfully!")
print("Scaler saved successfully!")
print("Label Encoder saved successfully!")