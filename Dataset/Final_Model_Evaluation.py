import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from sklearn.preprocessing import label_binarize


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
# TUNED SVM
# ============================================================

svm_pipeline = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),

    (
        "model",
        SVC(
            C=100,
            gamma="scale",
            kernel="linear",
            probability=True,
            random_state=42
        )
    )
])


# ============================================================
# TRAIN FINAL SVM
# ============================================================

svm_pipeline.fit(
    X_train,
    y_train
)

print("\nFinal Tuned SVM trained successfully!")


# ============================================================
# PREDICTION
# ============================================================

y_pred = svm_pipeline.predict(X_test)

y_probability = svm_pipeline.predict_proba(X_test)


# ============================================================
# FINAL PERFORMANCE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)


print("\n" + "=" * 70)
print("FINAL TUNED SVM PERFORMANCE")
print("=" * 70)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(cm)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

disp.plot()

plt.title(
    "Confusion Matrix - Tuned SVM"
)

plt.tight_layout()

plt.savefig(
    "Final_SVM_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# MULTICLASS ROC CURVE
# ============================================================

number_of_classes = len(
    encoder.classes_
)

y_test_binary = label_binarize(
    y_test,
    classes=range(number_of_classes)
)


plt.figure(
    figsize=(10, 7)
)


for i in range(number_of_classes):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, i],
        y_probability[:, i]
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{encoder.classes_[i]} (AUC = {roc_auc:.4f})"
    )


# Random classifier line

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)


plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve - Tuned SVM"
)

plt.xlim(
    0,
    1
)

plt.ylim(
    0,
    1.05
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.legend(
    loc="lower right"
)

plt.tight_layout()


plt.savefig(
    "Final_SVM_ROC_Curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# SAVE FINAL MODEL
# ============================================================

joblib.dump(
    svm_pipeline,
    "Final_SVM_Model.pkl"
)

joblib.dump(
    encoder,
    "Final_Label_Encoder.pkl"
)


print("\n" + "=" * 70)
print("FINAL MODEL SAVING")
print("=" * 70)

print("Final SVM model saved successfully!")
print("File : Final_SVM_Model.pkl")

print("Final Label Encoder saved successfully!")
print("File : Final_Label_Encoder.pkl")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL SUMMARY")
print("=" * 70)

print("Model       : Tuned SVM")
print("Kernel      : Linear")
print("C           : 100")
print("Gamma       : scale")

print(f"\nAccuracy    : {accuracy:.4f}")
print(f"Precision   : {precision:.4f}")
print(f"Recall      : {recall:.4f}")
print(f"F1-Score    : {f1:.4f}")

print("\nFinal evaluation completed successfully!")