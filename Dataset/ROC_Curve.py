import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import roc_curve, auc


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

print("\nClasses:")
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


# ============================================================
# FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ============================================================
# CREATE MODELS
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
        probability=True,
        random_state=42
    )
}


# ============================================================
# MULTICLASS ROC PREPARATION
# ============================================================

number_of_classes = len(encoder.classes_)

y_test_binary = label_binarize(
    y_test,
    classes=range(number_of_classes)
)


# ============================================================
# ROC GRAPH
# ============================================================

plt.figure(figsize=(10, 7))


for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    # Probability for each class
    y_probability = model.predict_proba(X_test)

    # Calculate ROC for each class
    fpr = {}
    tpr = {}

    for i in range(number_of_classes):

        fpr[i], tpr[i], _ = roc_curve(
            y_test_binary[:, i],
            y_probability[:, i]
        )

    # Calculate macro-average ROC
    all_fpr = sorted(
        set(
            value
            for i in range(number_of_classes)
            for value in fpr[i]
        )
    )

    mean_tpr = []

    for x in all_fpr:

        values = []

        for i in range(number_of_classes):

            values.append(
                max(
                    [
                        tpr[i][j]
                        for j in range(len(fpr[i]))
                        if fpr[i][j] <= x
                    ],
                    default=0
                )
            )

        mean_tpr.append(
            sum(values) / number_of_classes
        )

    macro_auc = auc(
        all_fpr,
        mean_tpr
    )

    print(
        f"{name} Macro AUC : {macro_auc:.4f}"
    )

    plt.plot(
        all_fpr,
        mean_tpr,
        linewidth=2,
        label=f"{name} (AUC = {macro_auc:.4f})"
    )


# ============================================================
# RANDOM CLASSIFIER LINE
# ============================================================

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)


# ============================================================
# GRAPH DETAILS
# ============================================================

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title(
    "Multiclass ROC Curve Comparison"
)

plt.xlim(0, 1)

plt.ylim(0, 1.05)

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.legend(
    loc="lower right"
)

plt.tight_layout()


# ============================================================
# SAVE GRAPH
# ============================================================

plt.savefig(
    "ROC_Curve_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nROC Curve saved successfully!")