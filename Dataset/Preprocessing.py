import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_excel("Hybrid_Transformer_Oil_Dataset.xlsx")

print("Dataset Loaded Successfully!")
print(df.head())

print("\n" + "="*60)
print("DATASET SHAPE")
print("="*60)

print(df.shape)

df = df.drop(columns=["Sample_ID"])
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

y = df["Grade"]

encoder = LabelEncoder()

y = encoder.fit_transform(y)

print("\nEncoded Classes:")
print(encoder.classes_)

print("\n" + "=" * 60)
print("TRAIN-TEST SPLIT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

print("\n" + "=" * 60)
print("FEATURE SCALING")
print("=" * 60)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Feature Scaling Completed Successfully!")

print("\n" + "=" * 60)
print("FINAL DATA SHAPES")
print("=" * 60)

print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test  :", y_test.shape)

