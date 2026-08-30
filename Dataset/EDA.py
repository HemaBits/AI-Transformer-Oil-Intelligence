import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Load the dataset

df = pd.read_excel("Hybrid_Transformer_Oil_Dataset.xlsx")
print("Dataset loaded successfully.")
print(df.head())

print("\n" + "="*60)
print("DATASET SHAPE")
print("="*60)

rows, columns = df.shape

print(f"Number of Rows    : {rows}")
print(f"Number of Columns : {columns}")

print("\n" + "="*60)
print("DATASET INFORMATION")
print("="*60)

df.info()

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)

print(df.describe())
print("\n" + "=" * 60)
print("OIL COMPOSITION VALIDATION")
print("=" * 60)

df["Total_Oil_%"] = (
    df["Mineral_Oil_%"] +
    df["Olive_Oil_%"] +
    df["Rice_Bran_Oil_%"]
)

if (df["Total_Oil_%"] == 100).all():
    print("PASS: All oil compositions sum to 100%.")
else:
    print("FAIL: Some oil compositions do not sum to 100%.")

print("\nUnique Total Oil Percentage Values:")
print(df["Total_Oil_%"].unique())

print("\n" + "=" * 60)
print("FLASH POINT VS FIRE POINT VALIDATION")
print("=" * 60)

invalid_rows = df[df["Fire_Point_C"] <= df["Flash_Point_C"]]

if invalid_rows.empty:
    print("PASS: Fire Point is greater than Flash Point for all samples.")
else:
    print(f"FAIL: {len(invalid_rows)} invalid samples found.")

    print("\nInvalid Samples:")
    print(invalid_rows[["Sample_ID", "Flash_Point_C", "Fire_Point_C"]])

print("\n" + "=" * 60)
print("PERFORMANCE SCORE VALIDATION")
print("=" * 60)

invalid_scores = df[
    (df["Performance_Score"] < 0) |
    (df["Performance_Score"] > 100)
]

if invalid_scores.empty:
    print("PASS: All Performance Scores are within the range 0–100.")
else:
    print(f"FAIL: {len(invalid_scores)} invalid scores found.")
    print(invalid_scores[["Sample_ID", "Performance_Score"]])    


print("\n" + "=" * 60)
print("GRADE VALIDATION")
print("=" * 60)

invalid_grade = df[
    (
        (df["Performance_Score"] >= 90) &
        (df["Grade"] != "Excellent")
    ) |
    (
        (df["Performance_Score"] >= 75) &
        (df["Performance_Score"] < 90) &
        (df["Grade"] != "Good")
    ) |
    (
        (df["Performance_Score"] >= 50) &
        (df["Performance_Score"] < 75) &
        (df["Grade"] != "Average")
    ) |
    (
        (df["Performance_Score"] < 50) &
        (df["Grade"] != "Poor")
    )
]

if invalid_grade.empty:
    print("PASS: All grades match their Performance Score.")
else:
    print(f"FAIL: {len(invalid_grade)} incorrect grades found.")
    print(invalid_grade[["Sample_ID", "Performance_Score", "Grade"]])


print("\n" + "=" * 60)
print("RECOMMENDATION VALIDATION")
print("=" * 60)

invalid_recommendation = df[
    (
        (df["Grade"] == "Excellent") &
        (df["Recommendation"] != "Highly Recommended")
    ) |
    (
        (df["Grade"] == "Good") &
        (df["Recommendation"] != "Recommended")
    ) |
    (
        (df["Grade"] == "Average") &
        (df["Recommendation"] != "Needs Improvement")
    ) |
    (
        (df["Grade"] == "Poor") &
        (df["Recommendation"] != "Not Recommended")
    )
]

if invalid_recommendation.empty:
    print("PASS: All recommendations match their corresponding grades.")
else:
    print(f"FAIL: {len(invalid_recommendation)} incorrect recommendations found.")
    print(invalid_recommendation[["Sample_ID", "Grade", "Recommendation"]])

print("\n" + "=" * 60)
print("MISSING VALUE CHECK")
print("=" * 60)

print(df.isnull().sum())

print("\n" + "=" * 60)
print("DUPLICATE RECORD CHECK")
print("=" * 60)

duplicates = df.duplicated().sum()

print(f"Duplicate Rows : {duplicates}")


print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)

print(df.dtypes)


print("\n" + "=" * 60)
print("NUMERICAL RANGE CHECK")
print("=" * 60)

numeric_columns = [
    "Breakdown_Voltage_kV",
    "Viscosity_cSt",
    "Flash_Point_C",
    "Fire_Point_C",
    "Tan_Delta",
    "Resistivity_Ohm_m",
    "Partial_Discharge_pC",
    "Dielectric_Strength",
    "Capacitance_pF",
    "Performance_Score"
]

for col in numeric_columns:
    print(f"\n{col}")
    print(f"Minimum : {df[col].min()}")
    print(f"Maximum : {df[col].max()}")