import pandas as pd


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_excel("Hybrid_Transformer_Oil_Dataset.xlsx")

print("Dataset Loaded Successfully!")

print("\nTotal Samples :", len(df))


# ============================================================
# CREATE OIL RATIO COLUMN
# ============================================================

df["Oil_Ratio"] = (
    df["Mineral_Oil_%"].astype(str)
    + ":"
    + df["Olive_Oil_%"].astype(str)
    + ":"
    + df["Rice_Bran_Oil_%"].astype(str)
)


# ============================================================
# ANALYZE EACH OIL RATIO
# ============================================================

ratio_analysis = (
    df.groupby("Oil_Ratio")
    .agg(
        Number_of_Samples=("Performance_Score", "count"),
        Average_Performance_Score=("Performance_Score", "mean"),
        Maximum_Performance_Score=("Performance_Score", "max"),
        Minimum_Performance_Score=("Performance_Score", "min")
    )
    .reset_index()
)


# ============================================================
# ROUND VALUES
# ============================================================

ratio_analysis[
    [
        "Average_Performance_Score",
        "Maximum_Performance_Score",
        "Minimum_Performance_Score"
    ]
] = ratio_analysis[
    [
        "Average_Performance_Score",
        "Maximum_Performance_Score",
        "Minimum_Performance_Score"
    ]
].round(2)


# ============================================================
# SORT BY AVERAGE PERFORMANCE
# ============================================================

ratio_analysis = ratio_analysis.sort_values(
    by="Average_Performance_Score",
    ascending=False
)


# ============================================================
# DISPLAY TOP 20 RATIOS
# ============================================================

print("\n" + "=" * 80)
print("TOP 20 OIL RATIOS BY AVERAGE PERFORMANCE SCORE")
print("=" * 80)

print(
    ratio_analysis.head(20).to_string(
        index=False
    )
)


# ============================================================
# BEST OIL RATIO
# ============================================================

best_ratio = ratio_analysis.iloc[0]


print("\n" + "=" * 80)
print("BEST OIL RATIO")
print("=" * 80)

print(
    "Oil Ratio              :",
    best_ratio["Oil_Ratio"]
)

print(
    "Number of Samples      :",
    int(best_ratio["Number_of_Samples"])
)

print(
    "Average Performance    :",
    best_ratio["Average_Performance_Score"]
)

print(
    "Maximum Performance    :",
    best_ratio["Maximum_Performance_Score"]
)

print(
    "Minimum Performance    :",
    best_ratio["Minimum_Performance_Score"]
)


# ============================================================
# SAVE COMPLETE ANALYSIS
# ============================================================

ratio_analysis.to_excel(
    "Oil_Ratio_Performance_Analysis.xlsx",
    index=False
)

print("\nComplete ratio analysis saved successfully!")

print(
    "File : Oil_Ratio_Performance_Analysis.xlsx"
)