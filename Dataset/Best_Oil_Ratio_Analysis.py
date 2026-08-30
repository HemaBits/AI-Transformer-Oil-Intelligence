import pandas as pd


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_excel("Hybrid_Transformer_Oil_Dataset.xlsx")

print("Dataset Loaded Successfully!")
print("Total Samples :", len(df))


# ============================================================
# CREATE OIL RATIO
# ============================================================

df["Oil_Ratio"] = (
    df["Mineral_Oil_%"].astype(str)
    + ":"
    + df["Olive_Oil_%"].astype(str)
    + ":"
    + df["Rice_Bran_Oil_%"].astype(str)
)


# ============================================================
# ANALYZE RATIOS
# ============================================================

ratio_analysis = (
    df.groupby("Oil_Ratio")
    .agg(
        Number_of_Samples=("Performance_Score", "count"),
        Average_Score=("Performance_Score", "mean"),
        Std_Deviation=("Performance_Score", "std"),
        Maximum_Score=("Performance_Score", "max"),
        Minimum_Score=("Performance_Score", "min")
    )
    .reset_index()
)


# ============================================================
# MINIMUM SAMPLE REQUIREMENT
# ============================================================

MINIMUM_SAMPLES = 5

filtered = ratio_analysis[
    ratio_analysis["Number_of_Samples"] >= MINIMUM_SAMPLES
].copy()


print("\n" + "=" * 80)
print("RATIO ANALYSIS")
print("=" * 80)

print(
    "Minimum samples required per ratio :",
    MINIMUM_SAMPLES
)

print(
    "Total ratios in dataset             :",
    len(ratio_analysis)
)

print(
    "Ratios with sufficient samples      :",
    len(filtered)
)


# ============================================================
# ROUND VALUES
# ============================================================

filtered["Average_Score"] = filtered["Average_Score"].round(2)
filtered["Std_Deviation"] = filtered["Std_Deviation"].round(2)
filtered["Maximum_Score"] = filtered["Maximum_Score"].round(2)
filtered["Minimum_Score"] = filtered["Minimum_Score"].round(2)


# ============================================================
# RANK BY AVERAGE PERFORMANCE
# ============================================================

filtered = filtered.sort_values(
    by="Average_Score",
    ascending=False
)


# ============================================================
# TOP 20
# ============================================================

print("\n" + "=" * 80)
print("TOP 20 SUPPORTED OIL RATIOS")
print("=" * 80)

print(
    filtered.head(20).to_string(index=False)
)


# ============================================================
# BEST SUPPORTED RATIO
# ============================================================

best = filtered.iloc[0]

print("\n" + "=" * 80)
print("BEST SUPPORTED OIL RATIO")
print("=" * 80)

print("Oil Ratio           :", best["Oil_Ratio"])
print("Number of Samples   :", int(best["Number_of_Samples"]))
print("Average Score       :", best["Average_Score"])
print("Standard Deviation  :", best["Std_Deviation"])
print("Maximum Score       :", best["Maximum_Score"])
print("Minimum Score       :", best["Minimum_Score"])


# ============================================================
# SAVE RESULTS
# ============================================================

filtered.to_excel(
    "Best_Oil_Ratio_Analysis.xlsx",
    index=False
)

print("\nAnalysis saved successfully!")
print("File : Best_Oil_Ratio_Analysis.xlsx")