import matplotlib.pyplot as plt


# ============================================================
# MODEL PERFORMANCE RESULTS
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

decision_tree = [
    0.9383,
    0.9395,
    0.9383,
    0.9387
]

lda = [
    0.9017,
    0.9004,
    0.9017,
    0.9008
]

random_forest = [
    0.9617,
    0.9626,
    0.9617,
    0.9613
]

svm = [
    0.9667,
    0.9674,
    0.9667,
    0.9664
]


# ============================================================
# CONVERT TO PERCENTAGE
# ============================================================

decision_tree = [x * 100 for x in decision_tree]
lda = [x * 100 for x in lda]
random_forest = [x * 100 for x in random_forest]
svm = [x * 100 for x in svm]


# ============================================================
# CREATE LINE GRAPH
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    metrics,
    decision_tree,
    marker="o",
    linewidth=2,
    label="Decision Tree"
)

plt.plot(
    metrics,
    lda,
    marker="o",
    linewidth=2,
    label="LDA"
)

plt.plot(
    metrics,
    random_forest,
    marker="o",
    linewidth=2,
    label="Random Forest"
)

plt.plot(
    metrics,
    svm,
    marker="o",
    linewidth=2,
    label="SVM"
)


# ============================================================
# GRAPH DETAILS
# ============================================================

plt.title("Performance Comparison of Machine Learning Models")

plt.xlabel("Performance Metrics")

plt.ylabel("Performance (%)")

plt.ylim(85, 100)

plt.grid(True, linestyle="--", alpha=0.5)

plt.legend()

plt.tight_layout()


# ============================================================
# SAVE GRAPH
# ============================================================

plt.savefig(
    "Model_Performance_Comparison_LineGraph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Line graph generated successfully!")
print("Saved as: Model_Performance_Comparison_LineGraph.png")

