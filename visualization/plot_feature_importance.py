# =========================================================
# File: visualization/plot_feature_importance.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

PROCESSED_DATA_DIR = (

    PROJECT_ROOT
    / "dataset"
    / "processed"
)

GRAPH_DIR = (

    PROJECT_ROOT
    / "graphs"
)


# =========================================================
# Input Files
# =========================================================

RF_IMPORTANCE_FILE = (

    PROCESSED_DATA_DIR
    / "random_forest_feature_importance.csv"
)

XGB_IMPORTANCE_FILE = (

    PROCESSED_DATA_DIR
    / "xgboost_feature_importance.csv"
)

COMBINED_IMPORTANCE_FILE = (

    PROCESSED_DATA_DIR
    / "combined_feature_importance.csv"
)


# =========================================================
# Create Graph Directory
# =========================================================

GRAPH_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Start Visualization
# =========================================================

print("\n========================================")
print(" Feature Importance Visualization ")
print("========================================")


# =========================================================
# Validate Input Files
# =========================================================

required_files = [

    RF_IMPORTANCE_FILE,

    XGB_IMPORTANCE_FILE,

    COMBINED_IMPORTANCE_FILE
]

missing_files = [

    file.name
    for file in required_files
    if not file.exists()
]

if missing_files:

    print("\nERROR: Missing Required Files")

    for file in missing_files:

        print(f"- {file}")

    print("\nRun:")
    print("python evaluation/feature_importance.py")

    raise SystemExit


# =========================================================
# Load Feature Importance Files
# =========================================================

try:

    rf_df = pd.read_csv(

        RF_IMPORTANCE_FILE
    )

    xgb_df = pd.read_csv(

        XGB_IMPORTANCE_FILE
    )

    combined_df = pd.read_csv(

        COMBINED_IMPORTANCE_FILE
    )

except Exception as error:

    print("\nERROR while loading feature files:")
    print(error)

    raise SystemExit


# =========================================================
# Dataset Overview
# =========================================================

print("\n========================================")
print(" Dataset Overview ")
print("========================================")

print(f"\nRandom Forest Features:")
print(rf_df.shape)

print(f"\nXGBoost Features:")
print(xgb_df.shape)

print(f"\nCombined Features:")
print(combined_df.shape)


# =========================================================
# Plot Random Forest Importance
# =========================================================

print("\n========================================")
print(" Plotting Random Forest Importance ")
print("========================================")

top_rf = rf_df.head(15)

plt.figure(

    figsize=(12, 8)
)

sns.barplot(

    x="Importance",

    y="Feature",

    data=top_rf
)

plt.xlabel(

    "Importance Score"
)

plt.ylabel(

    "Features"
)

plt.title(

    "Top Random Forest Feature Importance"
)

RF_GRAPH = (

    GRAPH_DIR
    / "rf_feature_importance_plot.png"
)

plt.tight_layout()

plt.savefig(

    RF_GRAPH
)

plt.close()


# =========================================================
# Plot XGBoost Importance
# =========================================================

print("\n========================================")
print(" Plotting XGBoost Importance ")
print("========================================")

top_xgb = xgb_df.head(15)

plt.figure(

    figsize=(12, 8)
)

sns.barplot(

    x="Importance",

    y="Feature",

    data=top_xgb
)

plt.xlabel(

    "Importance Score"
)

plt.ylabel(

    "Features"
)

plt.title(

    "Top XGBoost Feature Importance"
)

XGB_GRAPH = (

    GRAPH_DIR
    / "xgb_feature_importance_plot.png"
)

plt.tight_layout()

plt.savefig(

    XGB_GRAPH
)

plt.close()


# =========================================================
# Plot Combined Importance
# =========================================================

print("\n========================================")
print(" Plotting Combined Feature Importance ")
print("========================================")

top_combined = combined_df.head(15)

plt.figure(

    figsize=(12, 8)
)

sns.barplot(

    x="Average_Importance",

    y="Feature",

    data=top_combined
)

plt.xlabel(

    "Average Importance Score"
)

plt.ylabel(

    "Features"
)

plt.title(

    "Combined Feature Importance Ranking"
)

COMBINED_GRAPH = (

    GRAPH_DIR
    / "combined_feature_importance_plot.png"
)

plt.tight_layout()

plt.savefig(

    COMBINED_GRAPH
)

plt.close()


# =========================================================
# Create Feature Comparison Graph
# =========================================================

print("\n========================================")
print(" Plotting Feature Comparison ")
print("========================================")

comparison_df = combined_df.head(10)

plt.figure(

    figsize=(14, 8)
)

comparison_df.set_index(

    "Feature"

)[

    ["Importance_RF", "Importance_XGB"]

].plot(

    kind="bar"
)

plt.xlabel(

    "Features"
)

plt.ylabel(

    "Importance Score"
)

plt.title(

    "Random Forest vs XGBoost Feature Importance"
)

plt.xticks(

    rotation=45
)

COMPARISON_GRAPH = (

    GRAPH_DIR
    / "feature_importance_comparison.png"
)

plt.tight_layout()

plt.savefig(

    COMPARISON_GRAPH
)

plt.close()


# =========================================================
# Print Top Features
# =========================================================

print("\n========================================")
print(" Top Combined Features ")
print("========================================")

print(

    combined_df.head(10)
)


# =========================================================
# Save Visualization Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "feature_visualization_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Feature Importance Visualization Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        "Top Combined Features:\n\n"
    )

    file.write(
        combined_df.head(15).to_string(index=False)
    )


# =========================================================
# Verify Generated Files
# =========================================================

verification_files = [

    RF_GRAPH,

    XGB_GRAPH,

    COMBINED_GRAPH,

    COMPARISON_GRAPH,

    REPORT_FILE
]

print("\n========================================")
print(" Verifying Generated Files ")
print("========================================")

for file in verification_files:

    if file.exists():

        print(f"\nVerified: {file.name}")

    else:

        print(f"\nERROR: Missing File -> {file.name}")


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Feature Importance Visualization Completed ")
print("========================================")

print("\nGenerated Files:")

print("- graphs/rf_feature_importance_plot.png")

print("- graphs/xgb_feature_importance_plot.png")

print("- graphs/combined_feature_importance_plot.png")

print("- graphs/feature_importance_comparison.png")

print("- dataset/processed/feature_visualization_report.txt")

print("\nNext Step:")

print("python visualization/plot_clv_distribution.py")

print("\nPipeline Completed Successfully!")
