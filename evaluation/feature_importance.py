# =========================================================
# File: evaluation/feature_importance.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# =========================================================
# Import XGBoost
# =========================================================

try:

    import xgboost

except ImportError:

    print("\n========================================")
    print(" XGBoost Not Installed ")
    print("========================================")

    print("\nInstall xgboost using:")

    print("\npip install xgboost")

    raise SystemExit


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

MODEL_DIR = (

    PROJECT_ROOT
    / "models"
)

PROCESSED_DATA_DIR = (

    PROJECT_ROOT
    / "dataset"
    / "processed"
)

GRAPH_DIR = (

    PROJECT_ROOT
    / "graphs"
)

INPUT_FILE = (

    PROCESSED_DATA_DIR
    / "normalized_clv_dataset.csv"
)

RF_MODEL_FILE = (

    MODEL_DIR
    / "random_forest_clv_model.pkl"
)

XGB_MODEL_FILE = (

    MODEL_DIR
    / "xgboost_clv_model.pkl"
)


# =========================================================
# Create Graph Directory
# =========================================================

GRAPH_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Start Feature Importance Analysis
# =========================================================

print("\n========================================")
print(" Feature Importance Analysis ")
print("========================================")


# =========================================================
# Validate Required Files
# =========================================================

required_files = [

    INPUT_FILE,

    RF_MODEL_FILE,

    XGB_MODEL_FILE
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

    print("\nRun required training scripts first.")

    raise SystemExit


# =========================================================
# Load Dataset
# =========================================================

try:

    df = pd.read_csv(

        INPUT_FILE
    )

except Exception as error:

    print("\nERROR while loading dataset:")
    print(error)

    raise SystemExit


# =========================================================
# Dataset Overview
# =========================================================

print("\n========================================")
print(" Dataset Overview ")
print("========================================")

print(f"\nDataset Shape:")
print(df.shape)


# =========================================================
# Define Feature Columns
# =========================================================

EXCLUDED_COLUMNS = [

    "CustomerID",

    "future_clv",

    "log_future_clv",

    "clv_segment",

    "clv_segment_encoded"
]

feature_columns = [

    column
    for column in df.columns
    if column not in EXCLUDED_COLUMNS
]


# =========================================================
# Load Models
# =========================================================

print("\n========================================")
print(" Loading Models ")
print("========================================")

try:

    rf_model = joblib.load(

        RF_MODEL_FILE
    )

    xgb_model = joblib.load(

        XGB_MODEL_FILE
    )

    print("\nModels loaded successfully.")

except Exception as error:

    print("\nERROR while loading models:")
    print(error)

    raise SystemExit


# =========================================================
# Random Forest Feature Importance
# =========================================================

print("\n========================================")
print(" Random Forest Feature Importance ")
print("========================================")

rf_importance_df = pd.DataFrame({

    "Feature": feature_columns,

    "Importance": rf_model.feature_importances_
})

rf_importance_df.sort_values(

    by="Importance",

    ascending=False,

    inplace=True
)

print(

    rf_importance_df.head(10)
)


# =========================================================
# Save Random Forest Importance
# =========================================================

RF_IMPORTANCE_FILE = (

    PROCESSED_DATA_DIR
    / "random_forest_feature_importance.csv"
)

rf_importance_df.to_csv(

    RF_IMPORTANCE_FILE,

    index=False
)


# =========================================================
# XGBoost Feature Importance
# =========================================================

print("\n========================================")
print(" XGBoost Feature Importance ")
print("========================================")

xgb_importance_df = pd.DataFrame({

    "Feature": feature_columns,

    "Importance": xgb_model.feature_importances_
})

xgb_importance_df.sort_values(

    by="Importance",

    ascending=False,

    inplace=True
)

print(

    xgb_importance_df.head(10)
)


# =========================================================
# Save XGBoost Importance
# =========================================================

XGB_IMPORTANCE_FILE = (

    PROCESSED_DATA_DIR
    / "xgboost_feature_importance.csv"
)

xgb_importance_df.to_csv(

    XGB_IMPORTANCE_FILE,

    index=False
)


# =========================================================
# Plot Random Forest Feature Importance
# =========================================================

print("\n========================================")
print(" Generating Random Forest Graph ")
print("========================================")

plt.figure(

    figsize=(12, 8)
)

top_rf = rf_importance_df.head(15)

plt.barh(

    top_rf["Feature"],

    top_rf["Importance"]
)

plt.xlabel(

    "Importance Score"
)

plt.ylabel(

    "Features"
)

plt.title(

    "Random Forest Feature Importance"
)

plt.gca().invert_yaxis()

RF_GRAPH = (

    GRAPH_DIR
    / "random_forest_feature_importance.png"
)

plt.tight_layout()

plt.savefig(

    RF_GRAPH
)

plt.close()


# =========================================================
# Plot XGBoost Feature Importance
# =========================================================

print("\n========================================")
print(" Generating XGBoost Graph ")
print("========================================")

plt.figure(

    figsize=(12, 8)
)

top_xgb = xgb_importance_df.head(15)

plt.barh(

    top_xgb["Feature"],

    top_xgb["Importance"]
)

plt.xlabel(

    "Importance Score"
)

plt.ylabel(

    "Features"
)

plt.title(

    "XGBoost Feature Importance"
)

plt.gca().invert_yaxis()

XGB_GRAPH = (

    GRAPH_DIR
    / "xgboost_feature_importance.png"
)

plt.tight_layout()

plt.savefig(

    XGB_GRAPH
)

plt.close()


# =========================================================
# Create Combined Feature Importance
# =========================================================

print("\n========================================")
print(" Creating Combined Feature Ranking ")
print("========================================")

combined_df = rf_importance_df.merge(

    xgb_importance_df,

    on="Feature",

    suffixes=("_RF", "_XGB")
)

combined_df["Average_Importance"] = (

    combined_df["Importance_RF"]
    +
    combined_df["Importance_XGB"]

) / 2

combined_df.sort_values(

    by="Average_Importance",

    ascending=False,

    inplace=True
)

COMBINED_FILE = (

    PROCESSED_DATA_DIR
    / "combined_feature_importance.csv"
)

combined_df.to_csv(

    COMBINED_FILE,

    index=False
)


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
# Save Summary Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "feature_importance_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Feature Importance Report\n"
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

    RF_IMPORTANCE_FILE,

    XGB_IMPORTANCE_FILE,

    COMBINED_FILE,

    RF_GRAPH,

    XGB_GRAPH,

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
print(" Feature Importance Analysis Completed ")
print("========================================")

print("\nGenerated Files:")

print("- dataset/processed/random_forest_feature_importance.csv")

print("- dataset/processed/xgboost_feature_importance.csv")

print("- dataset/processed/combined_feature_importance.csv")

print("- dataset/processed/feature_importance_report.txt")

print("- graphs/random_forest_feature_importance.png")

print("- graphs/xgboost_feature_importance.png")

print("\nNext Step:")

print("python inference/predict_clv.py")

print("\nPipeline Completed Successfully!")
