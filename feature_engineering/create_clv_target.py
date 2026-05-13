# =========================================================
# File: feature_engineering/create_clv_target.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np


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

FEATURE_FILE = (

    PROCESSED_DATA_DIR
    / "behavior_features.csv"
)

TARGET_FILE = (

    PROCESSED_DATA_DIR
    / "clv_targets.csv"
)

OUTPUT_FILE = (

    PROCESSED_DATA_DIR
    / "final_clv_dataset.csv"
)


# =========================================================
# Start CLV Target Creation
# =========================================================

print("\n========================================")
print(" Creating Final CLV Dataset ")
print("========================================")


# =========================================================
# Validate Input Files
# =========================================================

if not FEATURE_FILE.exists():

    print("\nERROR: behavior_features.csv not found.")

    print("\nRun:")
    print(
        "python feature_engineering/create_behavior_features.py"
    )

    raise SystemExit


if not TARGET_FILE.exists():

    print("\nERROR: clv_targets.csv not found.")

    print("\nRun:")
    print(
        "python data_processing/create_prediction_window.py"
    )

    raise SystemExit


# =========================================================
# Load Datasets
# =========================================================

try:

    feature_df = pd.read_csv(

        FEATURE_FILE
    )

    target_df = pd.read_csv(

        TARGET_FILE
    )

except Exception as error:

    print("\nERROR while loading datasets:")
    print(error)

    raise SystemExit


# =========================================================
# Dataset Overview
# =========================================================

print("\n========================================")
print(" Dataset Overview ")
print("========================================")

print(f"\nFeature Dataset Shape:")
print(feature_df.shape)

print(f"\nTarget Dataset Shape:")
print(target_df.shape)


# =========================================================
# Merge Features and Targets
# =========================================================

print("\n========================================")
print(" Merging Features and CLV Targets ")
print("========================================")

clv_df = (

    feature_df.merge(

        target_df,

        on="CustomerID",

        how="left"
    )
)


# =========================================================
# Fill Missing CLV Values
# =========================================================

print("\n========================================")
print(" Filling Missing CLV Values ")
print("========================================")

missing_targets = (

    clv_df["future_clv"]
    .isnull()
    .sum()
)

print(f"\nMissing Target Values:")
print(missing_targets)

clv_df["future_clv"].fillna(

    0,

    inplace=True
)

clv_df["log_future_clv"].fillna(

    0,

    inplace=True
)


# =========================================================
# Create CLV Segments
# =========================================================

print("\n========================================")
print(" Creating CLV Segments ")
print("========================================")

clv_df["clv_segment"] = pd.qcut(

    clv_df["future_clv"],

    q=4,

    labels=[

        "Low",

        "Medium",

        "High",

        "Premium"
    ],

    duplicates="drop"
)


# =========================================================
# Encode CLV Segments
# =========================================================

segment_mapping = {

    "Low": 0,

    "Medium": 1,

    "High": 2,

    "Premium": 3
}

clv_df["clv_segment_encoded"] = (

    clv_df["clv_segment"]
    .map(segment_mapping)
)


# =========================================================
# Create High Value Customer Flag
# =========================================================

print("\n========================================")
print(" Creating High Value Customer Flag ")
print("========================================")

high_value_threshold = (

    clv_df["future_clv"]
    .quantile(0.75)
)

clv_df["is_high_value_customer"] = np.where(

    clv_df["future_clv"]
    >= high_value_threshold,

    1,

    0
)

print(f"\nHigh Value Threshold:")
print(round(high_value_threshold, 2))


# =========================================================
# Remove Infinite Values
# =========================================================

print("\n========================================")
print(" Removing Infinite Values ")
print("========================================")

# ---------------------------------------------------------
# Replace Infinite Values
# ---------------------------------------------------------

clv_df.replace(

    [np.inf, -np.inf],

    np.nan,

    inplace=True
)

# ---------------------------------------------------------
# Fill Numeric Columns
# ---------------------------------------------------------

numeric_columns = clv_df.select_dtypes(

    include=[np.number]

).columns

clv_df[numeric_columns] = clv_df[

    numeric_columns

].fillna(0)

# ---------------------------------------------------------
# Fill Categorical Columns
# ---------------------------------------------------------

categorical_columns = clv_df.select_dtypes(

    include=["category", "object"]

).columns

for column in categorical_columns:

    # -----------------------------------------------------
    # Handle Pandas Categorical Columns
    # -----------------------------------------------------

    if str(clv_df[column].dtype) == "category":

        clv_df[column] = (

            clv_df[column]
            .cat.add_categories(["Unknown"])
        )

    # -----------------------------------------------------
    # Fill Missing Values
    # -----------------------------------------------------

    clv_df[column] = clv_df[column].fillna(

        "Unknown"
    )


# =========================================================
# Sort Dataset
# =========================================================

clv_df.sort_values(

    by="CustomerID",

    inplace=True
)


# =========================================================
# Reset Index
# =========================================================

clv_df.reset_index(

    drop=True,

    inplace=True
)


# =========================================================
# Dataset Summary
# =========================================================

print("\n========================================")
print(" Final CLV Dataset Summary ")
print("========================================")

print(f"\nDataset Shape:")
print(clv_df.shape)

print(f"\nTotal Customers:")
print(clv_df["CustomerID"].nunique())

print(f"\nAverage Future CLV:")
print(round(clv_df["future_clv"].mean(), 2))

print(f"\nMaximum Future CLV:")
print(round(clv_df["future_clv"].max(), 2))

print(f"\nHigh Value Customers:")
print(clv_df["is_high_value_customer"].sum())


# =========================================================
# CLV Segment Distribution
# =========================================================

print("\n========================================")
print(" CLV Segment Distribution ")
print("========================================")

print(

    clv_df["clv_segment"]
    .value_counts()
)


# =========================================================
# Preview Final Dataset
# =========================================================

print("\n========================================")
print(" Sample Final CLV Dataset ")
print("========================================")

print(clv_df.head())


# =========================================================
# Save Final CLV Dataset
# =========================================================

try:

    clv_df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Final CLV Dataset Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving final CLV dataset:")
    print(error)

    raise SystemExit


# =========================================================
# Verify Output File
# =========================================================

if OUTPUT_FILE.exists():

    print("\n========================================")
    print(" OUTPUT FILE VERIFIED ")
    print("========================================")

    print(f"\nFile Exists:")
    print(OUTPUT_FILE)

else:

    print("\nERROR: final_clv_dataset.csv was NOT created.")

    raise SystemExit


# =========================================================
# Save CLV Summary Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "clv_dataset_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Final CLV Dataset Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Dataset Shape: "
        f"{clv_df.shape}\n"
    )

    file.write(
        f"Total Customers: "
        f"{clv_df['CustomerID'].nunique()}\n"
    )

    file.write(
        f"Average Future CLV: "
        f"{round(clv_df['future_clv'].mean(), 2)}\n"
    )

    file.write(
        f"Maximum Future CLV: "
        f"{round(clv_df['future_clv'].max(), 2)}\n"
    )

    file.write(
        f"High Value Customers: "
        f"{clv_df['is_high_value_customer'].sum()}\n"
    )


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" CLV Target Creation Completed ")
print("========================================")

print("\nGenerated Files:")
print("- dataset/processed/final_clv_dataset.csv")
print("- dataset/processed/clv_dataset_report.txt")

print("\nNext Step:")
print("python training/train_random_forest.py")

print("\nPipeline Completed Successfully!")
