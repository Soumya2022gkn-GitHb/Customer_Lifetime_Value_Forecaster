# =========================================================
# File: feature_engineering/normalize_features.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler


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

MODEL_DIR = (

    PROJECT_ROOT
    / "models"
)

INPUT_FILE = (

    PROCESSED_DATA_DIR
    / "final_clv_dataset.csv"
)

OUTPUT_FILE = (

    PROCESSED_DATA_DIR
    / "normalized_clv_dataset.csv"
)

SCALER_FILE = (

    MODEL_DIR
    / "feature_scaler.pkl"
)


# =========================================================
# Create Model Directory
# =========================================================

MODEL_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Start Feature Normalization
# =========================================================

print("\n========================================")
print(" Normalizing CLV Features ")
print("========================================")

print(f"\nInput Dataset:")
print(INPUT_FILE)


# =========================================================
# Validate Input File
# =========================================================

if not INPUT_FILE.exists():

    print("\nERROR: final_clv_dataset.csv not found.")

    print("\nRun:")
    print(
        "python feature_engineering/create_clv_target.py"
    )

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

print(f"\nColumns:")
print(df.columns.tolist())


# =========================================================
# Remove Infinite Values
# =========================================================

print("\n========================================")
print(" Cleaning Infinite Values ")
print("========================================")

df.replace(

    [np.inf, -np.inf],

    np.nan,

    inplace=True
)


# =========================================================
# Fill Missing Numeric Values
# =========================================================

numeric_columns = df.select_dtypes(

    include=[np.number]

).columns

df[numeric_columns] = df[

    numeric_columns

].fillna(0)


# =========================================================
# Select Features for Normalization
# =========================================================

print("\n========================================")
print(" Selecting Features ")
print("========================================")

EXCLUDED_COLUMNS = [

    "CustomerID",

    "future_clv",

    "log_future_clv",

    "clv_segment",

    "clv_segment_encoded",

    "is_high_value_customer"
]

feature_columns = [

    column
    for column in df.columns
    if column not in EXCLUDED_COLUMNS
]


print(f"\nSelected Feature Count:")
print(len(feature_columns))

print(f"\nSelected Features:")
print(feature_columns)


# =========================================================
# Initialize Standard Scaler
# =========================================================

print("\n========================================")
print(" Applying Feature Scaling ")
print("========================================")

scaler = StandardScaler()


# =========================================================
# Normalize Features
# =========================================================

scaled_features = scaler.fit_transform(

    df[feature_columns]
)


# =========================================================
# Create Scaled Feature DataFrame
# =========================================================

scaled_df = pd.DataFrame(

    scaled_features,

    columns=feature_columns
)


# =========================================================
# Add Excluded Columns Back
# =========================================================

for column in EXCLUDED_COLUMNS:

    scaled_df[column] = df[column].values


# =========================================================
# Reorder Columns
# =========================================================

final_columns = (

    ["CustomerID"]
    +
    feature_columns
    +
    [

        "future_clv",

        "log_future_clv",

        "clv_segment",

        "clv_segment_encoded",

        "is_high_value_customer"
    ]
)

scaled_df = scaled_df[final_columns]


# =========================================================
# Dataset Summary
# =========================================================

print("\n========================================")
print(" Normalized Dataset Summary ")
print("========================================")

print(f"\nDataset Shape:")
print(scaled_df.shape)

print(f"\nTotal Customers:")
print(scaled_df["CustomerID"].nunique())

print(f"\nFeature Mean (Approx):")
print(

    round(

        scaled_df[feature_columns]
        .mean()
        .mean(),

        4
    )
)

print(f"\nFeature Std (Approx):")
print(

    round(

        scaled_df[feature_columns]
        .std()
        .mean(),

        4
    )
)


# =========================================================
# Preview Dataset
# =========================================================

print("\n========================================")
print(" Sample Normalized Dataset ")
print("========================================")

print(scaled_df.head())


# =========================================================
# Save Normalized Dataset
# =========================================================

try:

    scaled_df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Normalized Dataset Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving normalized dataset:")
    print(error)

    raise SystemExit


# =========================================================
# Save Feature Scaler
# =========================================================

try:

    joblib.dump(

        scaler,

        SCALER_FILE
    )

    print("\n========================================")
    print(" Feature Scaler Saved Successfully ")
    print("========================================")

    print(f"\nSaved Scaler:")
    print(SCALER_FILE)

except Exception as error:

    print("\nERROR while saving scaler:")
    print(error)

    raise SystemExit


# =========================================================
# Verify Output Files
# =========================================================

if OUTPUT_FILE.exists():

    print("\nNormalized dataset verified.")

else:

    print("\nERROR: normalized_clv_dataset.csv was NOT created.")

    raise SystemExit


if SCALER_FILE.exists():

    print("Feature scaler verified.")

else:

    print("\nERROR: feature_scaler.pkl was NOT created.")

    raise SystemExit


# =========================================================
# Save Normalization Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "normalization_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Feature Normalization Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Dataset Shape: "
        f"{scaled_df.shape}\n"
    )

    file.write(
        f"Feature Count: "
        f"{len(feature_columns)}\n"
    )

    file.write(
        f"Scaler Type: "
        f"StandardScaler\n"
    )

    file.write(
        f"Normalized Feature Mean: "
        f"{round(scaled_df[feature_columns].mean().mean(), 4)}\n"
    )

    file.write(
        f"Normalized Feature Std: "
        f"{round(scaled_df[feature_columns].std().mean(), 4)}\n"
    )


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Feature Normalization Completed ")
print("========================================")

print("\nGenerated Files:")
print("- dataset/processed/normalized_clv_dataset.csv")
print("- dataset/processed/normalization_report.txt")
print("- models/feature_scaler.pkl")

print("\nNext Step:")
print("python training/train_random_forest.py")

print("\nPipeline Completed Successfully!")
