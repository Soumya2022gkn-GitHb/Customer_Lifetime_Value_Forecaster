# =========================================================
# File: data_processing/create_prediction_window.py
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

INPUT_FILE = (

    PROCESSED_DATA_DIR
    / "final_cleaned_transactions.csv"
)

OUTPUT_FILE = (

    PROCESSED_DATA_DIR
    / "prediction_window.csv"
)


# =========================================================
# Configuration
# =========================================================

PREDICTION_WINDOW_MONTHS = 3


# =========================================================
# Start Prediction Window Creation
# =========================================================

print("\n========================================")
print(" Creating Prediction Window ")
print("========================================")

print(f"\nInput Dataset:")
print(INPUT_FILE)


# =========================================================
# Check Input File
# =========================================================

if not INPUT_FILE.exists():

    print("\nERROR: final_cleaned_transactions.csv not found.")

    print("\nRun:")
    print("python data_processing/clean_transactions.py")

    raise SystemExit


# =========================================================
# Load Dataset
# =========================================================

try:

    df = pd.read_csv(

        INPUT_FILE,

        parse_dates=["InvoiceDate"]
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
# Determine Prediction Window
# =========================================================

print("\n========================================")
print(" Prediction Window Configuration ")
print("========================================")

# ---------------------------------------------------------
# Maximum Transaction Date
# ---------------------------------------------------------

max_date = df["InvoiceDate"].max()

# ---------------------------------------------------------
# Prediction Window Start
# ---------------------------------------------------------

prediction_start = (

    max_date
    - pd.DateOffset(months=PREDICTION_WINDOW_MONTHS)
)

# ---------------------------------------------------------
# Prediction Window End
# ---------------------------------------------------------

prediction_end = max_date

print(f"\nPrediction Window Start:")
print(prediction_start)

print(f"\nPrediction Window End:")
print(prediction_end)

print(f"\nPrediction Window Length:")
print(f"{PREDICTION_WINDOW_MONTHS} months")


# =========================================================
# Filter Prediction Window
# =========================================================

print("\n========================================")
print(" Filtering Prediction Transactions ")
print("========================================")

prediction_df = df[

    (df["InvoiceDate"] >= prediction_start)
    &
    (df["InvoiceDate"] <= prediction_end)

].copy()

print(f"\nPrediction Dataset Shape:")
print(prediction_df.shape)


# =========================================================
# Validate Prediction Dataset
# =========================================================

if prediction_df.empty:

    print("\nERROR: Prediction dataset is empty.")

    raise SystemExit


# =========================================================
# Prediction Statistics
# =========================================================

print("\n========================================")
print(" Prediction Window Statistics ")
print("========================================")

print(f"\nUnique Customers:")
print(prediction_df["CustomerID"].nunique())

print(f"\nTotal Transactions:")
print(len(prediction_df))

print(f"\nTotal Revenue:")
print(round(prediction_df["order_value"].sum(), 2))

print(f"\nAverage Order Value:")
print(round(prediction_df["order_value"].mean(), 2))


# =========================================================
# Customer Revenue Statistics
# =========================================================

print("\n========================================")
print(" Customer Revenue Statistics ")
print("========================================")

customer_revenue = (

    prediction_df
    .groupby("CustomerID")["order_value"]
    .sum()
)

print(f"\nAverage Revenue Per Customer:")
print(round(customer_revenue.mean(), 2))

print(f"\nMaximum Customer Revenue:")
print(round(customer_revenue.max(), 2))

print(f"\nMinimum Customer Revenue:")
print(round(customer_revenue.min(), 2))


# =========================================================
# Create CLV Target
# =========================================================

print("\n========================================")
print(" Creating CLV Targets ")
print("========================================")

clv_targets = (

    prediction_df
    .groupby("CustomerID")["order_value"]
    .sum()
    .reset_index()
)

clv_targets.rename(

    columns={

        "order_value": "future_clv"
    },

    inplace=True
)

print(f"\nCLV Target Dataset Shape:")
print(clv_targets.shape)


# =========================================================
# Log Transform CLV
# =========================================================

print("\nApplying log transformation to CLV...")

clv_targets["log_future_clv"] = (

    clv_targets["future_clv"]
    .apply(lambda x: np.log1p(x))
)


# =========================================================
# Sort Dataset
# =========================================================

prediction_df.sort_values(

    by=["CustomerID", "InvoiceDate"],

    inplace=True
)

clv_targets.sort_values(

    by="CustomerID",

    inplace=True
)


# =========================================================
# Reset Index
# =========================================================

prediction_df.reset_index(

    drop=True,

    inplace=True
)

clv_targets.reset_index(

    drop=True,

    inplace=True
)


# =========================================================
# Preview Prediction Dataset
# =========================================================

print("\n========================================")
print(" Sample Prediction Transactions ")
print("========================================")

print(prediction_df.head())


# =========================================================
# Preview CLV Targets
# =========================================================

print("\n========================================")
print(" Sample CLV Targets ")
print("========================================")

print(clv_targets.head())


# =========================================================
# Save Prediction Dataset
# =========================================================

try:

    prediction_df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Prediction Window Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving prediction dataset:")
    print(error)

    raise SystemExit


# =========================================================
# Save CLV Targets
# =========================================================

TARGET_FILE = (

    PROCESSED_DATA_DIR
    / "clv_targets.csv"
)

try:

    clv_targets.to_csv(

        TARGET_FILE,

        index=False
    )

    print("\n========================================")
    print(" CLV Targets Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(TARGET_FILE)

except Exception as error:

    print("\nERROR while saving CLV targets:")
    print(error)

    raise SystemExit


# =========================================================
# Verify Output Files
# =========================================================

if OUTPUT_FILE.exists():

    print("\nPrediction window file verified.")

else:

    print("\nERROR: prediction_window.csv was NOT created.")

    raise SystemExit


if TARGET_FILE.exists():

    print("CLV target file verified.")

else:

    print("\nERROR: clv_targets.csv was NOT created.")

    raise SystemExit


# =========================================================
# Save Prediction Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "prediction_window_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Prediction Window Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Prediction Start: "
        f"{prediction_start}\n"
    )

    file.write(
        f"Prediction End: "
        f"{prediction_end}\n"
    )

    file.write(
        f"Unique Customers: "
        f"{prediction_df['CustomerID'].nunique()}\n"
    )

    file.write(
        f"Total Transactions: "
        f"{len(prediction_df)}\n"
    )

    file.write(
        f"Total Revenue: "
        f"{round(prediction_df['order_value'].sum(), 2)}\n"
    )


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Prediction Window Creation Completed ")
print("========================================")

print("\nGenerated Files:")
print("- dataset/processed/prediction_window.csv")
print("- dataset/processed/clv_targets.csv")
print("- dataset/processed/prediction_window_report.txt")

print("\nNext Step:")
print("python feature_engineering/build_rfm_features.py")

print("\nPipeline Completed Successfully!")
