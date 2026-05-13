# =========================================================
# File: data_processing/create_observation_window.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd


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
    / "observation_window.csv"
)


# =========================================================
# Configuration
# =========================================================

OBSERVATION_WINDOW_MONTHS = 6


# =========================================================
# Start Observation Window Creation
# =========================================================

print("\n========================================")
print(" Creating Observation Window ")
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
# Determine Observation Window
# =========================================================

print("\n========================================")
print(" Observation Window Configuration ")
print("========================================")

# ---------------------------------------------------------
# Maximum Transaction Date
# ---------------------------------------------------------

max_date = df["InvoiceDate"].max()

# ---------------------------------------------------------
# Observation Window Start
# ---------------------------------------------------------

observation_start = (

    max_date
    - pd.DateOffset(months=OBSERVATION_WINDOW_MONTHS)
)

# ---------------------------------------------------------
# Observation Window End
# ---------------------------------------------------------

observation_end = max_date

print(f"\nObservation Window Start:")
print(observation_start)

print(f"\nObservation Window End:")
print(observation_end)

print(f"\nObservation Window Length:")
print(f"{OBSERVATION_WINDOW_MONTHS} months")


# =========================================================
# Filter Observation Window
# =========================================================

print("\n========================================")
print(" Filtering Observation Transactions ")
print("========================================")

observation_df = df[

    (df["InvoiceDate"] >= observation_start)
    &
    (df["InvoiceDate"] <= observation_end)

].copy()

print(f"\nObservation Dataset Shape:")
print(observation_df.shape)


# =========================================================
# Validate Observation Dataset
# =========================================================

if observation_df.empty:

    print("\nERROR: Observation dataset is empty.")

    raise SystemExit


# =========================================================
# Observation Statistics
# =========================================================

print("\n========================================")
print(" Observation Window Statistics ")
print("========================================")

print(f"\nUnique Customers:")
print(observation_df["CustomerID"].nunique())

print(f"\nTotal Transactions:")
print(len(observation_df))

print(f"\nTotal Revenue:")
print(round(observation_df["order_value"].sum(), 2))

print(f"\nAverage Order Value:")
print(round(observation_df["order_value"].mean(), 2))


# =========================================================
# Customer Purchase Statistics
# =========================================================

print("\n========================================")
print(" Customer Purchase Statistics ")
print("========================================")

customer_transactions = (

    observation_df
    .groupby("CustomerID")
    .size()
)

print(f"\nAverage Transactions Per Customer:")
print(round(customer_transactions.mean(), 2))

print(f"\nMaximum Transactions By Customer:")
print(customer_transactions.max())

print(f"\nMinimum Transactions By Customer:")
print(customer_transactions.min())


# =========================================================
# Sort Transactions
# =========================================================

observation_df.sort_values(

    by=["CustomerID", "InvoiceDate"],

    inplace=True
)


# =========================================================
# Reset Index
# =========================================================

observation_df.reset_index(

    drop=True,

    inplace=True
)


# =========================================================
# Preview Observation Dataset
# =========================================================

print("\n========================================")
print(" Sample Observation Transactions ")
print("========================================")

print(observation_df.head())


# =========================================================
# Save Observation Window Dataset
# =========================================================

try:

    observation_df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Observation Window Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving observation dataset:")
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

    print("\nERROR: observation_window.csv was NOT created.")

    raise SystemExit


# =========================================================
# Save Observation Summary Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "observation_window_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Observation Window Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Observation Start: "
        f"{observation_start}\n"
    )

    file.write(
        f"Observation End: "
        f"{observation_end}\n"
    )

    file.write(
        f"Unique Customers: "
        f"{observation_df['CustomerID'].nunique()}\n"
    )

    file.write(
        f"Total Transactions: "
        f"{len(observation_df)}\n"
    )

    file.write(
        f"Total Revenue: "
        f"{round(observation_df['order_value'].sum(), 2)}\n"
    )


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Observation Window Creation Completed ")
print("========================================")

print("\nGenerated Files:")
print("- dataset/processed/observation_window.csv")
print("- dataset/processed/observation_window_report.txt")

print("\nNext Step:")
print("python data_processing/create_prediction_window.py")

print("\nPipeline Completed Successfully!")
