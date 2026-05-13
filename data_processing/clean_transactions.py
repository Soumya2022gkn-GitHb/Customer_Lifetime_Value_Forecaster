# =========================================================
# File: data_processing/clean_transactions.py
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
    / "cleaned_transactions.csv"
)

OUTPUT_FILE = (

    PROCESSED_DATA_DIR
    / "final_cleaned_transactions.csv"
)


# =========================================================
# Start Cleaning Process
# =========================================================

print("\n========================================")
print(" Cleaning Transaction Dataset ")
print("========================================")

print(f"\nInput Dataset:")
print(INPUT_FILE)


# =========================================================
# Check Input File
# =========================================================

if not INPUT_FILE.exists():

    print("\nERROR: cleaned_transactions.csv not found.")

    print("\nRun:")
    print("python data_ingestion/load_transactions.py")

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
print(" Initial Dataset Overview ")
print("========================================")

print(f"\nDataset Shape:")
print(df.shape)

print(f"\nColumns:")
print(df.columns.tolist())


# =========================================================
# Remove Missing Values
# =========================================================

print("\n========================================")
print(" Removing Missing Values ")
print("========================================")

missing_before = df.isnull().sum().sum()

print(f"\nTotal Missing Values Before:")
print(missing_before)

df.dropna(

    inplace=True
)

missing_after = df.isnull().sum().sum()

print(f"\nTotal Missing Values After:")
print(missing_after)


# =========================================================
# Remove Negative or Zero Values
# =========================================================

print("\n========================================")
print(" Removing Invalid Transactions ")
print("========================================")

before_invalid = len(df)

df = df[

    (df["Quantity"] > 0)
    &
    (df["UnitPrice"] > 0)
    &
    (df["order_value"] > 0)

].copy()

removed_invalid = before_invalid - len(df)

print(f"\nRemoved Invalid Rows:")
print(removed_invalid)


# =========================================================
# Remove Extreme Outliers
# =========================================================

print("\n========================================")
print(" Removing Revenue Outliers ")
print("========================================")

Q1 = df["order_value"].quantile(0.25)

Q3 = df["order_value"].quantile(0.75)

IQR = Q3 - Q1

LOWER_BOUND = Q1 - (1.5 * IQR)

UPPER_BOUND = Q3 + (1.5 * IQR)

before_outliers = len(df)

df = df[

    (df["order_value"] >= LOWER_BOUND)
    &
    (df["order_value"] <= UPPER_BOUND)

].copy()

removed_outliers = before_outliers - len(df)

print(f"\nRemoved Revenue Outliers:")
print(removed_outliers)


# =========================================================
# Remove Duplicate Transactions
# =========================================================

print("\n========================================")
print(" Removing Duplicate Transactions ")
print("========================================")

before_duplicates = len(df)

df.drop_duplicates(

    inplace=True
)

removed_duplicates = (

    before_duplicates
    - len(df)
)

print(f"\nRemoved Duplicate Rows:")
print(removed_duplicates)


# =========================================================
# Create Additional Features
# =========================================================

print("\n========================================")
print(" Creating Transaction Features ")
print("========================================")

# ---------------------------------------------------------
# Transaction Month
# ---------------------------------------------------------

df["transaction_month"] = (

    df["InvoiceDate"]
    .dt.month
)

# ---------------------------------------------------------
# Transaction Year
# ---------------------------------------------------------

df["transaction_year"] = (

    df["InvoiceDate"]
    .dt.year
)

# ---------------------------------------------------------
# Transaction Day
# ---------------------------------------------------------

df["transaction_day"] = (

    df["InvoiceDate"]
    .dt.day
)

# ---------------------------------------------------------
# Weekday
# ---------------------------------------------------------

df["transaction_weekday"] = (

    df["InvoiceDate"]
    .dt.day_name()
)

# ---------------------------------------------------------
# Weekend Flag
# ---------------------------------------------------------

df["is_weekend"] = np.where(

    df["InvoiceDate"].dt.weekday >= 5,

    1,

    0
)


# =========================================================
# Sort Transactions
# =========================================================

df.sort_values(

    by=["CustomerID", "InvoiceDate"],

    inplace=True
)


# =========================================================
# Reset Index
# =========================================================

df.reset_index(

    drop=True,

    inplace=True
)


# =========================================================
# Final Dataset Summary
# =========================================================

print("\n========================================")
print(" Final Cleaned Dataset Summary ")
print("========================================")

print(f"\nFinal Dataset Shape:")
print(df.shape)

print(f"\nUnique Customers:")
print(df["CustomerID"].nunique())

print(f"\nTotal Revenue:")
print(round(df["order_value"].sum(), 2))

print(f"\nAverage Order Value:")
print(round(df["order_value"].mean(), 2))

print(f"\nDate Range:")

print(

    f"{df['InvoiceDate'].min()} "

    f"to "

    f"{df['InvoiceDate'].max()}"
)


# =========================================================
# Preview Cleaned Dataset
# =========================================================

print("\n========================================")
print(" Sample Cleaned Transactions ")
print("========================================")

print(df.head())


# =========================================================
# Save Final Cleaned Dataset
# =========================================================

try:

    df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Final Dataset Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving dataset:")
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

    print("\nERROR: final_cleaned_transactions.csv was NOT created.")

    raise SystemExit


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Transaction Cleaning Completed ")
print("========================================")

print("\nGenerated File:")
print("dataset/processed/final_cleaned_transactions.csv")

print("\nNext Step:")
print("python feature_engineering/build_rfm_features.py")

print("\nPipeline Completed Successfully!")
