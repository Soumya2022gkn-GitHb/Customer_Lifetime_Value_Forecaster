# =========================================================
# File: data_ingestion/load_transactions.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"

PROCESSED_DATA_DIR = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = RAW_DATA_DIR / "online_retail.csv"

OUTPUT_FILE = PROCESSED_DATA_DIR / "cleaned_transactions.csv"


# =========================================================
# Start Loading Process
# =========================================================

print("\n========================================")
print(" Loading Online Retail Transactions ")
print("========================================")

print(f"\nInput Dataset:")
print(INPUT_FILE)


# =========================================================
# Create Processed Directory
# =========================================================

PROCESSED_DATA_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Validate Dataset File
# =========================================================

if not INPUT_FILE.exists():

    print("\nERROR: online_retail.csv not found.")

    print("\nExpected File Location:")
    print(INPUT_FILE)

    raise SystemExit


if INPUT_FILE.stat().st_size == 0:

    print("\nERROR: Dataset file is empty.")

    raise SystemExit


# =========================================================
# Load Dataset
# =========================================================

try:

    df = pd.read_csv(

        INPUT_FILE,

        encoding="latin1"
    )

except pd.errors.EmptyDataError:

    print("\nERROR: CSV file is empty or corrupted.")

    raise SystemExit

except Exception as error:

    print("\nERROR while reading dataset:")
    print(error)

    raise SystemExit


# =========================================================
# Clean and Standardize Column Names
# =========================================================

df.columns = (

    df.columns
    .str.strip()
    .str.replace(" ", "")
)


# =========================================================
# Debug Column Names
# =========================================================

print("\n========================================")
print(" DEBUG COLUMN NAMES ")
print("========================================")

print(df.columns.tolist())


# =========================================================
# Standardize Dataset Column Names
# =========================================================

df.rename(

    columns={

        "Invoice": "InvoiceNo",

        "Price": "UnitPrice"

    },

    inplace=True
)


# =========================================================
# Dataset Information
# =========================================================

print("\n========================================")
print(" Dataset Information ")
print("========================================")

print(f"\nDataset Shape:")
print(df.shape)

print(f"\nColumns:")
print(df.columns.tolist())


# =========================================================
# Validate Required Columns
# =========================================================

REQUIRED_COLUMNS = [

    "InvoiceNo",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID"
]

missing_columns = [

    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]


if missing_columns:

    print("\nERROR: Missing Required Columns")

    print(missing_columns)

    raise SystemExit


print("\nAll required columns are available.")


# =========================================================
# Remove Missing Customer IDs
# =========================================================

initial_rows = len(df)

df.dropna(

    subset=["CustomerID"],

    inplace=True
)

removed_rows = initial_rows - len(df)

print(f"\nRemoved Missing CustomerID Rows:")
print(removed_rows)


# =========================================================
# Convert Data Types
# =========================================================

try:

    df["CustomerID"] = (

        df["CustomerID"]
        .astype(float)
        .astype(int)
        .astype(str)
    )

except Exception as error:

    print("\nERROR converting CustomerID:")
    print(error)

    raise SystemExit


# =========================================================
# Convert InvoiceDate
# =========================================================

try:

    df["InvoiceDate"] = pd.to_datetime(

        df["InvoiceDate"],

        dayfirst=True,

        format="mixed",

        errors="coerce"
    )

    # -----------------------------------------------------
    # Remove Invalid Dates
    # -----------------------------------------------------

    invalid_dates = (

        df["InvoiceDate"]
        .isnull()
        .sum()
    )

    if invalid_dates > 0:

        print(f"\nRemoved Invalid Dates:")
        print(invalid_dates)

        df.dropna(

            subset=["InvoiceDate"],

            inplace=True
        )

except Exception as error:

    print("\nERROR converting InvoiceDate:")
    print(error)

    raise SystemExit


# =========================================================
# Convert Numeric Columns
# =========================================================

df["Quantity"] = pd.to_numeric(

    df["Quantity"],

    errors="coerce"
)

df["UnitPrice"] = pd.to_numeric(

    df["UnitPrice"],

    errors="coerce"
)


# =========================================================
# Remove Invalid Transactions
# =========================================================

print("\nRemoving Invalid Transactions...")

before_cleaning = len(df)

df = df[

    (df["Quantity"] > 0)
    &
    (df["UnitPrice"] > 0)

].copy()

removed_invalid = before_cleaning - len(df)

print(f"\nRemoved Invalid Rows:")
print(removed_invalid)


# =========================================================
# Create Order Value Feature
# =========================================================

df["order_value"] = (

    df["Quantity"]
    *
    df["UnitPrice"]
)


# =========================================================
# Remove Duplicate Transactions
# =========================================================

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
# Sort Dataset
# =========================================================

df.sort_values(

    by="InvoiceDate",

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
# Dataset Summary
# =========================================================

print("\n========================================")
print(" Cleaned Dataset Summary ")
print("========================================")

print(f"\nTotal Transactions:")
print(f"{len(df):,}")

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
# Verify DataFrame Before Saving
# =========================================================

print("\n========================================")
print(" DataFrame Verification ")
print("========================================")

print(f"\nFinal Dataset Shape:")
print(df.shape)

if df.empty:

    print("\nERROR: DataFrame is empty.")

    raise SystemExit


# =========================================================
# Save Cleaned Dataset
# =========================================================

try:

    df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Dataset Saved Successfully ")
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

    print("\nERROR: cleaned_transactions.csv was NOT created.")

    raise SystemExit


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Transaction Loading Completed ")
print("========================================")

print("\nGenerated File:")
print("dataset/processed/cleaned_transactions.csv")

print("\nNext Step:")
print("python data_ingestion/validate_dataset.py")

print("\nPipeline Completed Successfully!")
