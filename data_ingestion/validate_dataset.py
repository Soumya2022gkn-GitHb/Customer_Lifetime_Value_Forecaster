# =========================================================
# File: data_ingestion/validate_dataset.py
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
    / "cleaned_transactions.csv"
)


# =========================================================
# Start Validation Process
# =========================================================

print("\n========================================")
print(" Validating Transaction Dataset ")
print("========================================")

print(f"\nDataset Path:\n{INPUT_FILE}")


# =========================================================
# Check Dataset Existence
# =========================================================

if not INPUT_FILE.exists():

    print("\nERROR: Cleaned dataset not found.")

    print("\nExpected File:")
    print(INPUT_FILE)

    print("\nPlease run the following first:")

    print(
        "\npython data_ingestion/load_transactions.py"
    )

    raise SystemExit


# =========================================================
# Load Dataset
# =========================================================

try:

    df = pd.read_csv(

        INPUT_FILE,

        parse_dates=["InvoiceDate"]
    )

except pd.errors.EmptyDataError:

    print("\nERROR: Dataset file is empty.")

    raise SystemExit

except Exception as error:

    print("\nERROR while loading dataset:")
    print(error)

    raise SystemExit


# =========================================================
# Dataset Shape
# =========================================================

print("\n========================================")
print(" Dataset Shape ")
print("========================================")

print(df.shape)


# =========================================================
# Display Column Names
# =========================================================

print("\n========================================")
print(" Dataset Columns ")
print("========================================")

print(df.columns.tolist())


# =========================================================
# Required Columns Validation
# =========================================================

REQUIRED_COLUMNS = [

    "CustomerID",
    "InvoiceDate",
    "Quantity",
    "UnitPrice",
    "InvoiceNo",
    "Description",
    "order_value"
]

missing_columns = [

    column
    for column in REQUIRED_COLUMNS
    if column not in df.columns
]


# =========================================================
# Check Missing Columns
# =========================================================

if missing_columns:

    print("\nERROR: Missing Required Columns")

    print(missing_columns)

    raise SystemExit


print("\nAll required columns are present.")


# =========================================================
# Missing Values Analysis
# =========================================================

print("\n========================================")
print(" Missing Values Analysis ")
print("========================================")

missing_values = df.isnull().sum()

print(missing_values)


# =========================================================
# Duplicate Rows Analysis
# =========================================================

print("\n========================================")
print(" Duplicate Rows Analysis ")
print("========================================")

duplicate_rows = df.duplicated().sum()

print(f"\nDuplicate Rows Found:")
print(duplicate_rows)


# =========================================================
# Data Type Validation
# =========================================================

print("\n========================================")
print(" Data Types ")
print("========================================")

print(df.dtypes)


# =========================================================
# Validate Numerical Columns
# =========================================================

print("\n========================================")
print(" Numerical Data Validation ")
print("========================================")

invalid_quantity = (

    df["Quantity"] <= 0
).sum()

invalid_price = (

    df["UnitPrice"] <= 0
).sum()

invalid_order_value = (

    df["order_value"] <= 0
).sum()

print(f"\nInvalid Quantity Rows:")
print(invalid_quantity)

print(f"\nInvalid UnitPrice Rows:")
print(invalid_price)

print(f"\nInvalid Order Value Rows:")
print(invalid_order_value)


# =========================================================
# Customer Statistics
# =========================================================

print("\n========================================")
print(" Customer Statistics ")
print("========================================")

unique_customers = (

    df["CustomerID"]
    .nunique()
)

print(f"\nUnique Customers:")
print(unique_customers)

avg_transactions = (

    len(df)
    /
    unique_customers
)

print(f"\nAverage Transactions Per Customer:")
print(round(avg_transactions, 2))


# =========================================================
# Revenue Statistics
# =========================================================

print("\n========================================")
print(" Revenue Statistics ")
print("========================================")

total_revenue = (

    df["order_value"]
    .sum()
)

average_order_value = (

    df["order_value"]
    .mean()
)

max_order_value = (

    df["order_value"]
    .max()
)

print(f"\nTotal Revenue:")
print(round(total_revenue, 2))

print(f"\nAverage Order Value:")
print(round(average_order_value, 2))

print(f"\nMaximum Order Value:")
print(round(max_order_value, 2))


# =========================================================
# Transaction Date Validation
# =========================================================

print("\n========================================")
print(" Transaction Date Range ")
print("========================================")

start_date = (

    df["InvoiceDate"]
    .min()
)

end_date = (

    df["InvoiceDate"]
    .max()
)

print(f"\nStart Date:")
print(start_date)

print(f"\nEnd Date:")
print(end_date)


# =========================================================
# Country Distribution
# =========================================================

print("\n========================================")
print(" Top Countries ")
print("========================================")

country_distribution = (

    df["Country"]
    .value_counts()
    .head(10)
)

print(country_distribution)


# =========================================================
# Top Customers By Revenue
# =========================================================

print("\n========================================")
print(" Top Customers By Revenue ")
print("========================================")

top_customers = (

    df.groupby("CustomerID")["order_value"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print(top_customers)


# =========================================================
# Create Validation Report Directory
# =========================================================

REPORT_DIR = (

    PROJECT_ROOT
    / "dataset"
    / "processed"
)

REPORT_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Save Validation Report
# =========================================================

REPORT_FILE = (

    REPORT_DIR
    / "dataset_validation_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Customer Lifetime Value Dataset Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Dataset Shape: {df.shape}\n\n"
    )

    file.write(
        f"Unique Customers: "
        f"{unique_customers}\n"
    )

    file.write(
        f"Total Revenue: "
        f"{round(total_revenue, 2)}\n"
    )

    file.write(
        f"Average Order Value: "
        f"{round(average_order_value, 2)}\n"
    )

    file.write(
        f"Duplicate Rows: "
        f"{duplicate_rows}\n"
    )

    file.write(
        f"Invalid Quantity Rows: "
        f"{invalid_quantity}\n"
    )

    file.write(
        f"Invalid UnitPrice Rows: "
        f"{invalid_price}\n"
    )

    file.write(
        f"Date Range: "
        f"{start_date} "
        f"to "
        f"{end_date}\n"
    )


# =========================================================
# Validation Complete
# =========================================================

print("\n========================================")
print(" Dataset Validation Complete ")
print("========================================")

print(f"\nValidation Report Saved To:")
print(REPORT_FILE)

print("\nDataset is ready for:")

print("- RFM Feature Engineering")

print("- CLV Target Creation")

print("- ML Model Training")

print("- Customer Segmentation")
