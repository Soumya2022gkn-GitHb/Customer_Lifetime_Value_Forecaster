# =========================================================
# File: feature_engineering/build_rfm_features.py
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
    / "observation_window.csv"
)

OUTPUT_FILE = (

    PROCESSED_DATA_DIR
    / "rfm_features.csv"
)


# =========================================================
# Start RFM Feature Engineering
# =========================================================

print("\n========================================")
print(" Building RFM Features ")
print("========================================")

print(f"\nInput Dataset:")
print(INPUT_FILE)


# =========================================================
# Validate Input File
# =========================================================

if not INPUT_FILE.exists():

    print("\nERROR: observation_window.csv not found.")

    print("\nRun:")
    print("python data_processing/create_observation_window.py")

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
# Define Reference Date
# =========================================================

print("\n========================================")
print(" Defining Reference Date ")
print("========================================")

reference_date = (

    df["InvoiceDate"].max()
    + pd.Timedelta(days=1)
)

print(f"\nReference Date:")
print(reference_date)


# =========================================================
# Build RFM Features
# =========================================================

print("\n========================================")
print(" Creating RFM Features ")
print("========================================")

rfm_df = (

    df.groupby("CustomerID")
    .agg({

        # -------------------------------------------------
        # Recency
        # -------------------------------------------------

        "InvoiceDate": lambda x:
        (
            reference_date - x.max()
        ).days,

        # -------------------------------------------------
        # Frequency
        # -------------------------------------------------

        "InvoiceNo": "nunique",

        # -------------------------------------------------
        # Monetary Value
        # -------------------------------------------------

        "order_value": "sum"

    })

    .reset_index()
)


# =========================================================
# Rename Columns
# =========================================================

rfm_df.rename(

    columns={

        "InvoiceDate": "recency",

        "InvoiceNo": "frequency",

        "order_value": "monetary"

    },

    inplace=True
)


# =========================================================
# Create Additional Customer Features
# =========================================================

print("\n========================================")
print(" Creating Additional Features ")
print("========================================")

# ---------------------------------------------------------
# Average Order Value
# ---------------------------------------------------------

average_order_value = (

    df.groupby("CustomerID")["order_value"]
    .mean()
    .reset_index()
)

average_order_value.rename(

    columns={

        "order_value": "avg_order_value"

    },

    inplace=True
)

# ---------------------------------------------------------
# Customer Tenure
# ---------------------------------------------------------

customer_tenure = (

    df.groupby("CustomerID")["InvoiceDate"]
    .agg(["min", "max"])
    .reset_index()
)

customer_tenure["customer_tenure_days"] = (

    customer_tenure["max"]
    - customer_tenure["min"]
).dt.days

customer_tenure = customer_tenure[

    ["CustomerID", "customer_tenure_days"]
]

# ---------------------------------------------------------
# Total Quantity Purchased
# ---------------------------------------------------------

total_quantity = (

    df.groupby("CustomerID")["Quantity"]
    .sum()
    .reset_index()
)

total_quantity.rename(

    columns={

        "Quantity": "total_quantity"

    },

    inplace=True
)

# ---------------------------------------------------------
# Unique Products Purchased
# ---------------------------------------------------------

unique_products = (

    df.groupby("CustomerID")["StockCode"]
    .nunique()
    .reset_index()
)

unique_products.rename(

    columns={

        "StockCode": "unique_products"

    },

    inplace=True
)


# =========================================================
# Merge Feature Tables
# =========================================================

print("\n========================================")
print(" Merging Feature Tables ")
print("========================================")

rfm_df = (

    rfm_df
    .merge(

        average_order_value,

        on="CustomerID",

        how="left"
    )
    .merge(

        customer_tenure,

        on="CustomerID",

        how="left"
    )
    .merge(

        total_quantity,

        on="CustomerID",

        how="left"
    )
    .merge(

        unique_products,

        on="CustomerID",

        how="left"
    )
)


# =========================================================
# Fill Missing Values
# =========================================================

rfm_df.fillna(

    0,

    inplace=True
)


# =========================================================
# Create Log Features
# =========================================================

print("\n========================================")
print(" Creating Log Features ")
print("========================================")

rfm_df["log_monetary"] = (

    rfm_df["monetary"]
    .apply(lambda x: np.log1p(x))
)

rfm_df["log_frequency"] = (

    rfm_df["frequency"]
    .apply(lambda x: np.log1p(x))
)

rfm_df["log_avg_order_value"] = (

    rfm_df["avg_order_value"]
    .apply(lambda x: np.log1p(x))
)


# =========================================================
# RFM Statistics
# =========================================================

print("\n========================================")
print(" RFM Feature Statistics ")
print("========================================")

print(f"\nTotal Customers:")
print(rfm_df["CustomerID"].nunique())

print(f"\nAverage Recency:")
print(round(rfm_df["recency"].mean(), 2))

print(f"\nAverage Frequency:")
print(round(rfm_df["frequency"].mean(), 2))

print(f"\nAverage Monetary:")
print(round(rfm_df["monetary"].mean(), 2))


# =========================================================
# Preview RFM Features
# =========================================================

print("\n========================================")
print(" Sample RFM Features ")
print("========================================")

print(rfm_df.head())


# =========================================================
# Save RFM Features
# =========================================================

try:

    rfm_df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" RFM Features Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving RFM features:")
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

    print("\nERROR: rfm_features.csv was NOT created.")

    raise SystemExit


# =========================================================
# Save Feature Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "rfm_feature_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " RFM Feature Engineering Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Total Customers: "
        f"{rfm_df['CustomerID'].nunique()}\n"
    )

    file.write(
        f"Average Recency: "
        f"{round(rfm_df['recency'].mean(), 2)}\n"
    )

    file.write(
        f"Average Frequency: "
        f"{round(rfm_df['frequency'].mean(), 2)}\n"
    )

    file.write(
        f"Average Monetary: "
        f"{round(rfm_df['monetary'].mean(), 2)}\n"
    )


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" RFM Feature Engineering Completed ")
print("========================================")

print("\nGenerated Files:")
print("- dataset/processed/rfm_features.csv")
print("- dataset/processed/rfm_feature_report.txt")

print("\nNext Step:")
print("python feature_engineering/create_behavior_features.py")

print("\nPipeline Completed Successfully!")
