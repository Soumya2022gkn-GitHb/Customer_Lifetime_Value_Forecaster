# =========================================================
# File: feature_engineering/create_behavior_features.py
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

TRANSACTION_FILE = (

    PROCESSED_DATA_DIR
    / "observation_window.csv"
)

RFM_FILE = (

    PROCESSED_DATA_DIR
    / "rfm_features.csv"
)

OUTPUT_FILE = (

    PROCESSED_DATA_DIR
    / "behavior_features.csv"
)


# =========================================================
# Start Behavior Feature Engineering
# =========================================================

print("\n========================================")
print(" Creating Behavior Features ")
print("========================================")


# =========================================================
# Validate Input Files
# =========================================================

if not TRANSACTION_FILE.exists():

    print("\nERROR: observation_window.csv not found.")

    print("\nRun:")
    print("python data_processing/create_observation_window.py")

    raise SystemExit


if not RFM_FILE.exists():

    print("\nERROR: rfm_features.csv not found.")

    print("\nRun:")
    print("python feature_engineering/build_rfm_features.py")

    raise SystemExit


# =========================================================
# Load Datasets
# =========================================================

try:

    transaction_df = pd.read_csv(

        TRANSACTION_FILE,

        parse_dates=["InvoiceDate"]
    )

    rfm_df = pd.read_csv(

        RFM_FILE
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

print(f"\nTransaction Dataset Shape:")
print(transaction_df.shape)

print(f"\nRFM Dataset Shape:")
print(rfm_df.shape)


# =========================================================
# Sort Transactions
# =========================================================

transaction_df.sort_values(

    by=["CustomerID", "InvoiceDate"],

    inplace=True
)


# =========================================================
# Create Purchase Interval Features
# =========================================================

print("\n========================================")
print(" Creating Purchase Interval Features ")
print("========================================")

# ---------------------------------------------------------
# Previous Purchase Date
# ---------------------------------------------------------

transaction_df["previous_purchase_date"] = (

    transaction_df
    .groupby("CustomerID")["InvoiceDate"]
    .shift(1)
)

# ---------------------------------------------------------
# Purchase Interval
# ---------------------------------------------------------

transaction_df["purchase_interval_days"] = (

    transaction_df["InvoiceDate"]
    -
    transaction_df["previous_purchase_date"]
).dt.days

# ---------------------------------------------------------
# Average Purchase Interval
# ---------------------------------------------------------

avg_purchase_interval = (

    transaction_df
    .groupby("CustomerID")["purchase_interval_days"]
    .mean()
    .reset_index()
)

avg_purchase_interval.rename(

    columns={

        "purchase_interval_days":
        "avg_purchase_interval_days"

    },

    inplace=True
)


# =========================================================
# Create Spending Behavior Features
# =========================================================

print("\n========================================")
print(" Creating Spending Features ")
print("========================================")

# ---------------------------------------------------------
# Spending Standard Deviation
# ---------------------------------------------------------

spending_std = (

    transaction_df
    .groupby("CustomerID")["order_value"]
    .std()
    .reset_index()
)

spending_std.rename(

    columns={

        "order_value": "spending_std"

    },

    inplace=True
)

# ---------------------------------------------------------
# Maximum Order Value
# ---------------------------------------------------------

max_order_value = (

    transaction_df
    .groupby("CustomerID")["order_value"]
    .max()
    .reset_index()
)

max_order_value.rename(

    columns={

        "order_value": "max_order_value"

    },

    inplace=True
)

# ---------------------------------------------------------
# Minimum Order Value
# ---------------------------------------------------------

min_order_value = (

    transaction_df
    .groupby("CustomerID")["order_value"]
    .min()
    .reset_index()
)

min_order_value.rename(

    columns={

        "order_value": "min_order_value"

    },

    inplace=True
)


# =========================================================
# Create Purchase Diversity Features
# =========================================================

print("\n========================================")
print(" Creating Purchase Diversity Features ")
print("========================================")

# ---------------------------------------------------------
# Unique Invoice Count
# ---------------------------------------------------------

invoice_count = (

    transaction_df
    .groupby("CustomerID")["InvoiceNo"]
    .nunique()
    .reset_index()
)

invoice_count.rename(

    columns={

        "InvoiceNo": "unique_invoice_count"

    },

    inplace=True
)

# ---------------------------------------------------------
# Unique Country Count
# ---------------------------------------------------------

country_count = (

    transaction_df
    .groupby("CustomerID")["Country"]
    .nunique()
    .reset_index()
)

country_count.rename(

    columns={

        "Country": "unique_country_count"

    },

    inplace=True
)


# =========================================================
# Create Weekend Purchase Features
# =========================================================

print("\n========================================")
print(" Creating Weekend Features ")
print("========================================")

weekend_orders = (

    transaction_df
    .groupby("CustomerID")["is_weekend"]
    .sum()
    .reset_index()
)

weekend_orders.rename(

    columns={

        "is_weekend": "weekend_purchase_count"

    },

    inplace=True
)


# =========================================================
# Merge All Features
# =========================================================

print("\n========================================")
print(" Merging Behavior Features ")
print("========================================")

behavior_df = (

    rfm_df

    .merge(

        avg_purchase_interval,

        on="CustomerID",

        how="left"
    )

    .merge(

        spending_std,

        on="CustomerID",

        how="left"
    )

    .merge(

        max_order_value,

        on="CustomerID",

        how="left"
    )

    .merge(

        min_order_value,

        on="CustomerID",

        how="left"
    )

    .merge(

        invoice_count,

        on="CustomerID",

        how="left"
    )

    .merge(

        country_count,

        on="CustomerID",

        how="left"
    )

    .merge(

        weekend_orders,

        on="CustomerID",

        how="left"
    )
)


# =========================================================
# Fill Missing Values
# =========================================================

behavior_df.fillna(

    0,

    inplace=True
)


# =========================================================
# Create Log Features
# =========================================================

print("\n========================================")
print(" Creating Log Features ")
print("========================================")

behavior_df["log_spending_std"] = (

    behavior_df["spending_std"]
    .apply(lambda x: np.log1p(x))
)

behavior_df["log_max_order_value"] = (

    behavior_df["max_order_value"]
    .apply(lambda x: np.log1p(x))
)

behavior_df["log_weekend_purchase_count"] = (

    behavior_df["weekend_purchase_count"]
    .apply(lambda x: np.log1p(x))
)


# =========================================================
# Dataset Summary
# =========================================================

print("\n========================================")
print(" Behavior Feature Summary ")
print("========================================")

print(f"\nDataset Shape:")
print(behavior_df.shape)

print(f"\nTotal Customers:")
print(behavior_df["CustomerID"].nunique())

print(f"\nAverage Spending Std:")
print(round(behavior_df["spending_std"].mean(), 2))

print(f"\nAverage Purchase Interval:")
print(
    round(
        behavior_df["avg_purchase_interval_days"].mean(),
        2
    )
)


# =========================================================
# Preview Features
# =========================================================

print("\n========================================")
print(" Sample Behavior Features ")
print("========================================")

print(behavior_df.head())


# =========================================================
# Save Behavior Features
# =========================================================

try:

    behavior_df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Behavior Features Saved Successfully ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving behavior features:")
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

    print("\nERROR: behavior_features.csv was NOT created.")

    raise SystemExit


# =========================================================
# Save Feature Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "behavior_feature_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Behavior Feature Engineering Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Dataset Shape: "
        f"{behavior_df.shape}\n"
    )

    file.write(
        f"Total Customers: "
        f"{behavior_df['CustomerID'].nunique()}\n"
    )

    file.write(
        f"Average Spending Std: "
        f"{round(behavior_df['spending_std'].mean(), 2)}\n"
    )

    file.write(
        f"Average Purchase Interval: "
        f"{round(behavior_df['avg_purchase_interval_days'].mean(), 2)}\n"
    )


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Behavior Feature Engineering Completed ")
print("========================================")

print("\nGenerated Files:")
print("- dataset/processed/behavior_features.csv")
print("- dataset/processed/behavior_feature_report.txt")

print("\nNext Step:")
print("python feature_engineering/create_clv_target.py")

print("\nPipeline Completed Successfully!")
