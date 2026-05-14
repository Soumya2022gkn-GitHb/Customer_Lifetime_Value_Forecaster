# =========================================================
# File: visualization/plot_clv_distribution.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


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

GRAPH_DIR = (

    PROJECT_ROOT
    / "graphs"
)

INPUT_FILE = (

    PROCESSED_DATA_DIR
    / "final_clv_dataset.csv"
)


# =========================================================
# Create Graph Directory
# =========================================================

GRAPH_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Start CLV Distribution Visualization
# =========================================================

print("\n========================================")
print(" CLV Distribution Visualization ")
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
# Validate Required Columns
# =========================================================

required_columns = [

    "future_clv",

    "log_future_clv",

    "clv_segment"
]

missing_columns = [

    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    print("\nERROR: Missing Required Columns")

    for column in missing_columns:

        print(f"- {column}")

    raise SystemExit


# =========================================================
# Remove Infinite Values
# =========================================================

df.replace(

    [np.inf, -np.inf],

    np.nan,

    inplace=True
)

df.dropna(

    subset=["future_clv"],

    inplace=True
)


# =========================================================
# Plot 1 - Raw CLV Distribution
# =========================================================

print("\n========================================")
print(" Generating Raw CLV Distribution ")
print("========================================")

plt.figure(

    figsize=(12, 6)
)

sns.histplot(

    df["future_clv"],

    bins=50,

    kde=True
)

plt.xlabel(

    "Future Customer Lifetime Value"
)

plt.ylabel(

    "Frequency"
)

plt.title(

    "Raw CLV Distribution"
)

RAW_CLV_GRAPH = (

    GRAPH_DIR
    / "raw_clv_distribution.png"
)

plt.tight_layout()

plt.savefig(

    RAW_CLV_GRAPH
)

plt.close()


# =========================================================
# Plot 2 - Log CLV Distribution
# =========================================================

print("\n========================================")
print(" Generating Log CLV Distribution ")
print("========================================")

plt.figure(

    figsize=(12, 6)
)

sns.histplot(

    df["log_future_clv"],

    bins=50,

    kde=True
)

plt.xlabel(

    "Log Future CLV"
)

plt.ylabel(

    "Frequency"
)

plt.title(

    "Log-Transformed CLV Distribution"
)

LOG_CLV_GRAPH = (

    GRAPH_DIR
    / "log_clv_distribution.png"
)

plt.tight_layout()

plt.savefig(

    LOG_CLV_GRAPH
)

plt.close()


# =========================================================
# Plot 3 - CLV Segment Distribution
# =========================================================

print("\n========================================")
print(" Generating CLV Segment Distribution ")
print("========================================")

plt.figure(

    figsize=(10, 6)
)

segment_counts = (

    df["clv_segment"]
    .value_counts()
)

sns.barplot(

    x=segment_counts.index,

    y=segment_counts.values
)

plt.xlabel(

    "CLV Segment"
)

plt.ylabel(

    "Customer Count"
)

plt.title(

    "Customer CLV Segment Distribution"
)

SEGMENT_GRAPH = (

    GRAPH_DIR
    / "clv_segment_distribution.png"
)

plt.tight_layout()

plt.savefig(

    SEGMENT_GRAPH
)

plt.close()


# =========================================================
# Plot 4 - Boxplot CLV Distribution
# =========================================================

print("\n========================================")
print(" Generating CLV Boxplot ")
print("========================================")

plt.figure(

    figsize=(12, 4)
)

sns.boxplot(

    x=df["future_clv"]
)

plt.xlabel(

    "Future CLV"
)

plt.title(

    "CLV Boxplot Analysis"
)

BOXPLOT_GRAPH = (

    GRAPH_DIR
    / "clv_boxplot.png"
)

plt.tight_layout()

plt.savefig(

    BOXPLOT_GRAPH
)

plt.close()


# =========================================================
# Plot 5 - Segment-wise CLV
# =========================================================

print("\n========================================")
print(" Generating Segment-wise CLV Plot ")
print("========================================")

plt.figure(

    figsize=(12, 6)
)

sns.boxplot(

    x="clv_segment",

    y="future_clv",

    data=df
)

plt.xlabel(

    "CLV Segment"
)

plt.ylabel(

    "Future CLV"
)

plt.title(

    "CLV by Customer Segment"
)

SEGMENT_CLV_GRAPH = (

    GRAPH_DIR
    / "segmentwise_clv_distribution.png"
)

plt.tight_layout()

plt.savefig(

    SEGMENT_CLV_GRAPH
)

plt.close()


# =========================================================
# CLV Statistics
# =========================================================

print("\n========================================")
print(" CLV Statistics ")
print("========================================")

print(f"\nAverage CLV:")
print(round(df["future_clv"].mean(), 2))

print(f"\nMedian CLV:")
print(round(df["future_clv"].median(), 2))

print(f"\nMaximum CLV:")
print(round(df["future_clv"].max(), 2))

print(f"\nMinimum CLV:")
print(round(df["future_clv"].min(), 2))


# =========================================================
# Save Statistics Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "clv_distribution_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " CLV Distribution Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Dataset Shape: "
        f"{df.shape}\n\n"
    )

    file.write(
        f"Average CLV: "
        f"{round(df['future_clv'].mean(), 2)}\n"
    )

    file.write(
        f"Median CLV: "
        f"{round(df['future_clv'].median(), 2)}\n"
    )

    file.write(
        f"Maximum CLV: "
        f"{round(df['future_clv'].max(), 2)}\n"
    )

    file.write(
        f"Minimum CLV: "
        f"{round(df['future_clv'].min(), 2)}\n\n"
    )

    file.write(
        "CLV Segment Counts:\n\n"
    )

    file.write(
        segment_counts.to_string()
    )


# =========================================================
# Verify Generated Files
# =========================================================

verification_files = [

    RAW_CLV_GRAPH,

    LOG_CLV_GRAPH,

    SEGMENT_GRAPH,

    BOXPLOT_GRAPH,

    SEGMENT_CLV_GRAPH,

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
print(" CLV Distribution Visualization Completed ")
print("========================================")

print("\nGenerated Files:")

print("- graphs/raw_clv_distribution.png")

print("- graphs/log_clv_distribution.png")

print("- graphs/clv_segment_distribution.png")

print("- graphs/clv_boxplot.png")

print("- graphs/segmentwise_clv_distribution.png")

print("- dataset/processed/clv_distribution_report.txt")

print("\nNext Step:")

print("python visualization/plot_model_performance.py")

print("\nPipeline Completed Successfully!")
