# =========================================================
# File: evaluation/error_analysis.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.model_selection import train_test_split


# =========================================================
# Import XGBoost
# =========================================================

try:

    import xgboost

except ImportError:

    print("\n========================================")
    print(" XGBoost Not Installed ")
    print("========================================")

    print("\nInstall xgboost using:")

    print("\npip install xgboost")

    raise SystemExit


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

MODEL_DIR = (

    PROJECT_ROOT
    / "models"
)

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
    / "normalized_clv_dataset.csv"
)

MODEL_FILE = (

    MODEL_DIR
    / "xgboost_clv_model.pkl"
)


# =========================================================
# Create Graph Directory
# =========================================================

GRAPH_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Configuration
# =========================================================

TEST_SIZE = 0.2

RANDOM_STATE = 42


# =========================================================
# Start Error Analysis
# =========================================================

print("\n========================================")
print(" CLV Error Analysis ")
print("========================================")


# =========================================================
# Validate Required Files
# =========================================================

required_files = [

    INPUT_FILE,

    MODEL_FILE
]

missing_files = [

    file.name
    for file in required_files
    if not file.exists()
]

if missing_files:

    print("\nERROR: Missing Required Files")

    for file in missing_files:

        print(f"- {file}")

    print("\nRun training scripts first.")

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


# =========================================================
# Define Features and Target
# =========================================================

TARGET_COLUMN = "log_future_clv"

EXCLUDED_COLUMNS = [

    "CustomerID",

    "future_clv",

    "log_future_clv",

    "clv_segment",

    "clv_segment_encoded"
]

feature_columns = [

    column
    for column in df.columns
    if column not in EXCLUDED_COLUMNS
]


X = df[feature_columns]

y = df[TARGET_COLUMN]


# =========================================================
# Clean Data
# =========================================================

X.replace(

    [np.inf, -np.inf],

    np.nan,

    inplace=True
)

X.fillna(

    0,

    inplace=True
)


# =========================================================
# Train-Test Split
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE
)


# =========================================================
# Load Model
# =========================================================

print("\n========================================")
print(" Loading Model ")
print("========================================")

try:

    model = joblib.load(

        MODEL_FILE
    )

    print("\nModel loaded successfully.")

except Exception as error:

    print("\nERROR while loading model:")
    print(error)

    raise SystemExit


# =========================================================
# Generate Predictions
# =========================================================

print("\n========================================")
print(" Generating Predictions ")
print("========================================")

predictions = model.predict(

    X_test
)


# =========================================================
# Calculate Errors
# =========================================================

print("\n========================================")
print(" Calculating Errors ")
print("========================================")

absolute_errors = np.abs(

    y_test - predictions
)

squared_errors = (

    y_test - predictions
) ** 2


# =========================================================
# Calculate Metrics
# =========================================================

mae = mean_absolute_error(

    y_test,

    predictions
)

mse = mean_squared_error(

    y_test,

    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(

    y_test,

    predictions
)


# =========================================================
# Print Metrics
# =========================================================

print(f"\nMean Absolute Error:")
print(round(mae, 4))

print(f"\nMean Squared Error:")
print(round(mse, 4))

print(f"\nRoot Mean Squared Error:")
print(round(rmse, 4))

print(f"\nR² Score:")
print(round(r2, 4))


# =========================================================
# Create Error DataFrame
# =========================================================

error_df = pd.DataFrame({

    "Actual_CLV": y_test.values,

    "Predicted_CLV": predictions,

    "Absolute_Error": absolute_errors,

    "Squared_Error": squared_errors
})


# =========================================================
# Save Error Dataset
# =========================================================

ERROR_FILE = (

    PROCESSED_DATA_DIR
    / "prediction_errors.csv"
)

error_df.to_csv(

    ERROR_FILE,

    index=False
)


# =========================================================
# Identify High Error Predictions
# =========================================================

print("\n========================================")
print(" High Error Predictions ")
print("========================================")

high_error_threshold = (

    error_df["Absolute_Error"]
    .quantile(0.95)
)

high_error_df = error_df[

    error_df["Absolute_Error"]
    >= high_error_threshold
]

print(f"\nHigh Error Threshold:")
print(round(high_error_threshold, 4))

print(f"\nHigh Error Samples:")
print(len(high_error_df))


# =========================================================
# Save High Error Dataset
# =========================================================

HIGH_ERROR_FILE = (

    PROCESSED_DATA_DIR
    / "high_error_predictions.csv"
)

high_error_df.to_csv(

    HIGH_ERROR_FILE,

    index=False
)


# =========================================================
# Plot Error Distribution
# =========================================================

print("\n========================================")
print(" Generating Error Distribution Graph ")
print("========================================")

plt.figure(

    figsize=(10, 6)
)

plt.hist(

    error_df["Absolute_Error"],

    bins=30
)

plt.xlabel(

    "Absolute Error"
)

plt.ylabel(

    "Frequency"
)

plt.title(

    "Prediction Error Distribution"
)

ERROR_GRAPH = (

    GRAPH_DIR
    / "prediction_error_distribution.png"
)

plt.tight_layout()

plt.savefig(

    ERROR_GRAPH
)

plt.close()


# =========================================================
# Plot Actual vs Predicted
# =========================================================

print("\n========================================")
print(" Generating Actual vs Predicted Graph ")
print("========================================")

plt.figure(

    figsize=(8, 8)
)

plt.scatter(

    y_test,

    predictions
)

plt.xlabel(

    "Actual CLV"
)

plt.ylabel(

    "Predicted CLV"
)

plt.title(

    "Actual vs Predicted CLV"
)

ACTUAL_PRED_GRAPH = (

    GRAPH_DIR
    / "actual_vs_predicted_clv.png"
)

plt.tight_layout()

plt.savefig(

    ACTUAL_PRED_GRAPH
)

plt.close()


# =========================================================
# Plot Residual Errors
# =========================================================

print("\n========================================")
print(" Generating Residual Error Graph ")
print("========================================")

residuals = (

    y_test - predictions
)

plt.figure(

    figsize=(10, 6)
)

plt.scatter(

    predictions,

    residuals
)

plt.axhline(

    y=0,

    linestyle="--"
)

plt.xlabel(

    "Predicted CLV"
)

plt.ylabel(

    "Residual Error"
)

plt.title(

    "Residual Error Analysis"
)

RESIDUAL_GRAPH = (

    GRAPH_DIR
    / "residual_error_analysis.png"
)

plt.tight_layout()

plt.savefig(

    RESIDUAL_GRAPH
)

plt.close()


# =========================================================
# Save Summary Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "error_analysis_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " CLV Error Analysis Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Mean Absolute Error: "
        f"{round(mae, 4)}\n"
    )

    file.write(
        f"Mean Squared Error: "
        f"{round(mse, 4)}\n"
    )

    file.write(
        f"Root Mean Squared Error: "
        f"{round(rmse, 4)}\n"
    )

    file.write(
        f"R2 Score: "
        f"{round(r2, 4)}\n\n"
    )

    file.write(
        f"High Error Threshold: "
        f"{round(high_error_threshold, 4)}\n"
    )

    file.write(
        f"High Error Samples: "
        f"{len(high_error_df)}\n"
    )


# =========================================================
# Verify Generated Files
# =========================================================

verification_files = [

    ERROR_FILE,

    HIGH_ERROR_FILE,

    ERROR_GRAPH,

    ACTUAL_PRED_GRAPH,

    RESIDUAL_GRAPH,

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
print(" Error Analysis Completed ")
print("========================================")

print("\nGenerated Files:")

print("- dataset/processed/prediction_errors.csv")

print("- dataset/processed/high_error_predictions.csv")

print("- dataset/processed/error_analysis_report.txt")

print("- graphs/prediction_error_distribution.png")

print("- graphs/actual_vs_predicted_clv.png")

print("- graphs/residual_error_analysis.png")

print("\nNext Step:")

print("python inference/predict_clv.py")

print("\nPipeline Completed Successfully!")
