# =========================================================
# File: training/evaluate_models.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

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
    / "normalized_clv_dataset.csv"
)

RF_MODEL_FILE = (

    MODEL_DIR
    / "random_forest_clv_model.pkl"
)

XGB_MODEL_FILE = (

    MODEL_DIR
    / "xgboost_clv_model.pkl"
)

OUTPUT_FILE = (

    PROCESSED_DATA_DIR
    / "model_comparison.csv"
)


# =========================================================
# Configuration
# =========================================================

TEST_SIZE = 0.2

RANDOM_STATE = 42


# =========================================================
# Start Evaluation
# =========================================================

print("\n========================================")
print(" Evaluating CLV Models ")
print("========================================")


# =========================================================
# Validate Required Files
# =========================================================

required_files = [

    INPUT_FILE,

    RF_MODEL_FILE,

    XGB_MODEL_FILE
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

    print("\nRun required training scripts first.")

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
# Load Models
# =========================================================

print("\n========================================")
print(" Loading Models ")
print("========================================")

try:

    rf_model = joblib.load(

        RF_MODEL_FILE
    )

    xgb_model = joblib.load(

        XGB_MODEL_FILE
    )

    print("\nModels loaded successfully.")

except Exception as error:

    print("\nERROR while loading models:")
    print(error)

    raise SystemExit


# =========================================================
# Evaluate Random Forest
# =========================================================

print("\n========================================")
print(" Evaluating Random Forest ")
print("========================================")

rf_predictions = rf_model.predict(

    X_test
)

rf_mae = mean_absolute_error(

    y_test,

    rf_predictions
)

rf_mse = mean_squared_error(

    y_test,

    rf_predictions
)

rf_rmse = np.sqrt(

    rf_mse
)

rf_r2 = r2_score(

    y_test,

    rf_predictions
)


# =========================================================
# Evaluate XGBoost
# =========================================================

print("\n========================================")
print(" Evaluating XGBoost ")
print("========================================")

xgb_predictions = xgb_model.predict(

    X_test
)

xgb_mae = mean_absolute_error(

    y_test,

    xgb_predictions
)

xgb_mse = mean_squared_error(

    y_test,

    xgb_predictions
)

xgb_rmse = np.sqrt(

    xgb_mse
)

xgb_r2 = r2_score(

    y_test,

    xgb_predictions
)


# =========================================================
# Create Comparison Table
# =========================================================

print("\n========================================")
print(" Model Comparison ")
print("========================================")

comparison_df = pd.DataFrame({

    "Model": [

        "Random Forest",

        "XGBoost"
    ],

    "MAE": [

        round(rf_mae, 4),

        round(xgb_mae, 4)
    ],

    "MSE": [

        round(rf_mse, 4),

        round(xgb_mse, 4)
    ],

    "RMSE": [

        round(rf_rmse, 4),

        round(xgb_rmse, 4)
    ],

    "R2_Score": [

        round(rf_r2, 4),

        round(xgb_r2, 4)
    ]
})

print(comparison_df)


# =========================================================
# Determine Best Model
# =========================================================

best_model = comparison_df.loc[

    comparison_df["R2_Score"].idxmax(),

    "Model"
]

best_r2 = comparison_df["R2_Score"].max()

print(f"\nBest Performing Model:")
print(best_model)

print(f"\nBest R² Score:")
print(best_r2)


# =========================================================
# Save Comparison Results
# =========================================================

try:

    comparison_df.to_csv(

        OUTPUT_FILE,

        index=False
    )

    print("\n========================================")
    print(" Comparison Results Saved ")
    print("========================================")

    print(f"\nSaved File:")
    print(OUTPUT_FILE)

except Exception as error:

    print("\nERROR while saving comparison results:")
    print(error)

    raise SystemExit


# =========================================================
# Save Evaluation Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "model_evaluation_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " CLV Model Evaluation Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Best Model: "
        f"{best_model}\n"
    )

    file.write(
        f"Best R2 Score: "
        f"{best_r2}\n\n"
    )

    file.write(
        "Model Comparison:\n\n"
    )

    file.write(
        comparison_df.to_string(index=False)
    )


# =========================================================
# Verify Output Files
# =========================================================

if OUTPUT_FILE.exists():

    print("\nComparison CSV verified.")

else:

    print("\nERROR: model_comparison.csv was NOT created.")

    raise SystemExit


if REPORT_FILE.exists():

    print("Evaluation report verified.")

else:

    print("\nERROR: model_evaluation_report.txt was NOT created.")

    raise SystemExit


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Model Evaluation Completed ")
print("========================================")

print("\nGenerated Files:")
print("- dataset/processed/model_comparison.csv")
print("- dataset/processed/model_evaluation_report.txt")

print("\nBest Model:")
print(best_model)

print("\nNext Step:")
print("python inference/predict_clv.py")

print("\nPipeline Completed Successfully!")
