# =========================================================
# File: training/train_xgboost.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================================
# Import XGBoost
# =========================================================

try:

    from xgboost import XGBRegressor

except ImportError:

    print("\n========================================")
    print(" XGBoost Not Installed ")
    print("========================================")

    print("\nInstall xgboost using:")

    print("\npython -m pip install xgboost")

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

MODEL_FILE = (

    MODEL_DIR
    / "xgboost_clv_model.pkl"
)


# =========================================================
# Create Model Directory
# =========================================================

MODEL_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Configuration
# =========================================================

TEST_SIZE = 0.2

RANDOM_STATE = 42

N_ESTIMATORS = 300

MAX_DEPTH = 6

LEARNING_RATE = 0.05

SUBSAMPLE = 0.8

COLSAMPLE_BYTREE = 0.8


# =========================================================
# Start Training
# =========================================================

print("\n========================================")
print(" Training XGBoost CLV Model ")
print("========================================")

print(f"\nInput Dataset:")
print(INPUT_FILE)


# =========================================================
# Validate Input File
# =========================================================

if not INPUT_FILE.exists():

    print("\nERROR: normalized_clv_dataset.csv not found.")

    print("\nRun:")
    print(
        "python feature_engineering/normalize_features.py"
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
# Define Features and Target
# =========================================================

print("\n========================================")
print(" Preparing Training Features ")
print("========================================")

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


print(f"\nFeature Count:")
print(len(feature_columns))

print(f"\nTraining Samples:")
print(len(df))


# =========================================================
# Remove Infinite Values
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
# Train Test Split
# =========================================================

print("\n========================================")
print(" Splitting Dataset ")
print("========================================")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=TEST_SIZE,

    random_state=RANDOM_STATE
)

print(f"\nTraining Shape:")
print(X_train.shape)

print(f"\nTesting Shape:")
print(X_test.shape)


# =========================================================
# Initialize XGBoost Model
# =========================================================

print("\n========================================")
print(" Initializing XGBoost ")
print("========================================")

model = XGBRegressor(

    n_estimators=N_ESTIMATORS,

    max_depth=MAX_DEPTH,

    learning_rate=LEARNING_RATE,

    subsample=SUBSAMPLE,

    colsample_bytree=COLSAMPLE_BYTREE,

    random_state=RANDOM_STATE,

    objective="reg:squarederror",

    n_jobs=-1
)


# =========================================================
# Train Model
# =========================================================

print("\n========================================")
print(" Training Model ")
print("========================================")

model.fit(

    X_train,

    y_train
)


# =========================================================
# Generate Predictions
# =========================================================

print("\n========================================")
print(" Evaluating Model ")
print("========================================")

y_pred = model.predict(

    X_test
)


# =========================================================
# Calculate Metrics
# =========================================================

mae = mean_absolute_error(

    y_test,

    y_pred
)

mse = mean_squared_error(

    y_test,

    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(

    y_test,

    y_pred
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
# Feature Importance
# =========================================================

print("\n========================================")
print(" Feature Importance ")
print("========================================")

importance_df = pd.DataFrame({

    "feature": feature_columns,

    "importance": model.feature_importances_
})

importance_df.sort_values(

    by="importance",

    ascending=False,

    inplace=True
)

print(

    importance_df.head(10)
)


# =========================================================
# Save Model
# =========================================================

try:

    joblib.dump(

        model,

        MODEL_FILE
    )

    print("\n========================================")
    print(" Model Saved Successfully ")
    print("========================================")

    print(f"\nSaved Model:")
    print(MODEL_FILE)

except Exception as error:

    print("\nERROR while saving model:")
    print(error)

    raise SystemExit


# =========================================================
# Verify Model File
# =========================================================

if MODEL_FILE.exists():

    print("\nModel file verified.")

else:

    print("\nERROR: Model file was NOT created.")

    raise SystemExit


# =========================================================
# Save Evaluation Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "xgboost_training_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " XGBoost Training Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Training Samples: "
        f"{len(X_train)}\n"
    )

    file.write(
        f"Testing Samples: "
        f"{len(X_test)}\n"
    )

    file.write(
        f"Feature Count: "
        f"{len(feature_columns)}\n\n"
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
        f"R² Score: "
        f"{round(r2, 4)}\n"
    )


# =========================================================
# Save Feature Importance
# =========================================================

IMPORTANCE_FILE = (

    PROCESSED_DATA_DIR
    / "xgboost_feature_importance.csv"
)

importance_df.to_csv(

    IMPORTANCE_FILE,

    index=False
)


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" XGBoost Training Completed ")
print("========================================")

print("\nGenerated Files:")
print("- models/xgboost_clv_model.pkl")
print("- dataset/processed/xgboost_training_report.txt")
print("- dataset/processed/xgboost_feature_importance.csv")

print("\nNext Step:")
print("python training/evaluate_models.py")

print("\nPipeline Completed Successfully!")
