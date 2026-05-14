# =========================================================
# File: config/config.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import os


# =========================================================
# Project Information
# =========================================================

PROJECT_NAME = (

    "Customer Lifetime Value (CLV) Forecaster"
)

PROJECT_VERSION = "1.0.0"

AUTHOR = "AI/ML Engineering Project"


# =========================================================
# Define Root Directory
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent


# =========================================================
# Dataset Directories
# =========================================================

DATASET_DIR = (

    PROJECT_ROOT
    / "dataset"
)

RAW_DATA_DIR = (

    DATASET_DIR
    / "raw"
)

PROCESSED_DATA_DIR = (

    DATASET_DIR
    / "processed"
)


# =========================================================
# Data Files
# =========================================================

RAW_DATA_FILE = (

    RAW_DATA_DIR
    / "online_retail.csv"
)

CLEANED_DATA_FILE = (

    PROCESSED_DATA_DIR
    / "cleaned_transactions.csv"
)

OBSERVATION_DATA_FILE = (

    PROCESSED_DATA_DIR
    / "observation_window.csv"
)

PREDICTION_DATA_FILE = (

    PROCESSED_DATA_DIR
    / "prediction_window.csv"
)

FINAL_CLV_DATASET = (

    PROCESSED_DATA_DIR
    / "final_clv_dataset.csv"
)

NORMALIZED_DATASET = (

    PROCESSED_DATA_DIR
    / "normalized_clv_dataset.csv"
)

PREDICTION_RESULTS_FILE = (

    PROCESSED_DATA_DIR
    / "prediction_results.csv"
)


# =========================================================
# Model Directories
# =========================================================

MODEL_DIR = (

    PROJECT_ROOT
    / "models"
)

BACKUP_MODEL_DIR = (

    MODEL_DIR
    / "backup_models"
)


# =========================================================
# Model Files
# =========================================================

RANDOM_FOREST_MODEL = (

    MODEL_DIR
    / "random_forest_clv_model.pkl"
)

XGBOOST_MODEL = (

    MODEL_DIR
    / "xgboost_clv_model.pkl"
)

FEATURE_SCALER = (

    MODEL_DIR
    / "feature_scaler.pkl"
)

MODEL_METADATA = (

    MODEL_DIR
    / "model_metadata.json"
)


# =========================================================
# Graph Directories
# =========================================================

GRAPH_DIR = (

    PROJECT_ROOT
    / "graphs"
)


# =========================================================
# Visualization Files
# =========================================================

RAW_CLV_GRAPH = (

    GRAPH_DIR
    / "raw_clv_distribution.png"
)

LOG_CLV_GRAPH = (

    GRAPH_DIR
    / "log_clv_distribution.png"
)

FEATURE_IMPORTANCE_GRAPH = (

    GRAPH_DIR
    / "combined_feature_importance_plot.png"
)

PREDICTION_GRAPH = (

    GRAPH_DIR
    / "actual_vs_predicted.png"
)

RESIDUAL_GRAPH = (

    GRAPH_DIR
    / "prediction_residuals.png"
)


# =========================================================
# App Directory
# =========================================================

APP_DIR = (

    PROJECT_ROOT
    / "app"
)

STREAMLIT_APP = (

    APP_DIR
    / "app.py"
)


# =========================================================
# Evaluation Directory
# =========================================================

EVALUATION_DIR = (

    PROJECT_ROOT
    / "evaluation"
)


# =========================================================
# Visualization Directory
# =========================================================

VISUALIZATION_DIR = (

    PROJECT_ROOT
    / "visualization"
)


# =========================================================
# Training Configuration
# =========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.2

RANDOM_FOREST_ESTIMATORS = 200

RANDOM_FOREST_MAX_DEPTH = 12

XGBOOST_ESTIMATORS = 300

XGBOOST_MAX_DEPTH = 6

XGBOOST_LEARNING_RATE = 0.05

XGBOOST_SUBSAMPLE = 0.8

XGBOOST_COLSAMPLE_BYTREE = 0.8


# =========================================================
# Feature Engineering Configuration
# =========================================================

CLV_SEGMENTS = [

    "Low Value",

    "Medium Value",

    "High Value",

    "Premium Value"
]

TARGET_COLUMN = "log_future_clv"

EXCLUDED_COLUMNS = [

    "CustomerID",

    "future_clv",

    "log_future_clv",

    "clv_segment",

    "clv_segment_encoded"
]


# =========================================================
# Streamlit Configuration
# =========================================================

STREAMLIT_PAGE_TITLE = (

    "Customer Lifetime Value Forecaster"
)

STREAMLIT_LAYOUT = "wide"


# =========================================================
# Create Required Directories
# =========================================================

REQUIRED_DIRECTORIES = [

    DATASET_DIR,

    RAW_DATA_DIR,

    PROCESSED_DATA_DIR,

    MODEL_DIR,

    BACKUP_MODEL_DIR,

    GRAPH_DIR,

    APP_DIR,

    EVALUATION_DIR,

    VISUALIZATION_DIR
]

for directory in REQUIRED_DIRECTORIES:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )


# =========================================================
# Environment Variables
# =========================================================

os.environ["PROJECT_NAME"] = PROJECT_NAME

os.environ["PROJECT_VERSION"] = PROJECT_VERSION


# =========================================================
# Display Configuration Summary
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print(" Customer Lifetime Value Configuration ")
    print("========================================")

    print(f"\nProject Name:")
    print(PROJECT_NAME)

    print(f"\nProject Root:")
    print(PROJECT_ROOT)

    print(f"\nRaw Dataset:")
    print(RAW_DATA_FILE)

    print(f"\nProcessed Dataset Directory:")
    print(PROCESSED_DATA_DIR)

    print(f"\nModel Directory:")
    print(MODEL_DIR)

    print(f"\nGraph Directory:")
    print(GRAPH_DIR)

    print(f"\nRandom State:")
    print(RANDOM_STATE)

    print(f"\nTest Size:")
    print(TEST_SIZE)

    print("\n========================================")
    print(" Configuration Loaded Successfully ")
    print("========================================")
