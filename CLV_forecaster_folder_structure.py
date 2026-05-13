# =========================================================
# create_clv_project_structure.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path


# =========================================================
# Project Name
# =========================================================

PROJECT_NAME = "customer_lifetime_value_forecaster"


# =========================================================
# Folder Structure
# =========================================================

folders = [

    # Core Modules
    "data_ingestion",

    "data_processing",

    "feature_engineering",

    "training",

    "evaluation",

    "models",

    "visualization",

    "graphs",

    "app",

    "utils",

    "tests",

    # Dataset Directories
    "dataset",

    "dataset/raw",

    "dataset/processed"
]


# =========================================================
# File Structure
# =========================================================

files = [

    # -----------------------------------------------------
    # Data Ingestion
    # -----------------------------------------------------

    "data_ingestion/load_transactions.py",

    "data_ingestion/validate_dataset.py",

    # -----------------------------------------------------
    # Data Processing
    # -----------------------------------------------------

    "data_processing/clean_transactions.py",

    "data_processing/create_observation_window.py",

    "data_processing/create_prediction_window.py",

    # -----------------------------------------------------
    # Feature Engineering
    # -----------------------------------------------------

    "feature_engineering/build_rfm_features.py",

    "feature_engineering/create_behavior_features.py",

    "feature_engineering/create_clv_target.py",

    "feature_engineering/normalize_features.py",

    # -----------------------------------------------------
    # Training
    # -----------------------------------------------------

    "training/train_random_forest.py",

    "training/train_xgboost.py",

    "training/save_models.py",

    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------

    "evaluation/evaluate_models.py",

    "evaluation/feature_importance.py",

    "evaluation/error_analysis.py",

    # -----------------------------------------------------
    # Models
    # -----------------------------------------------------

    "models/clv_rf_model.pkl",

    "models/clv_xgb_model.pkl",

    "models/clv_scaler.pkl",

    # -----------------------------------------------------
    # Visualization Scripts
    # -----------------------------------------------------

    "visualization/plot_clv_distribution.py",

    "visualization/plot_feature_importance.py",

    "visualization/plot_predictions.py",

    # -----------------------------------------------------
    # Graph Outputs
    # -----------------------------------------------------

    "graphs/clv_distribution.png",

    "graphs/feature_importance.png",

    "graphs/predicted_vs_actual.png",

    "graphs/error_distribution.png",

    # -----------------------------------------------------
    # Dataset Files
    # -----------------------------------------------------

    "dataset/raw/online_retail.csv",

    "dataset/processed/rfm_features.csv",

    "dataset/processed/clv_training_dataset.csv",

    # -----------------------------------------------------
    # Streamlit App
    # -----------------------------------------------------

    "app/app.py",

    # -----------------------------------------------------
    # Utility Modules
    # -----------------------------------------------------

    "utils/config.py",

    "utils/helpers.py",

    "utils/logger.py",

    # -----------------------------------------------------
    # Tests
    # -----------------------------------------------------

    "tests/test_feature_engineering.py",

    "tests/test_training.py",

    "tests/test_inference.py",

    # -----------------------------------------------------
    # Root Files
    # -----------------------------------------------------

    "README.md",

    "requirements.txt",

    ".gitignore",

    "main.py"
]


# =========================================================
# Create Project Root Directory
# =========================================================

project_root = Path(PROJECT_NAME)

project_root.mkdir(exist_ok=True)


# =========================================================
# Create Folder Structure
# =========================================================

for folder in folders:

    folder_path = project_root / folder

    folder_path.mkdir(

        parents=True,

        exist_ok=True
    )


# =========================================================
# Create Files
# =========================================================

for file in files:

    file_path = project_root / file

    file_path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    file_path.touch(exist_ok=True)


# =========================================================
# Write requirements.txt
# =========================================================

requirements_content = """
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
streamlit
joblib
"""

requirements_path = (

    project_root
    / "requirements.txt"
)

requirements_path.write_text(

    requirements_content.strip()
)


# =========================================================
# Write .gitignore
# =========================================================

gitignore_content = """
__pycache__/
*.pyc
*.pkl
*.log
.env
venv/
"""

gitignore_path = (

    project_root
    / ".gitignore"
)

gitignore_path.write_text(

    gitignore_content.strip()
)


# =========================================================
# Write README.md
# =========================================================

readme_content = f"""
# Customer Lifetime Value Forecaster

AI-powered machine learning platform for predicting
future customer revenue using RFM analysis,
behavioral feature engineering, and regression models.

## Features

- Customer Lifetime Value prediction
- RFM feature engineering
- RandomForest and XGBoost models
- Customer segmentation
- Visualization dashboards
- Streamlit web app

## Tech Stack

- Python
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- Streamlit
"""

readme_path = (

    project_root
    / "README.md"
)

readme_path.write_text(

    readme_content.strip()
)


# =========================================================
# Console Output
# =========================================================

print("\n========================================")
print(" Customer Lifetime Value Project Created ")
print("========================================")

print(f"\nProject Location:")
print(project_root.resolve())

print("\nFolder Structure Created Successfully!")
