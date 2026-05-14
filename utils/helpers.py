# =========================================================
# File: utils/helpers.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from datetime import datetime


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

DATASET_DIR = (

    PROJECT_ROOT
    / "dataset"
)

PROCESSED_DATA_DIR = (

    DATASET_DIR
    / "processed"
)

MODEL_DIR = (

    PROJECT_ROOT
    / "models"
)

GRAPH_DIR = (

    PROJECT_ROOT
    / "graphs"
)


# =========================================================
# Create Required Directories
# =========================================================

REQUIRED_DIRECTORIES = [

    DATASET_DIR,

    PROCESSED_DATA_DIR,

    MODEL_DIR,

    GRAPH_DIR
]

for directory in REQUIRED_DIRECTORIES:

    directory.mkdir(

        parents=True,

        exist_ok=True
    )


# =========================================================
# File Validation Utility
# =========================================================

def validate_file(file_path):
    """
    Check whether a file exists.
    """

    file_path = Path(file_path)

    if file_path.exists():

        return True

    return False


# =========================================================
# Directory Validation Utility
# =========================================================

def validate_directory(directory_path):
    """
    Check whether a directory exists.
    """

    directory_path = Path(directory_path)

    if directory_path.exists():

        return True

    return False


# =========================================================
# Create Directory Utility
# =========================================================

def create_directory(directory_path):
    """
    Create directory if it does not exist.
    """

    directory_path = Path(directory_path)

    directory_path.mkdir(

        parents=True,

        exist_ok=True
    )

    return directory_path


# =========================================================
# Load CSV Dataset Utility
# =========================================================

def load_csv(file_path):
    """
    Load CSV dataset safely.
    """

    try:

        dataframe = pd.read_csv(

            file_path
        )

        return dataframe

    except Exception as error:

        print("\nERROR loading CSV file:")
        print(error)

        return None


# =========================================================
# Save CSV Dataset Utility
# =========================================================

def save_csv(dataframe, output_path):
    """
    Save dataframe to CSV file.
    """

    try:

        dataframe.to_csv(

            output_path,

            index=False
        )

        print(f"\nCSV saved:")
        print(output_path)

    except Exception as error:

        print("\nERROR saving CSV:")
        print(error)


# =========================================================
# Load Model Utility
# =========================================================

def load_model(model_path):
    """
    Load machine learning model.
    """

    try:

        model = joblib.load(

            model_path
        )

        return model

    except Exception as error:

        print("\nERROR loading model:")
        print(error)

        return None


# =========================================================
# Save Model Utility
# =========================================================

def save_model(model, output_path):
    """
    Save machine learning model.
    """

    try:

        joblib.dump(

            model,

            output_path
        )

        print(f"\nModel saved:")
        print(output_path)

    except Exception as error:

        print("\nERROR saving model:")
        print(error)


# =========================================================
# Missing Value Cleaner
# =========================================================

def clean_missing_values(dataframe):
    """
    Replace missing values.
    """

    dataframe.replace(

        [np.inf, -np.inf],

        np.nan,

        inplace=True
    )

    numeric_columns = dataframe.select_dtypes(

        include=[np.number]

    ).columns

    dataframe[numeric_columns] = dataframe[

        numeric_columns

    ].fillna(0)

    categorical_columns = dataframe.select_dtypes(

        include=["object", "category"]

    ).columns

    for column in categorical_columns:

        dataframe[column] = dataframe[

            column

        ].fillna("Unknown")

    return dataframe


# =========================================================
# Dataset Summary Utility
# =========================================================

def dataset_summary(dataframe):
    """
    Display dataset summary.
    """

    print("\n========================================")
    print(" Dataset Summary ")
    print("========================================")

    print(f"\nShape:")
    print(dataframe.shape)

    print(f"\nColumns:")
    print(dataframe.columns.tolist())

    print(f"\nMissing Values:")
    print(dataframe.isnull().sum())


# =========================================================
# Feature Statistics Utility
# =========================================================

def feature_statistics(dataframe):
    """
    Display feature statistics.
    """

    print("\n========================================")
    print(" Feature Statistics ")
    print("========================================")

    print(

        dataframe.describe()
    )


# =========================================================
# Timestamp Utility
# =========================================================

def generate_timestamp():
    """
    Generate current timestamp.
    """

    return datetime.now().strftime(

        "%Y%m%d_%H%M%S"
    )


# =========================================================
# Percentage Calculator
# =========================================================

def calculate_percentage(part, total):
    """
    Calculate percentage.
    """

    if total == 0:

        return 0

    return round(

        (part / total) * 100,

        2
    )


# =========================================================
# CLV Segment Utility
# =========================================================

def assign_clv_segment(clv_value):
    """
    Assign CLV customer segment.
    """

    if clv_value < 100:

        return "Low Value"

    elif clv_value < 500:

        return "Medium Value"

    elif clv_value < 1000:

        return "High Value"

    return "Premium Value"


# =========================================================
# Print Section Header
# =========================================================

def print_header(title):
    """
    Print formatted section title.
    """

    print("\n========================================")

    print(f" {title} ")

    print("========================================")


# =========================================================
# Print Success Message
# =========================================================

def print_success(message):
    """
    Print success message.
    """

    print(f"\nSUCCESS: {message}")


# =========================================================
# Print Error Message
# =========================================================

def print_error(message):
    """
    Print error message.
    """

    print(f"\nERROR: {message}")


# =========================================================
# Verify Generated Files
# =========================================================

def verify_files(file_list):
    """
    Verify whether files exist.
    """

    print("\n========================================")
    print(" File Verification ")
    print("========================================")

    for file in file_list:

        if Path(file).exists():

            print(f"\nVerified: {file}")

        else:

            print(f"\nMissing: {file}")


# =========================================================
# Example Helper Usage
# =========================================================

if __name__ == "__main__":

    print_header(

        "Testing Helper Functions"
    )

    # -----------------------------------------------------
    # Timestamp Example
    # -----------------------------------------------------

    timestamp = generate_timestamp()

    print(f"\nGenerated Timestamp:")
    print(timestamp)

    # -----------------------------------------------------
    # Percentage Example
    # -----------------------------------------------------

    percentage = calculate_percentage(

        50,

        200
    )

    print(f"\nPercentage:")
    print(f"{percentage}%")

    # -----------------------------------------------------
    # CLV Segment Example
    # -----------------------------------------------------

    segment = assign_clv_segment(

        850
    )

    print(f"\nCLV Segment:")
    print(segment)

    # -----------------------------------------------------
    # Directory Validation
    # -----------------------------------------------------

    print(f"\nGraphs Directory Exists:")
    print(

        validate_directory(

            GRAPH_DIR
        )
    )

    print_success(

        "Helper module tested successfully."
    )
