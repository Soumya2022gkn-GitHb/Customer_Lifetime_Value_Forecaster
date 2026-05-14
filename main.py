# =========================================================
# File: main.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import subprocess
import sys
import time


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent

DATA_INGESTION_DIR = (

    PROJECT_ROOT
    / "data_ingestion"
)

DATA_PROCESSING_DIR = (

    PROJECT_ROOT
    / "data_processing"
)

FEATURE_ENGINEERING_DIR = (

    PROJECT_ROOT
    / "feature_engineering"
)

TRAINING_DIR = (

    PROJECT_ROOT
    / "training"
)

EVALUATION_DIR = (

    PROJECT_ROOT
    / "evaluation"
)

VISUALIZATION_DIR = (

    PROJECT_ROOT
    / "visualization"
)

TEST_DIR = (

    PROJECT_ROOT
    / "tests"
)

APP_DIR = (

    PROJECT_ROOT
    / "app"
)


# =========================================================
# Pipeline Script Definitions
# =========================================================

PIPELINE_STEPS = [

    # -----------------------------------------------------
    # Data Ingestion
    # -----------------------------------------------------

    {
        "name": "Load Transactions",

        "script": (

            DATA_INGESTION_DIR
            / "load_transactions.py"
        )
    },

    {
        "name": "Validate Dataset",

        "script": (

            DATA_INGESTION_DIR
            / "validate_dataset.py"
        )
    },

    {
        "name": "Clean Transactions",

        "script": (

            DATA_INGESTION_DIR
            / "clean_transactions.py"
        )
    },


    # -----------------------------------------------------
    # Data Processing
    # -----------------------------------------------------

    {
        "name": "Create Observation Window",

        "script": (

            DATA_PROCESSING_DIR
            / "create_observation_window.py"
        )
    },

    {
        "name": "Create Prediction Window",

        "script": (

            DATA_PROCESSING_DIR
            / "create_prediction_window.py"
        )
    },


    # -----------------------------------------------------
    # Feature Engineering
    # -----------------------------------------------------

    {
        "name": "Build RFM Features",

        "script": (

            FEATURE_ENGINEERING_DIR
            / "build_rfm_features.py"
        )
    },

    {
        "name": "Create Behavior Features",

        "script": (

            FEATURE_ENGINEERING_DIR
            / "create_behavior_features.py"
        )
    },

    {
        "name": "Create CLV Target",

        "script": (

            FEATURE_ENGINEERING_DIR
            / "create_clv_target.py"
        )
    },

    {
        "name": "Normalize Features",

        "script": (

            FEATURE_ENGINEERING_DIR
            / "normalize_features.py"
        )
    },


    # -----------------------------------------------------
    # Training
    # -----------------------------------------------------

    {
        "name": "Train Random Forest",

        "script": (

            TRAINING_DIR
            / "train_random_forest.py"
        )
    },

    {
        "name": "Train XGBoost",

        "script": (

            TRAINING_DIR
            / "train_xgboost.py"
        )
    },

    {
        "name": "Save Models",

        "script": (

            TRAINING_DIR
            / "save_models.py"
        )
    },


    # -----------------------------------------------------
    # Evaluation
    # -----------------------------------------------------

    {
        "name": "Evaluate Models",

        "script": (

            EVALUATION_DIR
            / "evaluate_models.py"
        )
    },

    {
        "name": "Feature Importance",

        "script": (

            EVALUATION_DIR
            / "feature_importance.py"
        )
    },

    {
        "name": "Error Analysis",

        "script": (

            EVALUATION_DIR
            / "error_analysis.py"
        )
    },


    # -----------------------------------------------------
    # Visualization
    # -----------------------------------------------------

    {
        "name": "Plot CLV Distribution",

        "script": (

            VISUALIZATION_DIR
            / "plot_clv_distribution.py"
        )
    },

    {
        "name": "Plot Feature Importance",

        "script": (

            VISUALIZATION_DIR
            / "plot_feature_importance.py"
        )
    },

    {
        "name": "Plot Predictions",

        "script": (

            VISUALIZATION_DIR
            / "plot_predictions.py"
        )
    },


    # -----------------------------------------------------
    # Testing
    # -----------------------------------------------------

    {
        "name": "Test Feature Engineering",

        "script": (

            TEST_DIR
            / "test_feature_engineering.py"
        )
    },

    {
        "name": "Test Training",

        "script": (

            TEST_DIR
            / "test_training.py"
        )
    },

    {
        "name": "Test Inference",

        "script": (

            TEST_DIR
            / "test_inference.py"
        )
    }
]


# =========================================================
# Print Header
# =========================================================

def print_header(title):

    print("\n========================================")
    print(f" {title} ")
    print("========================================")


# =========================================================
# Execute Python Script
# =========================================================

def run_script(script_path, step_name):

    print_header(

        f"Running: {step_name}"
    )

    print(f"\nScript:")
    print(script_path)

    if not script_path.exists():

        print("\nERROR: Script file not found.")

        return False

    try:

        start_time = time.time()

        result = subprocess.run(

            [sys.executable, str(script_path)],

            check=True
        )

        elapsed_time = round(

            time.time() - start_time,

            2
        )

        print(f"\nCompleted in {elapsed_time} seconds.")

        return result.returncode == 0

    except subprocess.CalledProcessError as error:

        print("\nERROR while executing script:")
        print(error)

        return False

    except Exception as error:

        print("\nUnexpected ERROR:")
        print(error)

        return False


# =========================================================
# Main Pipeline
# =========================================================

def run_pipeline():

    print_header(

        "Customer Lifetime Value Forecasting Pipeline"
    )

    successful_steps = 0

    failed_steps = []

    total_steps = len(

        PIPELINE_STEPS
    )

    pipeline_start = time.time()

    # -----------------------------------------------------
    # Execute Pipeline Steps
    # -----------------------------------------------------

    for step in PIPELINE_STEPS:

        step_name = step["name"]

        script_path = step["script"]

        success = run_script(

            script_path,

            step_name
        )

        if success:

            successful_steps += 1

            print(f"\nSUCCESS: {step_name}")

        else:

            failed_steps.append(

                step_name
            )

            print(f"\nFAILED: {step_name}")

    # -----------------------------------------------------
    # Pipeline Summary
    # -----------------------------------------------------

    pipeline_time = round(

        time.time() - pipeline_start,

        2
    )

    print_header(

        "Pipeline Execution Summary"
    )

    print(f"\nTotal Steps:")
    print(total_steps)

    print(f"\nSuccessful Steps:")
    print(successful_steps)

    print(f"\nFailed Steps:")
    print(len(failed_steps))

    print(f"\nTotal Execution Time:")
    print(f"{pipeline_time} seconds")

    # -----------------------------------------------------
    # Failed Steps
    # -----------------------------------------------------

    if failed_steps:

        print("\n========================================")
        print(" Failed Steps ")
        print("========================================")

        for failed_step in failed_steps:

            print(f"- {failed_step}")

    else:

        print("\nAll pipeline steps completed successfully.")

    # -----------------------------------------------------
    # Launch Streamlit App
    # -----------------------------------------------------

    launch_app = input(

        "\nDo you want to launch the Streamlit app? (y/n): "
    )

    if launch_app.lower() == "y":

        app_script = (

            APP_DIR
            / "app.py"
        )

        print_header(

            "Launching Streamlit Application"
        )

        try:

            subprocess.run(

                [

                    "streamlit",

                    "run",

                    str(app_script)
                ]
            )

        except Exception as error:

            print("\nERROR launching Streamlit:")
            print(error)


# =========================================================
# Entry Point
# =========================================================

if __name__ == "__main__":

    run_pipeline()
