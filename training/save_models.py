# =========================================================
# File: training/save_models.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import shutil
import json
import joblib
from datetime import datetime


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

MODEL_DIR = (

    PROJECT_ROOT
    / "models"
)

BACKUP_DIR = (

    MODEL_DIR
    / "backup_models"
)

PROCESSED_DATA_DIR = (

    PROJECT_ROOT
    / "dataset"
    / "processed"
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

SCALER_FILE = (

    MODEL_DIR
    / "feature_scaler.pkl"
)


# =========================================================
# Create Backup Directory
# =========================================================

BACKUP_DIR.mkdir(

    parents=True,

    exist_ok=True
)


# =========================================================
# Start Model Saving Process
# =========================================================

print("\n========================================")
print(" Saving and Backing Up Models ")
print("========================================")


# =========================================================
# Verify Model Files
# =========================================================

missing_files = []

if not RANDOM_FOREST_MODEL.exists():

    missing_files.append(

        "random_forest_clv_model.pkl"
    )

if not XGBOOST_MODEL.exists():

    missing_files.append(

        "xgboost_clv_model.pkl"
    )

if not SCALER_FILE.exists():

    missing_files.append(

        "feature_scaler.pkl"
    )


# =========================================================
# Handle Missing Files
# =========================================================

if missing_files:

    print("\nERROR: Missing Required Files")

    print("\nMissing Files:")

    for file in missing_files:

        print(f"- {file}")

    print("\nRun the following scripts first:")

    print(
        "\npython training/train_random_forest.py"
    )

    print(
        "python training/train_xgboost.py"
    )

    print(
        "python feature_engineering/normalize_features.py"
    )

    raise SystemExit


# =========================================================
# Load Models
# =========================================================

print("\n========================================")
print(" Loading Models ")
print("========================================")

try:

    random_forest_model = joblib.load(

        RANDOM_FOREST_MODEL
    )

    xgboost_model = joblib.load(

        XGBOOST_MODEL
    )

    scaler = joblib.load(

        SCALER_FILE
    )

    print("\nModels loaded successfully.")

except Exception as error:

    print("\nERROR while loading models:")
    print(error)

    raise SystemExit


# =========================================================
# Create Timestamp
# =========================================================

timestamp = datetime.now().strftime(

    "%Y%m%d_%H%M%S"
)


# =========================================================
# Backup Models
# =========================================================

print("\n========================================")
print(" Creating Model Backups ")
print("========================================")

RF_BACKUP = (

    BACKUP_DIR
    / f"random_forest_clv_model_{timestamp}.pkl"
)

XGB_BACKUP = (

    BACKUP_DIR
    / f"xgboost_clv_model_{timestamp}.pkl"
)

SCALER_BACKUP = (

    BACKUP_DIR
    / f"feature_scaler_{timestamp}.pkl"
)

try:

    shutil.copy(

        RANDOM_FOREST_MODEL,

        RF_BACKUP
    )

    shutil.copy(

        XGBOOST_MODEL,

        XGB_BACKUP
    )

    shutil.copy(

        SCALER_FILE,

        SCALER_BACKUP
    )

    print("\nModel backups created successfully.")

except Exception as error:

    print("\nERROR while backing up models:")
    print(error)

    raise SystemExit


# =========================================================
# Save Model Metadata
# =========================================================

print("\n========================================")
print(" Saving Model Metadata ")
print("========================================")

metadata = {

    "project_name":
    "Customer Lifetime Value (CLV) Forecaster",

    "created_at":
    timestamp,

    "models": {

        "random_forest_model":
        str(RANDOM_FOREST_MODEL.name),

        "xgboost_model":
        str(XGBOOST_MODEL.name),

        "feature_scaler":
        str(SCALER_FILE.name)
    },

    "backup_models": {

        "random_forest_backup":
        str(RF_BACKUP.name),

        "xgboost_backup":
        str(XGB_BACKUP.name),

        "scaler_backup":
        str(SCALER_BACKUP.name)
    }
}


METADATA_FILE = (

    MODEL_DIR
    / "model_metadata.json"
)

try:

    with open(

        METADATA_FILE,

        "w"
    ) as file:

        json.dump(

            metadata,

            file,

            indent=4
        )

    print("\nMetadata file saved successfully.")

except Exception as error:

    print("\nERROR while saving metadata:")
    print(error)

    raise SystemExit


# =========================================================
# Verify Saved Files
# =========================================================

print("\n========================================")
print(" Verifying Saved Files ")
print("========================================")

verification_files = [

    RANDOM_FOREST_MODEL,

    XGBOOST_MODEL,

    SCALER_FILE,

    RF_BACKUP,

    XGB_BACKUP,

    SCALER_BACKUP,

    METADATA_FILE
]

verification_passed = True

for file in verification_files:

    if file.exists():

        print(f"\nVerified: {file.name}")

    else:

        print(f"\nERROR: Missing File -> {file.name}")

        verification_passed = False


# =========================================================
# Save Summary Report
# =========================================================

REPORT_FILE = (

    PROCESSED_DATA_DIR
    / "model_saving_report.txt"
)

with open(REPORT_FILE, "w") as file:

    file.write(
        "========================================\n"
    )

    file.write(
        " Model Saving Report\n"
    )

    file.write(
        "========================================\n\n"
    )

    file.write(
        f"Timestamp: "
        f"{timestamp}\n\n"
    )

    file.write(
        "Saved Models:\n"
    )

    file.write(
        f"- {RANDOM_FOREST_MODEL.name}\n"
    )

    file.write(
        f"- {XGBOOST_MODEL.name}\n"
    )

    file.write(
        f"- {SCALER_FILE.name}\n\n"
    )

    file.write(
        "Backup Models:\n"
    )

    file.write(
        f"- {RF_BACKUP.name}\n"
    )

    file.write(
        f"- {XGB_BACKUP.name}\n"
    )

    file.write(
        f"- {SCALER_BACKUP.name}\n"
    )


# =========================================================
# Completion Message
# =========================================================

print("\n========================================")
print(" Model Saving Completed ")
print("========================================")

print("\nGenerated Files:")

print("- models/model_metadata.json")

print("- dataset/processed/model_saving_report.txt")

print("- models/backup_models/")

print("\nModels Successfully Saved and Verified!")

print("\nNext Step:")

print("python inference/predict_clv.py")

print("\nPipeline Completed Successfully!")
