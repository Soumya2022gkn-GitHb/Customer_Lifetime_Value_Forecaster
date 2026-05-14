# =========================================================
# File: tests/test_training.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import unittest
import pandas as pd
import numpy as np
import joblib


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


# =========================================================
# Input Files
# =========================================================

NORMALIZED_DATASET = (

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

SCALER_FILE = (

    MODEL_DIR
    / "feature_scaler.pkl"
)

MODEL_COMPARISON_FILE = (

    PROCESSED_DATA_DIR
    / "model_comparison.csv"
)


# =========================================================
# Training Test Class
# =========================================================

class TestTrainingPipeline(

    unittest.TestCase
):

    # =====================================================
    # Setup Test
    # =====================================================

    @classmethod
    def setUpClass(cls):

        print("\n========================================")
        print(" Setting Up Training Tests ")
        print("========================================")

        cls.required_files = [

            NORMALIZED_DATASET,

            RF_MODEL_FILE,

            XGB_MODEL_FILE,

            SCALER_FILE
        ]

    # =====================================================
    # Test Required Files
    # =====================================================

    def test_required_files_exist(self):
        """
        Verify required training files exist.
        """

        print("\nChecking required files...")

        for file in self.required_files:

            self.assertTrue(

                file.exists(),

                f"Missing required file: {file.name}"
            )

    # =====================================================
    # Test Normalized Dataset
    # =====================================================

    def test_normalized_dataset(self):
        """
        Validate normalized dataset.
        """

        print("\nValidating normalized dataset...")

        df = pd.read_csv(

            NORMALIZED_DATASET
        )

        self.assertFalse(

            df.empty,

            "Normalized dataset is empty."
        )

        self.assertIn(

            "CustomerID",

            df.columns
        )

        self.assertIn(

            "log_future_clv",

            df.columns
        )

    # =====================================================
    # Test Random Forest Model
    # =====================================================

    def test_random_forest_model(self):
        """
        Validate Random Forest model.
        """

        print("\nLoading Random Forest model...")

        model = joblib.load(

            RF_MODEL_FILE
        )

        self.assertIsNotNone(

            model,

            "Random Forest model failed to load."
        )

        self.assertTrue(

            hasattr(model, "predict"),

            "Random Forest model missing predict()"
        )

    # =====================================================
    # Test XGBoost Model
    # =====================================================

    def test_xgboost_model(self):
        """
        Validate XGBoost model.
        """

        print("\nLoading XGBoost model...")

        model = joblib.load(

            XGB_MODEL_FILE
        )

        self.assertIsNotNone(

            model,

            "XGBoost model failed to load."
        )

        self.assertTrue(

            hasattr(model, "predict"),

            "XGBoost model missing predict()"
        )

    # =====================================================
    # Test Feature Scaler
    # =====================================================

    def test_feature_scaler(self):
        """
        Validate feature scaler.
        """

        print("\nLoading feature scaler...")

        scaler = joblib.load(

            SCALER_FILE
        )

        self.assertIsNotNone(

            scaler,

            "Feature scaler failed to load."
        )

        self.assertTrue(

            hasattr(scaler, "transform"),

            "Scaler missing transform()"
        )

    # =====================================================
    # Test Model Predictions
    # =====================================================

    def test_model_predictions(self):
        """
        Validate model prediction outputs.
        """

        print("\nTesting model predictions...")

        df = pd.read_csv(

            NORMALIZED_DATASET
        )

        excluded_columns = [

            "CustomerID",

            "future_clv",

            "log_future_clv",

            "clv_segment",

            "clv_segment_encoded"
        ]

        feature_columns = [

            column
            for column in df.columns
            if column not in excluded_columns
        ]

        X = df[feature_columns]

        X.replace(

            [np.inf, -np.inf],

            np.nan,

            inplace=True
        )

        X.fillna(

            0,

            inplace=True
        )

        sample_input = X.head(5)

        rf_model = joblib.load(

            RF_MODEL_FILE
        )

        xgb_model = joblib.load(

            XGB_MODEL_FILE
        )

        rf_predictions = rf_model.predict(

            sample_input
        )

        xgb_predictions = xgb_model.predict(

            sample_input
        )

        self.assertEqual(

            len(rf_predictions),

            5,

            "Random Forest prediction count mismatch."
        )

        self.assertEqual(

            len(xgb_predictions),

            5,

            "XGBoost prediction count mismatch."
        )

    # =====================================================
    # Test Prediction Values
    # =====================================================

    def test_prediction_values(self):
        """
        Verify predictions are numeric.
        """

        print("\nChecking prediction values...")

        df = pd.read_csv(

            NORMALIZED_DATASET
        )

        excluded_columns = [

            "CustomerID",

            "future_clv",

            "log_future_clv",

            "clv_segment",

            "clv_segment_encoded"
        ]

        feature_columns = [

            column
            for column in df.columns
            if column not in excluded_columns
        ]

        X = df[feature_columns].head(10)

        X.fillna(

            0,

            inplace=True
        )

        model = joblib.load(

            XGB_MODEL_FILE
        )

        predictions = model.predict(

            X
        )

        for prediction in predictions:

            self.assertTrue(

                np.isfinite(prediction),

                "Invalid prediction value found."
            )

    # =====================================================
    # Test Model Comparison File
    # =====================================================

    def test_model_comparison_file(self):
        """
        Validate model comparison report.
        """

        print("\nChecking model comparison report...")

        if MODEL_COMPARISON_FILE.exists():

            df = pd.read_csv(

                MODEL_COMPARISON_FILE
            )

            self.assertFalse(

                df.empty,

                "Model comparison file is empty."
            )

            required_columns = [

                "Model",

                "MAE",

                "RMSE",

                "R2_Score"
            ]

            for column in required_columns:

                self.assertIn(

                    column,

                    df.columns,

                    f"Missing comparison column: {column}"
                )

        else:

            self.skipTest(

                "model_comparison.csv not found."
            )

    # =====================================================
    # Test Dataset Missing Values
    # =====================================================

    def test_dataset_missing_values(self):
        """
        Verify no missing values exist.
        """

        print("\nChecking missing values...")

        df = pd.read_csv(

            NORMALIZED_DATASET
        )

        missing_values = df.isnull().sum().sum()

        self.assertEqual(

            missing_values,

            0,

            "Missing values found in dataset."
        )

    # =====================================================
    # Test Infinite Values
    # =====================================================

    def test_infinite_values(self):
        """
        Verify no infinite values exist.
        """

        print("\nChecking infinite values...")

        df = pd.read_csv(

            NORMALIZED_DATASET
        )

        numeric_df = df.select_dtypes(

            include=[np.number]
        )

        infinite_count = np.isinf(

            numeric_df.values
        ).sum()

        self.assertEqual(

            infinite_count,

            0,

            "Infinite values found in dataset."
        )


# =========================================================
# Run Tests
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print(" Running Training Pipeline Tests ")
    print("========================================")

    unittest.main(

        verbosity=2
    )
