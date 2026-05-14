# =========================================================
# File: tests/test_inference.py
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

GRAPH_DIR = (

    PROJECT_ROOT
    / "graphs"
)


# =========================================================
# Input Files
# =========================================================

NORMALIZED_DATASET = (

    PROCESSED_DATA_DIR
    / "normalized_clv_dataset.csv"
)

PREDICTION_RESULTS_FILE = (

    PROCESSED_DATA_DIR
    / "prediction_results.csv"
)

XGB_MODEL_FILE = (

    MODEL_DIR
    / "xgboost_clv_model.pkl"
)

SCALER_FILE = (

    MODEL_DIR
    / "feature_scaler.pkl"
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
# Inference Test Class
# =========================================================

class TestInferencePipeline(

    unittest.TestCase
):

    # =====================================================
    # Setup Test
    # =====================================================

    @classmethod
    def setUpClass(cls):

        print("\n========================================")
        print(" Setting Up Inference Tests ")
        print("========================================")

        cls.required_files = [

            NORMALIZED_DATASET,

            XGB_MODEL_FILE,

            SCALER_FILE
        ]

    # =====================================================
    # Test Required Files
    # =====================================================

    def test_required_files_exist(self):
        """
        Verify required inference files exist.
        """

        print("\nChecking required files...")

        for file in self.required_files:

            self.assertTrue(

                file.exists(),

                f"Missing required file: {file.name}"
            )

    # =====================================================
    # Test Dataset Loading
    # =====================================================

    def test_dataset_loading(self):
        """
        Validate normalized dataset loading.
        """

        print("\nLoading normalized dataset...")

        df = pd.read_csv(

            NORMALIZED_DATASET
        )

        self.assertFalse(

            df.empty,

            "Normalized dataset is empty."
        )

        self.assertGreater(

            len(df.columns),

            5,

            "Insufficient feature columns."
        )

    # =====================================================
    # Test Model Loading
    # =====================================================

    def test_model_loading(self):
        """
        Validate XGBoost model loading.
        """

        print("\nLoading XGBoost model...")

        model = joblib.load(

            XGB_MODEL_FILE
        )

        self.assertIsNotNone(

            model,

            "Failed to load XGBoost model."
        )

        self.assertTrue(

            hasattr(model, "predict"),

            "Model missing predict() function."
        )

    # =====================================================
    # Test Scaler Loading
    # =====================================================

    def test_scaler_loading(self):
        """
        Validate feature scaler loading.
        """

        print("\nLoading feature scaler...")

        scaler = joblib.load(

            SCALER_FILE
        )

        self.assertIsNotNone(

            scaler,

            "Failed to load feature scaler."
        )

        self.assertTrue(

            hasattr(scaler, "transform"),

            "Scaler missing transform()"
        )

    # =====================================================
    # Test Prediction Generation
    # =====================================================

    def test_prediction_generation(self):
        """
        Validate inference predictions.
        """

        print("\nGenerating predictions...")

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

        sample_input = X.head(10)

        model = joblib.load(

            XGB_MODEL_FILE
        )

        predictions = model.predict(

            sample_input
        )

        self.assertEqual(

            len(predictions),

            10,

            "Prediction count mismatch."
        )

        for prediction in predictions:

            self.assertTrue(

                np.isfinite(prediction),

                "Invalid prediction value."
            )

    # =====================================================
    # Test Prediction Results File
    # =====================================================

    def test_prediction_results_file(self):
        """
        Validate prediction results dataset.
        """

        print("\nChecking prediction results file...")

        if PREDICTION_RESULTS_FILE.exists():

            df = pd.read_csv(

                PREDICTION_RESULTS_FILE
            )

            self.assertFalse(

                df.empty,

                "Prediction results file is empty."
            )

            required_columns = [

                "Actual_CLV",

                "Predicted_CLV"
            ]

            for column in required_columns:

                self.assertIn(

                    column,

                    df.columns,

                    f"Missing prediction column: {column}"
                )

        else:

            self.skipTest(

                "prediction_results.csv not found."
            )

    # =====================================================
    # Test Prediction Graphs
    # =====================================================

    def test_prediction_graphs(self):
        """
        Validate prediction visualization graphs.
        """

        print("\nChecking prediction graphs...")

        graph_files = [

            PREDICTION_GRAPH,

            RESIDUAL_GRAPH
        ]

        for graph in graph_files:

            if graph.exists():

                self.assertTrue(

                    graph.stat().st_size > 0,

                    f"Empty graph file: {graph.name}"
                )

            else:

                self.skipTest(

                    f"{graph.name} not found."
                )

    # =====================================================
    # Test Missing Values
    # =====================================================

    def test_missing_values(self):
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

    # =====================================================
    # Test Feature Consistency
    # =====================================================

    def test_feature_consistency(self):
        """
        Validate feature consistency.
        """

        print("\nChecking feature consistency...")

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

        self.assertGreater(

            len(feature_columns),

            3,

            "Insufficient features for inference."
        )


# =========================================================
# Run Tests
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print(" Running Inference Pipeline Tests ")
    print("========================================")

    unittest.main(

        verbosity=2
    )
