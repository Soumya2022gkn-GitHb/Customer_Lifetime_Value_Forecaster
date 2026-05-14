# =========================================================
# File: tests/test_feature_engineering.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import unittest
import pandas as pd
import numpy as np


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


# =========================================================
# Input Files
# =========================================================

RFM_FILE = (

    PROCESSED_DATA_DIR
    / "rfm_features.csv"
)

BEHAVIOR_FILE = (

    PROCESSED_DATA_DIR
    / "behavior_features.csv"
)

CLV_TARGET_FILE = (

    PROCESSED_DATA_DIR
    / "final_clv_dataset.csv"
)

NORMALIZED_FILE = (

    PROCESSED_DATA_DIR
    / "normalized_clv_dataset.csv"
)


# =========================================================
# Feature Engineering Test Class
# =========================================================

class TestFeatureEngineering(

    unittest.TestCase
):

    # =====================================================
    # Setup Test
    # =====================================================

    @classmethod
    def setUpClass(cls):

        print("\n========================================")
        print(" Setting Up Feature Engineering Tests ")
        print("========================================")

        cls.required_files = [

            RFM_FILE,

            BEHAVIOR_FILE,

            CLV_TARGET_FILE,

            NORMALIZED_FILE
        ]

    # =====================================================
    # Test File Existence
    # =====================================================

    def test_feature_files_exist(self):
        """
        Verify required feature files exist.
        """

        print("\nChecking feature files...")

        for file in self.required_files:

            self.assertTrue(

                file.exists(),

                f"Missing file: {file.name}"
            )

    # =====================================================
    # Test RFM Dataset
    # =====================================================

    def test_rfm_dataset(self):
        """
        Validate RFM feature dataset.
        """

        print("\nValidating RFM dataset...")

        df = pd.read_csv(

            RFM_FILE
        )

        self.assertFalse(

            df.empty,

            "RFM dataset is empty."
        )

        required_columns = [

            "customerid",

            "recency",

            "frequency",

            "monetary"
        ]

        dataset_columns = [

            column.lower()
            for column in df.columns
        ]

        for column in required_columns:

            self.assertIn(

                column,

                dataset_columns,

                f"Missing RFM column: {column}"
            )

    # =====================================================
    # Test Behavior Features
    # =====================================================

    def test_behavior_dataset(self):
        """
        Validate behavior feature dataset.
        """

        print("\nValidating behavior features...")

        df = pd.read_csv(

            BEHAVIOR_FILE
        )

        self.assertFalse(

            df.empty,

            "Behavior feature dataset is empty."
        )

        self.assertIn(

            "CustomerID",

            df.columns
        )

    # =====================================================
    # Test CLV Target Dataset
    # =====================================================

    def test_clv_target_dataset(self):
        """
        Validate final CLV dataset.
        """

        print("\nValidating CLV target dataset...")

        df = pd.read_csv(

            CLV_TARGET_FILE
        )

        self.assertFalse(

            df.empty,

            "Final CLV dataset is empty."
        )

        required_columns = [

            "future_clv",

            "log_future_clv",

            "clv_segment"
        ]

        for column in required_columns:

            self.assertIn(

                column,

                df.columns,

                f"Missing CLV column: {column}"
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

            NORMALIZED_FILE
        )

        self.assertFalse(

            df.empty,

            "Normalized dataset is empty."
        )

        self.assertIn(

            "CustomerID",

            df.columns
        )

    # =====================================================
    # Test Missing Values
    # =====================================================

    def test_missing_values(self):
        """
        Verify datasets contain no missing values.
        """

        print("\nChecking missing values...")

        datasets = [

            RFM_FILE,

            BEHAVIOR_FILE,

            CLV_TARGET_FILE,

            NORMALIZED_FILE
        ]

        for file in datasets:

            df = pd.read_csv(

                file
            )

            missing_values = df.isnull().sum().sum()

            self.assertEqual(

                missing_values,

                0,

                f"Missing values found in {file.name}"
            )

    # =====================================================
    # Test Infinite Values
    # =====================================================

    def test_infinite_values(self):
        """
        Verify datasets contain no infinite values.
        """

        print("\nChecking infinite values...")

        datasets = [

            RFM_FILE,

            BEHAVIOR_FILE,

            CLV_TARGET_FILE,

            NORMALIZED_FILE
        ]

        for file in datasets:

            df = pd.read_csv(

                file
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

                f"Infinite values found in {file.name}"
            )

    # =====================================================
    # Test CustomerID Uniqueness
    # =====================================================

    def test_customerid_uniqueness(self):
        """
        Verify CustomerID uniqueness.
        """

        print("\nChecking CustomerID uniqueness...")

        df = pd.read_csv(

            CLV_TARGET_FILE
        )

        duplicate_count = df[

            "CustomerID"

        ].duplicated().sum()

        self.assertEqual(

            duplicate_count,

            0,

            "Duplicate CustomerID values found."
        )

    # =====================================================
    # Test CLV Values
    # =====================================================

    def test_clv_values(self):
        """
        Verify CLV values are valid.
        """

        print("\nChecking CLV values...")

        df = pd.read_csv(

            CLV_TARGET_FILE
        )

        negative_values = (

            df["future_clv"] < 0
        ).sum()

        self.assertEqual(

            negative_values,

            0,

            "Negative CLV values found."
        )

    # =====================================================
    # Test Feature Count
    # =====================================================

    def test_feature_count(self):
        """
        Verify feature count is sufficient.
        """

        print("\nChecking feature count...")

        df = pd.read_csv(

            NORMALIZED_FILE
        )

        minimum_feature_count = 5

        self.assertGreaterEqual(

            len(df.columns),

            minimum_feature_count,

            "Insufficient feature count."
        )


# =========================================================
# Run Tests
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print(" Running Feature Engineering Tests ")
    print("========================================")

    unittest.main(

        verbosity=2
    )
