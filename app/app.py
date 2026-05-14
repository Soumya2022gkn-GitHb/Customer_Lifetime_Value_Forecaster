# =========================================================
# File: app/app.py
# Project: customer_lifetime_value_forecaster
# =========================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# Import XGBoost
# =========================================================

try:

    import xgboost

except ImportError:

    st.error(

        "XGBoost is not installed. "
        "Run: pip install xgboost"
    )

    raise SystemExit


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(

    page_title="Customer Lifetime Value Forecaster",

    layout="wide"
)


# =========================================================
# Define Project Paths
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

PROJECT_ROOT = CURRENT_FILE.parent.parent

MODEL_DIR = (

    PROJECT_ROOT
    / "models"
)

DATA_DIR = (

    PROJECT_ROOT
    / "dataset"
    / "processed"
)

GRAPH_DIR = (

    PROJECT_ROOT
    / "graphs"
)

MODEL_FILE = (

    MODEL_DIR
    / "xgboost_clv_model.pkl"
)

SCALER_FILE = (

    MODEL_DIR
    / "feature_scaler.pkl"
)

DATASET_FILE = (

    DATA_DIR
    / "normalized_clv_dataset.csv"
)


# =========================================================
# Application Title
# =========================================================

st.title(

    "Customer Lifetime Value (CLV) Forecaster"
)

st.markdown(

    """
    Predict customer lifetime value using
    machine learning and behavioral analytics.
    """
)


# =========================================================
# Validate Required Files
# =========================================================

required_files = [

    MODEL_FILE,

    SCALER_FILE,

    DATASET_FILE
]

missing_files = [

    file.name
    for file in required_files
    if not file.exists()
]

if missing_files:

    st.error(

        f"Missing required files: {missing_files}"
    )

    st.stop()


# =========================================================
# Load Model and Dataset
# =========================================================

@st.cache_resource
def load_model():

    return joblib.load(

        MODEL_FILE
    )


@st.cache_resource
def load_scaler():

    return joblib.load(

        SCALER_FILE
    )


@st.cache_data
def load_dataset():

    return pd.read_csv(

        DATASET_FILE
    )


try:

    model = load_model()

    scaler = load_scaler()

    df = load_dataset()

except Exception as error:

    st.error(

        f"Error loading files: {error}"
    )

    st.stop()


# =========================================================
# Dataset Overview
# =========================================================

st.header(

    "Dataset Overview"
)

st.write(

    f"Dataset Shape: {df.shape}"
)

st.dataframe(

    df.head()
)


# =========================================================
# Define Feature Columns
# =========================================================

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


# =========================================================
# Sidebar Inputs
# =========================================================

st.sidebar.header(

    "Customer Input Features"
)

user_input = {}

for column in feature_columns:

    default_value = float(

        df[column].median()
    )

    user_input[column] = st.sidebar.number_input(

        label=column,

        value=default_value
    )


# =========================================================
# Create Input DataFrame
# =========================================================

input_df = pd.DataFrame(

    [user_input]
)


# =========================================================
# Scale Features
# =========================================================

try:

    scaled_input = scaler.transform(

        input_df
    )

except Exception:

    scaled_input = input_df.values


# =========================================================
# Predict CLV
# =========================================================

st.header(

    "Predicted Customer Lifetime Value"
)

if st.button(

    "Predict CLV"
):

    try:

        prediction = model.predict(

            scaled_input
        )[0]

        predicted_clv = np.expm1(

            prediction
        )

        st.success(

            f"Predicted CLV: "
            f"${predicted_clv:,.2f}"
        )

    except Exception as error:

        st.error(

            f"Prediction Error: {error}"
        )


# =========================================================
# Feature Distribution Visualization
# =========================================================

st.header(

    "Feature Distribution"
)

selected_feature = st.selectbox(

    "Select Feature",

    feature_columns
)

fig, ax = plt.subplots(

    figsize=(10, 5)
)

sns.histplot(

    df[selected_feature],

    bins=30,

    kde=True,

    ax=ax
)

ax.set_title(

    f"{selected_feature} Distribution"
)

st.pyplot(fig)


# =========================================================
# CLV Distribution
# =========================================================

if "future_clv" in df.columns:

    st.header(

        "Customer Lifetime Value Distribution"
    )

    fig, ax = plt.subplots(

        figsize=(10, 5)
    )

    sns.histplot(

        df["future_clv"],

        bins=40,

        kde=True,

        ax=ax
    )

    ax.set_title(

        "Future CLV Distribution"
    )

    st.pyplot(fig)


# =========================================================
# Correlation Heatmap
# =========================================================

st.header(

    "Feature Correlation Heatmap"
)

numeric_df = df.select_dtypes(

    include=[np.number]
)

correlation_matrix = numeric_df.corr()

fig, ax = plt.subplots(

    figsize=(12, 8)
)

sns.heatmap(

    correlation_matrix,

    cmap="coolwarm",

    ax=ax
)

ax.set_title(

    "Correlation Heatmap"
)

st.pyplot(fig)


# =========================================================
# Display Feature Importance
# =========================================================

IMPORTANCE_FILE = (

    DATA_DIR
    / "combined_feature_importance.csv"
)

if IMPORTANCE_FILE.exists():

    st.header(

        "Top Feature Importance"
    )

    importance_df = pd.read_csv(

        IMPORTANCE_FILE
    )

    st.dataframe(

        importance_df.head(15)
    )

    fig, ax = plt.subplots(

        figsize=(10, 6)
    )

    top_features = importance_df.head(10)

    sns.barplot(

        x="Average_Importance",

        y="Feature",

        data=top_features,

        ax=ax
    )

    ax.set_title(

        "Top 10 Feature Importance"
    )

    st.pyplot(fig)


# =========================================================
# Prediction Sample Table
# =========================================================

PREDICTION_RESULTS_FILE = (

    DATA_DIR
    / "prediction_results.csv"
)

if PREDICTION_RESULTS_FILE.exists():

    st.header(

        "Prediction Samples"
    )

    prediction_results = pd.read_csv(

        PREDICTION_RESULTS_FILE
    )

    st.dataframe(

        prediction_results.head(20)
    )


# =========================================================
# Footer
# =========================================================

st.markdown(

    "---"
)

st.markdown(

    """
    ### Customer Lifetime Value Forecaster

    Built using:
    - Python
    - Streamlit
    - XGBoost
    - Scikit-learn
    - Pandas
    - Matplotlib
    - Seaborn
    """
)


# =========================================================
# Run Instructions
# =========================================================

print("\n========================================")
print(" Streamlit Application Ready ")
print("========================================")

print("\nRun the application using:")

print("\nstreamlit run app/app.py")
