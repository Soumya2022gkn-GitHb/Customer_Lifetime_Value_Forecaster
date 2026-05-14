# Customer Lifetime Value (CLV) Forecaster

Author- Dr. Soumya R Mishra

## Overview

The `Customer Lifetime Value (CLV) Forecaster` project is an end-to-end Machine Learning system designed to predict the future value of customers using historical transaction data, RFM analysis, behavioral feature engineering, and regression modeling.

The project transforms raw e-commerce transaction records into intelligent customer-level insights that help businesses:
- identify high-value customers,
- optimize marketing spend,
- improve retention strategies,
- forecast long-term revenue,
- and personalize customer engagement.

This project simulates a real-world production analytics pipeline similar to systems used by:
- Amazon,
- Nykaa,
- Flipkart,
- Meesho,
- Swiggy,
- BigBasket,
- and modern D2C brands.

The pipeline includes:
- data ingestion,
- transaction cleaning,
- feature engineering,
- CLV target generation,
- machine learning model training,
- evaluation,
- visualization,
- testing,
- and Streamlit deployment.

---

# 📂 Project Structure

```text
Customer_Lifetime_Value_Forecaster/
│
├── app/
│   └── app.py
│
├── config/
│   └── config.py
│
├── data_ingestion/
│   ├── load_transactions.py
│   ├── validate_dataset.py
│   └── clean_transactions.py
│
├── data_processing/
│   ├── create_observation_window.py
│   └── create_prediction_window.py
│
├── dataset/
│   ├── raw/
│   │   └── online_retail.csv
│   │
│   └── processed/
│       ├── cleaned_transactions.csv
│       ├── observation_window.csv
│       ├── prediction_window.csv
│       ├── rfm_features.csv
│       ├── behavior_features.csv
│       ├── final_clv_dataset.csv
│       ├── normalized_clv_dataset.csv
│       ├── prediction_results.csv
│       └── model_comparison.csv
│
├── evaluation/
│   ├── evaluate_models.py
│   ├── feature_importance.py
│   └── error_analysis.py
│
├── feature_engineering/
│   ├── build_rfm_features.py
│   ├── create_behavior_features.py
│   ├── create_clv_target.py
│   └── normalize_features.py
│
├── graphs/
│   ├── clv_distribution.png
│   ├── error_distribution.png
│   ├── confusion_matrix.png
│   ├── actual_vs_predicted.png
│   ├── prediction_residuals.png
│   ├── combined_feature_importance_plot.png
│   └── predicted_clv_distribution.png
│
├── models/
│   ├── random_forest_clv_model.pkl
│   ├── xgboost_clv_model.pkl
│   └── feature_scaler.pkl
│
├── tests/
│   ├── test_feature_engineering.py
│   ├── test_training.py
│   └── test_inference.py
│
├── training/
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   └── save_models.py
│
├── utils/
│   ├── helpers.py
│   └── logger.py
│
├── visualization/
│   ├── plot_clv_distribution.py
│   ├── plot_feature_importance.py
│   └── plot_predictions.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

# 🚀 Features

The project includes:
- RFM analysis,
- customer behavioral feature engineering,
- CLV target forecasting,
- Random Forest regression,
- XGBoost regression,
- feature normalization,
- prediction visualization,
- confusion matrix generation,
- error analysis,
- and interactive Streamlit deployment.

---

# ⚙️ Core Pipeline

```text
Raw Transaction Data
        ↓
Transaction Cleaning
        ↓
Observation Window Creation
        ↓
Prediction Window Creation
        ↓
RFM Feature Engineering
        ↓
Behavioral Feature Engineering
        ↓
CLV Target Generation
        ↓
Feature Normalization
        ↓
Random Forest Training
        ↓
XGBoost Training
        ↓
Evaluation & Error Analysis
        ↓
Visualization
        ↓
Streamlit CLV Dashboard
```

---

# 📊 Dataset

The project uses the famous:

```text
Online Retail Dataset (UCI / Kaggle)
```

The dataset contains:
- customer transactions,
- invoice details,
- product descriptions,
- quantities,
- prices,
- and timestamps.

### Important Columns

| Column | Description |
|---|---|
| CustomerID | Unique customer identifier |
| InvoiceDate | Purchase timestamp |
| Quantity | Units purchased |
| UnitPrice | Product price |
| InvoiceNo | Transaction ID |
| Description | Product description |

---

# 🧠 RFM Analysis

The project builds customer-level RFM profiles.

## 1. Recency

Measures:

```text
Days since last purchase
```

Applications:
- churn prediction,
- retention analysis,
- customer activity scoring.

---

## 2. Frequency

Measures:

```text
Total number of purchases
```

Applications:
- loyalty detection,
- repeat customer analysis,
- engagement scoring.

---

## 3. Monetary Value

Measures:

```text
Average customer spend
```

Applications:
- premium customer detection,
- revenue forecasting,
- high-value segmentation.

---

# 🧩 Behavioral Features

Additional engineered features include:
- customer tenure,
- average days between orders,
- total spend,
- unique products purchased,
- first purchase value,
- order quantity,
- and return behavior.

These features improve CLV prediction performance significantly.

---

# 🧠 CLV Target Generation

The project uses:
- observation period,
- prediction period,
- and future purchase aggregation

to calculate actual customer lifetime value.

```text
Observation Window → Feature Creation
Prediction Window → Future CLV Target
```

The CLV target is log-transformed using:

```python
np.log1p()
```

to reduce right-skewed spending distribution.

---

# 🤖 Machine Learning Models

## 1. Random Forest Regressor

Used for:
- ensemble learning,
- robust regression,
- non-linear pattern learning.

---

## 2. XGBoost Regressor

Used for:
- gradient boosting,
- high-performance tabular prediction,
- optimized CLV forecasting.

The project compares both models and selects the best-performing regressor.

---

# 📈 Evaluation Metrics

The project evaluates model performance using:

| Metric | Purpose |
|---|---|
| MAE | Average prediction error |
| RMSE | Penalizes large errors |
| MAPE | Percentage error |
| R² Score | Model quality indicator |

---

# 📊 Visualizations

The system generates multiple analytics graphs.

## 1. CLV Distribution

```text
graphs/clv_distribution.png
```

Displays customer lifetime value distribution.

---

## 2. Error Distribution

```text
graphs/error_distribution.png
```

Shows prediction error spread.

---

## 3. Confusion Matrix

```text
graphs/confusion_matrix.png
```

Visualizes customer segment prediction accuracy.

---

## 4. Feature Importance

```text
graphs/combined_feature_importance_plot.png
```

Displays the most influential CLV features.

---

## 5. Actual vs Predicted CLV

```text
graphs/actual_vs_predicted.png
```

Compares actual and predicted customer value.

---

# 🧠 CLV Prediction Workflow

```text
Load Processed Features
        ↓
Normalize Features
        ↓
Load Trained Model
        ↓
Predict Future CLV
        ↓
Inverse Log Transformation
        ↓
Customer Segmentation
        ↓
Visualization & Dashboard
```

---

# 🌐 Streamlit Dashboard

The project includes an interactive Streamlit application where users can:
- input customer behavioral features,
- predict future customer value,
- visualize feature importance,
- analyze CLV distributions,
- and monitor customer segments.

Run the app:

```bash
streamlit run app/app.py
```

---

# ▶️ Run the Complete Pipeline

From project root:

```bash
python main.py
```

---

# 🧪 Testing

The project includes:
- feature engineering tests,
- model training tests,
- inference pipeline tests.

Run tests:

```bash
python tests/test_feature_engineering.py
```

```bash
python tests/test_training.py
```

```bash
python tests/test_inference.py
```

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Matplotlib
- Seaborn
- Joblib

---

# 📌 Resume Highlights

- Built an end-to-end CLV prediction system using RFM and behavioral analytics.
- Trained Random Forest and XGBoost models on retail transaction data for long-term customer value forecasting.
- Developed an interactive Streamlit dashboard for real-time CLV prediction and customer segmentation.

---

# 📌 Future Improvements

Potential future enhancements:
- churn prediction,
- deep learning CLV forecasting,
- probabilistic BG/NBD models,
- real-time inference APIs,
- cloud deployment,
- and automated retraining pipelines.

---

# 🏁 Summary

The `Customer Lifetime Value (CLV) Forecaster` project is a production-style Machine Learning system that transforms raw retail transactions into intelligent customer-level predictions using RFM analysis, behavioral feature engineering, and advanced regression modeling.

The platform demonstrates:
- complete ML pipeline development,
- feature engineering,
- predictive analytics,
- business intelligence,
- model evaluation,
- visualization,
- testing,
- and deployment using Streamlit.

This project reflects the real-world customer analytics systems used by modern e-commerce and growth-focused companies for customer retention, marketing optimization, and revenue forecasting.