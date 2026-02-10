🌦️ Weather Prediction using Machine Learning

A complete end-to-end Machine Learning project for predicting weather conditions using historical meteorological data.
This project applies data preprocessing, feature engineering, model training, evaluation, and prediction pipelines using Python and Scikit-Learn.

The system supports both:

Regression tasks (e.g., temperature prediction)

Classification tasks (e.g., rain / fog / clear prediction)

🚀 Project Overview

Traditional weather forecasting relies on physics-based numerical models.
This project demonstrates how Machine Learning models can be used as a data-driven alternative to learn weather patterns directly from historical data.

The pipeline includes:

Data ingestion

Cleaning & preprocessing

Feature engineering

Model training

Model evaluation

Prediction generation

📂 Project Structure
weatherPrediction/
│
├── data/
│   ├── raw/
│   │   └── weatherHistory.csv.csv      # Original dataset
│   └── processed/                      # Cleaned/processed datasets
│
├── src/
│   ├── data_preprocessing.py           # Data cleaning logic
│   ├── feature_engineering.py          # Feature extraction & transformation
│   ├── train_model.py                  # Model training pipeline
│   ├── evaluate_model.py               # Model evaluation logic
│   └── predict.py                     # Prediction pipeline
│
├── WeatherPrediction.ipynb             # Main notebook (EDA + Training + Evaluation)
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation

🧠 Machine Learning Pipeline
1️⃣ Data Preprocessing (data_preprocessing.py)

Missing value handling

Date parsing

Column normalization

Data type correction

Noise removal

2️⃣ Feature Engineering (feature_engineering.py)

Temporal features (day, month, season)

Weather indicators

Derived features (trends, averages)

Feature scaling

3️⃣ Model Training (train_model.py)

Train/Test split

Model fitting

Hyperparameter configuration

Model persistence

4️⃣ Evaluation (evaluate_model.py)

Metric calculation

Confusion matrix

Regression error analysis

Cross-validation

5️⃣ Prediction (predict.py)

Load trained model

Input preprocessing

Output prediction generation

🤖 Models Used

Logistic Regression

K-Nearest Neighbors (KNN)

Decision Tree

Random Forest Regressor

📊 Model Performance
Model	Accuracy (%)	Precision	Recall	F1-Score
Logistic Regression	81.0%	0.79	0.81	0.78
K-Nearest Neighbors	74.1%	0.74	0.74	0.73
Decision Tree	78.5%	0.76	0.78	0.77

Model performance varies depending on the prediction target (e.g., Rainfall vs Temperature).

📉 Evaluation Metrics
Classification

Accuracy Score

Precision

Recall

F1-Score

Confusion Matrix

Regression

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

R-Squared (R²)

Validation

k-Fold Cross Validation used to avoid overfitting and ensure generalization

📈 Visualization

Confusion Matrix for classification reliability

Actual vs Predicted plots for regression

Feature importance graphs

Error distribution plots

🧪 Metrics Automation Snippet
from sklearn.metrics import classification_report, accuracy_score

print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print(classification_report(y_test, y_pred))

📒 Notebook Usage

WeatherPrediction.ipynb contains:

Data loading

Exploratory Data Analysis (EDA)

Feature selection

Model training

Model comparison

Performance visualization

Evaluation reports

🎯 Project Objectives

Build a complete ML pipeline

Apply ML to real-world weather data

Compare multiple models

Evaluate performance scientifically

Enable prediction automation

Support research and learning use-cases

📌 Future Improvements

LSTM for time-series forecasting

ARIMA models

Transformer-based forecasting

Real-time API integration

Dashboard visualization (Streamlit)

Model deployment (FastAPI + Docker)

Cloud deployment (AWS / Azure)

🧑‍💻 Author

Maryam Shahzad
BSCS | Machine Learning | AI | Data Science