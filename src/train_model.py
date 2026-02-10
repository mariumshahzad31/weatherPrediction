import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import joblib

df = pd.read_csv("../data/processed/weather_features.csv")

features = [
    'Apparent Temperature (C)','Humidity','Wind Speed (km/h)',
    'Wind Bearing (degrees)','Visibility (km)','Pressure (millibars)',
    'year','month','day','hour','dayofweek','temp_lag_1','temp_lag_24'
]

target = 'Temperature (C)'

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6)
model.fit(X_train_scaled, y_train)

joblib.dump(model, "../models/weather_model.pkl")
joblib.dump(scaler, "../models/scaler.pkl")

print("Model training completed.")
