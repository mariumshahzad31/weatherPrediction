import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv("../data/processed/weather_features.csv")

features = [
    'Apparent Temperature (C)','Humidity','Wind Speed (km/h)',
    'Wind Bearing (degrees)','Visibility (km)','Pressure (millibars)',
    'year','month','day','hour','dayofweek','temp_lag_1','temp_lag_24'
]

target = 'Temperature (C)'

X = df[features]
y = df[target]

model = joblib.load("../models/weather_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

X_scaled = scaler.transform(X)
pred = model.predict(X_scaled)

mae = mean_absolute_error(y, pred)
rmse = mean_squared_error(y, pred, squared=False)

print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
