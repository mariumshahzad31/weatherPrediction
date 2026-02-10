import pandas as pd
import joblib

model = joblib.load("../models/weather_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

data = pd.DataFrame([[10, 0.8, 15, 180, 10, 1010, 2025, 12, 9, 14, 1, 9, 10]],
                    columns=[
                        'Apparent Temperature (C)','Humidity','Wind Speed (km/h)',
                        'Wind Bearing (degrees)','Visibility (km)','Pressure (millibars)',
                        'year','month','day','hour','dayofweek','temp_lag_1','temp_lag_24'
                    ])

scaled = scaler.transform(data)
pred = model.predict(scaled)

print("Predicted Temperature:", pred[0])
