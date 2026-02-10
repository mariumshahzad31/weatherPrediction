import pandas as pd

def create_features(df):
    df['year'] = df['Formatted Date'].dt.year
    df['month'] = df['Formatted Date'].dt.month
    df['day'] = df['Formatted Date'].dt.day
    df['hour'] = df['Formatted Date'].dt.hour
    df['dayofweek'] = df['Formatted Date'].dt.dayofweek
    df['temp_lag_1'] = df['Temperature (C)'].shift(1)
    df['temp_lag_24'] = df['Temperature (C)'].shift(24)
    df = df.dropna()
    return df

if __name__ == "__main__":
    df = pd.read_csv("../data/processed/weather_cleaned.csv")
    df['Formatted Date'] = pd.to_datetime(df['Formatted Date'])
    df = create_features(df)
    df.to_csv("../data/processed/weather_features.csv", index=False)
    print("Feature dataset saved.")
