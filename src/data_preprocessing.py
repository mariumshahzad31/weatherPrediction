import pandas as pd

def load_data(path="../data/raw/weatherHistory.csv"):
    df = pd.read_csv(path)
    df['Formatted Date'] = pd.to_datetime(df['Formatted Date'])
    return df

def clean_data(df):
    df = df.drop(columns=['Loud Cover'])
    df['Precip Type'] = df['Precip Type'].fillna('Unknown')
    return df

def save_clean_data(df, path="../data/processed/weather_cleaned.csv"):
    df.to_csv(path, index=False)

if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    save_clean_data(df)
    print("Cleaned dataset saved.")
