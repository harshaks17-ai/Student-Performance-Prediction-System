import pandas as pd

def load_data(path="data/students.csv"):
    return pd.read_csv(path)

def split_data(df):
    X = df.drop("result", axis=1)
    y = df["result"]
    return X, y