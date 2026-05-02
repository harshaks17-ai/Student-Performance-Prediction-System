from sklearn.ensemble import RandomForestClassifier
import joblib
import os

from src.data_generator import generate_data
from src.preprocess import load_data, split_data

def train_model():
    # Generate dataset
    generate_data()

    df = load_data()
    X, y = split_data(df)

    model = RandomForestClassifier()
    model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")

    print("Model trained and saved.")

if __name__ == "__main__":
    train_model()