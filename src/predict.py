import joblib
import numpy as np

def predict(features):
    model = joblib.load("models/model.pkl")
    prediction = model.predict(np.array([features]))[0]
    return "PASS" if prediction == 1 else "FAIL"