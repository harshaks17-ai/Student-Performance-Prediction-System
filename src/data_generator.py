import pandas as pd
import numpy as np
import os

def generate_data(n=500):
    data = []

    for _ in range(n):
        attendance = np.random.randint(50, 100)
        study_hours = np.random.randint(1, 10)
        assignments = np.random.randint(40, 100)
        quiz = np.random.randint(40, 100)
        midterm = np.random.randint(40, 100)
        participation = np.random.randint(1, 10)

        score = (
            attendance * 0.2 +
            study_hours * 5 +
            assignments * 0.2 +
            quiz * 0.15 +
            midterm * 0.25 +
            participation * 2
        )

        label = 1 if score > 120 else 0

        data.append([
            attendance, study_hours, assignments,
            quiz, midterm, participation, label
        ])

    df = pd.DataFrame(data, columns=[
        "attendance", "study_hours", "assignments_score",
        "quiz_score", "midterm_score", "participation", "result"
    ])

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/students.csv", index=False)

if __name__ == "__main__":
    generate_data()