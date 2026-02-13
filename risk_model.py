import pandas as pd
from sklearn.linear_model import LogisticRegression

# Synthetic training data (acceptable for academic projects)
data = {
    "distance": [30, 50, 80, 150, 200, 250],
    "duration": [20, 15, 10, 4, 2, 1],
    "frequency": [5, 4, 3, 1, 1, 1],
    "risk": [1, 1, 1, 0, 0, 0]
}

df = pd.DataFrame(data)

X = df[["distance", "duration", "frequency"]]
y = df["risk"]

model = LogisticRegression()
model.fit(X, y)

def predict_risk(distance, duration, frequency):
    prob = model.predict_proba([[distance, duration, frequency]])[0][1]
    return round(prob * 100, 2)
