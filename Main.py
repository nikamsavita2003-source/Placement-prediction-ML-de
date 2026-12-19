import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample student data
data = {
    "cgpa": [8.5, 7.2, 6.5, 9.0, 5.8, 7.8, 8.0, 6.0],
    "aptitude": [85, 70, 60, 92, 50, 78, 80, 55],
    "placed": [1, 1, 0, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)

X = df[["cgpa", "aptitude"]]
y = df["placed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

prediction = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, prediction))
print("Prediction:", prediction)
