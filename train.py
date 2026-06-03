import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("model", exist_ok=True)

# Load data
df = pd.read_csv("data/winequality.csv")

# Remove useless ID column
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

# Binary target
df["quality"] = df["quality"].apply(lambda x: 1 if x >= 7 else 0)

X = df.drop("quality", axis=1)
y = df["quality"]

features = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_scaled, y_train)

pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

joblib.dump(model, "model/model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(features, "model/features.pkl")

print("Model Saved Successfully")