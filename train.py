import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

from imblearn.over_sampling import SMOTE

# ----------------------
# Create folders safely
# ----------------------
os.makedirs("model", exist_ok=True)

# ----------------------
# Load dataset
# ----------------------
df = pd.read_csv("data/winequality.csv")

df['quality'] = df['quality'].apply(lambda x: 1 if x >= 7 else 0)

X = df.drop('quality', axis=1)
y = df['quality']

features = X.columns.tolist()

# ----------------------
# Train-test split
# ----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------
# Balance dataset
# ----------------------
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# ----------------------
# Scaling
# ----------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------
# Models
# ----------------------
rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
sgd = SGDClassifier(loss="log_loss", class_weight="balanced", max_iter=2000, random_state=42)
svc = SVC(probability=True, class_weight="balanced")

model = VotingClassifier(
    estimators=[('rf', rf), ('sgd', sgd), ('svc', svc)],
    voting='soft'
)

model.fit(X_train, y_train)

# ----------------------
# Evaluation
# ----------------------
pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, pred))
print("\nReport:\n", classification_report(y_test, pred))

# ----------------------
# Save artifacts
# ----------------------
joblib.dump(model, "model/model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(features, "model/features.pkl")

print("\nSaved successfully.")