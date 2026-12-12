
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load JM1 dataset
df = pd.read_csv("jm1.csv.csv")

# Convert target values to 0 and 1
df["defects"] = df["defects"].astype(int)

# Separate input and output
X = df.drop("defects", axis=1)
y = df["defects"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

# Train model
model.fit(X_train, y_train)

# Make predictions
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.3).astype(int)

# Evaluate model
print("JM1 Random Forest Model Results")

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test, predictions,
    zero_division=0
))

print("\nDefect Distribution:")
print(df["defects"].value_counts())

# Save separate JM1 model
joblib.dump(model, "jm1_defect_prediction_model.pkl")

print("\nJM1 Model saved successfully!")
