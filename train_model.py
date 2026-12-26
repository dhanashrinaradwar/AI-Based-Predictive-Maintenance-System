
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# -------------------------------
# 1. Create folders
# -------------------------------

os.makedirs("models", exist_ok=True)

# -------------------------------
# 2. Load dataset
# -------------------------------

print("Loading dataset...")

df = pd.read_csv("data/ai4i2020.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# -------------------------------
# 3. Select features
# -------------------------------

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

target = "Machine failure"

X = df[features]
y = df[target]

# -------------------------------
# 4. Check data
# -------------------------------

print("\nMissing values:")
print(X.isnull().sum())

print("\nTarget distribution:")
print(y.value_counts())

# -------------------------------
# 5. Split data
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -------------------------------
# 6. Create Random Forest
# -------------------------------

print("\nTraining AI model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# -------------------------------
# 7. Train model
# -------------------------------

model.fit(X_train, y_train)

print("Model training completed!")

# -------------------------------
# 8. Make predictions
# -------------------------------

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

# -------------------------------
# 9. Evaluate model
# -------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

print("\nMODEL PERFORMANCE")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("ROC AUC:", roc_auc)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# -------------------------------
# 10. Save metrics
# -------------------------------

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "test_samples": int(len(y_test))
}

with open("models/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

# -------------------------------
# 11. Confusion matrix
# -------------------------------

cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Failure", "Failure"],
    yticklabels=["No Failure", "Failure"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("models/confusion_matrix.png")

plt.close()

# -------------------------------
# 12. Feature importance
# -------------------------------

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

# -------------------------------
# 13. Save model
# -------------------------------

joblib.dump(
    model,
    "models/maintenance_model.pkl"
)

print("\nAll files saved successfully!")
print("Model: models/maintenance_model.pkl")
print("Metrics: models/metrics.json")
print("Confusion matrix: models/confusion_matrix.png")
print("Feature importance: models/feature_importance.csv")

print("\nProject model training completed!")
