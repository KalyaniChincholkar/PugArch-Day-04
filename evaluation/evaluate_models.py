import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
df = pd.read_csv("dataset/processed_facility_data.csv")

X = df.drop(columns=["facility_id", "risk"])
y = df["risk"]

# Same train-test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Load models
models = {
    "Logistic Regression": joblib.load("models/logistic_model.pkl"),
    "Decision Tree": joblib.load("models/decision_tree_model.pkl")
}

results = []

for name, model in models.items():
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\n==============================")
    print(name)
    print("==============================")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

# Save comparison
results_df = pd.DataFrame(results)
results_df.to_csv("evaluation/model_comparison.csv", index=False)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))
print("\nEvaluation completed successfully!")
