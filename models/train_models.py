import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Load processed dataset
df = pd.read_csv("dataset/processed_facility_data.csv")

# Select features and target
X = df.drop(columns=["facility_id", "risk"])
y = df["risk"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Model 1: Logistic Regression
logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42)
)

logistic_model.fit(X_train, y_train)

# Model 2: Decision Tree
tree_model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

tree_model.fit(X_train, y_train)

# Save trained models
joblib.dump(logistic_model, "models/logistic_model.pkl")
joblib.dump(tree_model, "models/decision_tree_model.pkl")

print("Logistic Regression trained successfully!")
print("Decision Tree trained successfully!")
print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("\nBoth models saved in the models folder!")
