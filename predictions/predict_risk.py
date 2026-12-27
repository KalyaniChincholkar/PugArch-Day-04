import pandas as pd
import joblib

# Load trained Decision Tree model
model = joblib.load("models/decision_tree_model.pkl")

# New facility details
new_facility = pd.DataFrame([{
    "cleanliness_score": 75,
    "odor_score": 4,
    "waste_level": 2,
    "complaints": 5,
    "footfall": 250,
    "hours_since_cleaning": 8
}])

# Predict risk
prediction = model.predict(new_facility)[0]

print("===== FACILITY HYGIENE RISK PREDICTION =====")
print("\nFacility Details:")
print(new_facility)

if prediction == 1:
    print("\nPredicted Risk: HIGH RISK")
else:
    print("\nPredicted Risk: LOW RISK")

print("\nPrediction completed successfully!")
