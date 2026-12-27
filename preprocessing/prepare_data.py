import pandas as pd

# Load dataset
df = pd.read_csv("dataset/facility_hygiene.csv")

print("Original Dataset:")
print(df.head())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicates
print("\nDuplicate Records:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Convert waste level into numerical values
waste_mapping = {
    "Low": 1,
    "Medium": 2,
    "High": 3
}

df["waste_level"] = df["waste_level"].map(waste_mapping)

# Create target label
df["risk"] = (
    (df["cleanliness_score"] < 60) |
    (df["odor_score"] >= 7) |
    (df["waste_level"] == 3) |
    (df["complaints"] >= 10)
).astype(int)

# Save processed dataset
df.to_csv("dataset/processed_facility_data.csv", index=False)

print("\nProcessed Dataset:")
print(df.head())

print("\nRisk Distribution:")
print(df["risk"].value_counts())

print("\nPreprocessing completed successfully!")
